"""
adl_classifier_node.py — ROS2 node for real-time ADL classification.

Architecture
------------
  Subscriber callbacks (ROS executor thread)
      │  push() timestamped rows into per-sensor SensorBuffers
      ▼
  Timer (every step_size_sec, ROS executor thread)
      │  signals inference thread if not already busy
      ▼
  Inference thread (daemon, background)
      │  1. check all buffers have >= window_size_sec of data
      │  2. slice window DataFrames from each buffer
      │  3. run tsfresh feature extraction per channel
      │  4. run XGBoost predict + extract per-class softmax probabilities
      └─ publish → /adl_classifier/prediction  (healthcare_msgs/ActivityDailyLife)

Why a separate thread?
  tsfresh extraction across ~30 channels takes several seconds on a laptop
  CPU.  Running it in the ROS callback / timer would block the executor and
  starve all other subscriptions.  The background thread queues up at most
  one pending inference; additional timer ticks are silently dropped while
  the previous inference is running.

Message types
-------------
  Subscribed:
    /M5StickC_01_data   sensor_msgs/Imu                        M5 Wrist Left
    /M5StickC_02_data   sensor_msgs/Imu                        M5 Wrist Right
    /M5StickC_03_data   sensor_msgs/Imu                        M5 Wheel
    /polar_acc          geometry_msgs/Vector3Stamped            Polar Chest acc
    /pressure1          healthcare_msgs/PressureMap             Sensomative mat
                          .pressures — float32[], row-major, 12 cells [kPa]

  Published:
    /adl_classifier/prediction   healthcare_msgs/ActivityDailyLife
                                   .adl        — uint16 ICF-mapped ADL code
                                   .confidence — float32 softmax probability

    /adl_classifier/model_info   healthcare_msgs/ADLModelClassificationResult
                                   Published once on startup.  Carries model
                                   metadata: glossary, class_amount, model_type.

Parameters
----------
  model_dir        (string)  Path to xgb_model.json + label_encoder.pkl
                             Default: /app/data/models
  config_path      (string)  Path to feature_config.yaml
                             Default: /app/config/feature_config.yaml
  window_size_sec  (double)  Sliding window length in seconds  [default: 5.0]
  step_size_sec    (double)  Inference trigger interval         [default: 0.2]
"""

import threading
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
import joblib
import yaml

import rclpy
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import Imu
from geometry_msgs.msg import Vector3Stamped
from std_msgs.msg import Header

from healthcare_msgs.msg import (
    ActivityDailyLife,
    ADLModelClassificationResult,
    PressureMap,
)

from adl_classifier.sensor_buffer import SensorBuffer


# ── ADL label → ICF uint16 mapping ───────────────────────────────────────────
# Maps the 8 trained label strings to ActivityDailyLife constants.
# Labels without a perfect ICF match use ADL_UNKNOWN (0).
# The raw string label is always available in the node log and in the
# ADLModelClassificationResult.glossary field published at startup.
_ADL_CODE: dict[str, int] = {
    'eating':          ActivityDailyLife.ADL_EATING,            # ICF d550 = 3
    'phone':           ActivityDailyLife.ADL_USING_TELEPHONE,   # ICF d360 = 26
    'emptywc':         ActivityDailyLife.ADL_TOILETING,         # ICF d530 = 4
    'self_propulsion': ActivityDailyLife.ADL_MOBILITY,          # ICF d450 = 7
    'computer':        ActivityDailyLife.ADL_UNKNOWN,           # no exact match
    'arm_raises':      ActivityDailyLife.ADL_UNKNOWN,           # no exact match
    'pressure_relief': ActivityDailyLife.ADL_UNKNOWN,           # wheelchair-specific
    'resting':         ActivityDailyLife.ADL_UNKNOWN,           # no exact match
}

# Sensor name constants — must match the names used during training
_M5_WRIST_L = 'M5 Wrist L'
_M5_WRIST_R = 'M5 Wrist R'
_M5_WHEEL   = 'M5 Wheel'
_POLAR      = 'Polar Chest'
_PRESSURE   = 'Sensomative Bottom'

# Ordered channel config matching scripts/realtime_clf.py sensor_config
_SENSOR_CHANNEL_CONFIG = [
    (_M5_WRIST_L, 'linear_acceleration', ['linear_acceleration_x', 'linear_acceleration_y', 'linear_acceleration_z']),
    (_M5_WRIST_L, 'angular_velocity',    ['angular_velocity_x',    'angular_velocity_y',    'angular_velocity_z']),
    (_M5_WRIST_R, 'linear_acceleration', ['linear_acceleration_x', 'linear_acceleration_y', 'linear_acceleration_z']),
    (_M5_WRIST_R, 'angular_velocity',    ['angular_velocity_x',    'angular_velocity_y',    'angular_velocity_z']),
    (_M5_WHEEL,   'linear_acceleration', ['linear_acceleration_x', 'linear_acceleration_y', 'linear_acceleration_z']),
    (_M5_WHEEL,   'angular_velocity',    ['angular_velocity_x',    'angular_velocity_y',    'angular_velocity_z']),
    (_POLAR,      'linear_acceleration', ['linear_acceleration_x', 'linear_acceleration_y', 'linear_acceleration_z']),
    (_PRESSURE,   'pressure',            [f'pressure_{i}' for i in range(12)]),
]

_ALL_SENSORS = {cfg[0] for cfg in _SENSOR_CHANNEL_CONFIG}


class ADLClassifierNode(Node):
    """ROS2 node: multi-sensor sliding-window ADL classifier."""

    def __init__(self) -> None:
        super().__init__('adl_classifier')

        # ── Parameters ────────────────────────────────────────────────────────
        self.declare_parameter('model_dir',       '/app/data/models')
        self.declare_parameter('config_path',     '/app/config/feature_config.yaml')
        self.declare_parameter('window_size_sec', 5.0)
        self.declare_parameter('step_size_sec',   0.2)

        model_dir       = Path(self.get_parameter('model_dir').value)
        config_path     = Path(self.get_parameter('config_path').value)
        self._win_secs  = float(self.get_parameter('window_size_sec').value)
        self._step_secs = float(self.get_parameter('step_size_sec').value)

        # ── Load model ────────────────────────────────────────────────────────
        self.get_logger().info(f'Loading XGBoost model from {model_dir}')
        self._booster = xgb.Booster()
        self._booster.load_model(str(model_dir / 'xgb_model.json'))
        self._le = joblib.load(str(model_dir / 'label_encoder.pkl'))
        self._n_classes = len(self._le.classes_)
        self.get_logger().info(
            f'Model loaded  [{self._n_classes} classes: {list(self._le.classes_)}]'
        )

        # ── Load tsfresh feature config ───────────────────────────────────────
        with open(config_path) as f:
            cfg = yaml.safe_load(f)
        self._tsfresh_params = cfg['tsfresh_har_features']

        # ── Per-sensor ring buffers ───────────────────────────────────────────
        retention = self._win_secs * 2
        self._buffers: dict[str, SensorBuffer] = {
            _M5_WRIST_L: SensorBuffer(max_seconds=retention),
            _M5_WRIST_R: SensorBuffer(max_seconds=retention),
            _M5_WHEEL:   SensorBuffer(max_seconds=retention),
            _POLAR:      SensorBuffer(max_seconds=retention),
            _PRESSURE:   SensorBuffer(max_seconds=retention),
        }

        # ── Inference thread coordination ─────────────────────────────────────
        self._trigger = threading.Event()
        self._busy    = threading.Event()
        self._running = True
        self._inf_thread = threading.Thread(
            target=self._inference_loop, daemon=True, name='adl_inference'
        )

        # ── Publishers ────────────────────────────────────────────────────────
        self._pred_pub = self.create_publisher(
            ActivityDailyLife,
            '/adl_classifier/prediction',
            10,
        )
        self._info_pub = self.create_publisher(
            ADLModelClassificationResult,
            '/adl_classifier/model_info',
            qos_profile=rclpy.qos.QoSPresetProfiles.SYSTEM_DEFAULT.value,
        )

        # ── Subscribers ───────────────────────────────────────────────────────
        self.create_subscription(Imu, '/M5StickC_01_data', self._cb_wrist_l, 10)
        self.create_subscription(Imu, '/M5StickC_02_data', self._cb_wrist_r, 10)
        self.create_subscription(Imu, '/M5StickC_03_data', self._cb_wheel,   10)
        self.create_subscription(
            Vector3Stamped, '/polar_acc', self._cb_polar, 10
        )
        self.create_subscription(
            PressureMap, '/pressure1', self._cb_pressure, 10
        )

        # ── Inference trigger timer ───────────────────────────────────────────
        self.create_timer(self._step_secs, self._on_timer)

        # Start inference thread after all state is initialised
        self._inf_thread.start()

        # Publish model metadata once on startup
        self._publish_model_info()

        self.get_logger().info(
            f'ADL classifier node ready  '
            f'[window={self._win_secs}s  step={self._step_secs}s]'
        )

    # ── Subscriber callbacks ──────────────────────────────────────────────────

    def _cb_wrist_l(self, msg: Imu) -> None:
        self._buffers[_M5_WRIST_L].push(
            self._imu_to_row(msg), self._stamp_to_sec(msg.header.stamp)
        )

    def _cb_wrist_r(self, msg: Imu) -> None:
        self._buffers[_M5_WRIST_R].push(
            self._imu_to_row(msg), self._stamp_to_sec(msg.header.stamp)
        )

    def _cb_wheel(self, msg: Imu) -> None:
        self._buffers[_M5_WHEEL].push(
            self._imu_to_row(msg), self._stamp_to_sec(msg.header.stamp)
        )

    def _cb_polar(self, msg: Vector3Stamped) -> None:
        self._buffers[_POLAR].push(
            {
                'linear_acceleration_x': msg.vector.x,
                'linear_acceleration_y': msg.vector.y,
                'linear_acceleration_z': msg.vector.z,
            },
            self._stamp_to_sec(msg.header.stamp),
        )

    def _cb_pressure(self, msg: PressureMap) -> None:
        # PressureMap.pressures is float32[], flattened row-major [kPa]
        # Map to pressure_0 … pressure_11 matching the training feature schema
        row = {f'pressure_{i}': float(v) for i, v in enumerate(msg.pressures)}
        # Use message header stamp if available, else wall clock
        ts = self._stamp_to_sec(msg.header.stamp) if msg.header.stamp.sec else None
        self._buffers[_PRESSURE].push(row, ts)

    # ── Timer + inference thread ──────────────────────────────────────────────

    def _on_timer(self) -> None:
        """Called every step_size_sec.  Wakes the inference thread if idle."""
        if self._busy.is_set():
            return  # tsfresh still running — drop this tick
        self._trigger.set()

    def _inference_loop(self) -> None:
        """Daemon thread: waits for trigger, runs inference, publishes."""
        while self._running:
            triggered = self._trigger.wait(timeout=1.0)
            if not triggered:
                continue
            self._trigger.clear()
            self._busy.set()
            try:
                self._run_inference()
            except Exception as exc:
                self.get_logger().error(f'Inference error: {exc}')
            finally:
                self._busy.clear()

    def _run_inference(self) -> None:
        """Extract features → XGBoost predict → publish ActivityDailyLife."""
        # 1. Guard: all buffers must have a full window before we start
        for sensor in _ALL_SENSORS:
            if not self._buffers[sensor].has_data_for(self._win_secs):
                self.get_logger().debug(f'Buffer not ready: {sensor}')
                return

        # 2. Build feature vector
        feature_row: dict = {}
        for sensor_name, modality, channels in _SENSOR_CHANNEL_CONFIG:
            window_df = self._buffers[sensor_name].get_window(self._win_secs)
            if window_df is None:
                self.get_logger().debug(f'Window empty after guard: {sensor_name}')
                return
            for channel in channels:
                if channel not in window_df.columns:
                    continue
                feats = self._extract_channel(
                    window_df[channel].values, sensor_name, modality, channel
                )
                feature_row.update(feats)

        features_df = pd.DataFrame([feature_row])
        features_df = features_df.replace(
            {np.nan: 11000, np.inf: 9000, -np.inf: -9000}
        )

        feature_names = self._booster.feature_names
        if feature_names:
            features_df = features_df.reindex(columns=feature_names, fill_value=0)

        # 3. Inference — get raw margins then apply softmax for confidence
        dmat    = xgb.DMatrix(features_df)
        margins = self._booster.predict(dmat, output_margin=True)  # (1, n_classes)

        # Numerically stable softmax
        shifted = margins - margins.max(axis=1, keepdims=True)
        exp     = np.exp(shifted)
        probs   = exp / exp.sum(axis=1, keepdims=True)   # (1, n_classes)

        pred_idx   = int(probs.argmax(axis=1)[0])
        confidence = float(probs[0, pred_idx])
        label      = self._le.inverse_transform([pred_idx])[0]

        # 4. Publish
        out             = ActivityDailyLife()
        out.header      = self._make_header()
        out.adl         = _ADL_CODE.get(label, ActivityDailyLife.ADL_UNKNOWN)
        out.confidence  = confidence
        self._pred_pub.publish(out)

        self.get_logger().info(
            f'ADL: {label:<20s}  ICF code: {out.adl:>2d}  '
            f'confidence: {confidence:.3f}'
        )

    def _extract_channel(
        self,
        values: np.ndarray,
        sensor_name: str,
        modality: str,
        channel: str,
    ) -> dict:
        """
        Run tsfresh on one channel of one sensor window.

        Returns a flat dict with keys ``{sensor}@{modality}@{channel}@{feat}``
        matching the column format produced by the batch pipeline.
        """
        from tsfresh import extract_features as _extract

        dt_start  = datetime.now()
        datetimes = [dt_start + timedelta(milliseconds=100 * i) for i in range(len(values))]

        df = pd.DataFrame({'datetime': datetimes, 'value': values})
        df['id']        = f'0@{sensor_name}@{modality}@{channel}'
        df['timestamp'] = (df['datetime'] - df['datetime'].min()).dt.total_seconds()

        features = _extract(
            df,
            column_id='id',
            column_sort='timestamp',
            column_value='value',
            default_fc_parameters=self._tsfresh_params,
            n_jobs=1,               # already in a background thread
            disable_progressbar=True,
        )

        row: dict = {}
        for idx in features.index:
            parts = idx.split('@')
            s, m, c = parts[1], parts[2], parts[3]
            for feat in features.columns:
                row[f'{s}@{m}@{c}@{feat}'] = features.loc[idx, feat]
        return row

    # ── Model metadata publisher ──────────────────────────────────────────────

    def _publish_model_info(self) -> None:
        """Publish model metadata once on node startup."""
        msg = ADLModelClassificationResult()
        msg.header               = self._make_header()
        msg.glossary             = list(self._le.classes_)
        msg.class_amount         = self._n_classes
        msg.model_type           = ['XGBoost']
        msg.model_version        = ['xgb_model.json']
        msg.device_serial_number = [
            'M5StickC_01', 'M5StickC_02', 'M5StickC_03',
            'PolarH10',    'Sensomative',
        ]
        self._info_pub.publish(msg)

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _make_header(self) -> Header:
        h     = Header()
        now   = self.get_clock().now()
        h.stamp    = now.to_msg()
        h.frame_id = 'adl_classifier'
        return h

    @staticmethod
    def _imu_to_row(msg: Imu) -> dict:
        return {
            'linear_acceleration_x': msg.linear_acceleration.x,
            'linear_acceleration_y': msg.linear_acceleration.y,
            'linear_acceleration_z': msg.linear_acceleration.z,
            'angular_velocity_x':    msg.angular_velocity.x,
            'angular_velocity_y':    msg.angular_velocity.y,
            'angular_velocity_z':    msg.angular_velocity.z,
        }

    @staticmethod
    def _stamp_to_sec(stamp) -> float:
        return float(stamp.sec) + float(stamp.nanosec) * 1e-9

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def destroy_node(self) -> None:
        self._running = False
        self._trigger.set()             # unblock the waiting inference thread
        self._inf_thread.join(timeout=2.0)
        super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = ADLClassifierNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
