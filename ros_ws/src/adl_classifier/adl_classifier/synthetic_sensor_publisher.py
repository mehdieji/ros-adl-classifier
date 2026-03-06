"""
synthetic_sensor_publisher.py — publishes synthetic sensor data to all five
ADL classifier topics so the classifier node can be tested without real hardware.

Usage
-----
  ros2 run adl_classifier synthetic_sensor_node

Parameters
----------
  rate_hz      (double)  Publish rate per sensor in Hz          [default: 10.0]
  duration_sec (double)  Stop after this many seconds (0 = run forever) [default: 0.0]
  adl_mode     (string)  Simulated motion profile: resting | self_propulsion |
                         arm_raises | eating | pressure_relief             [default: resting]

Topics published
----------------
  /M5StickC_01_data   sensor_msgs/Imu            M5 Wrist Left
  /M5StickC_02_data   sensor_msgs/Imu            M5 Wrist Right
  /M5StickC_03_data   sensor_msgs/Imu            M5 Wheel
  /polar_acc          geometry_msgs/Vector3Stamped  Polar Chest
  /pressure1          healthcare_msgs/PressureMap   Sensomative mat (12 cells)
"""

import time

import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Vector3Stamped
from sensor_msgs.msg import Imu
from std_msgs.msg import Header

from healthcare_msgs.msg import PressureMap


# ── Per-ADL motion profiles ───────────────────────────────────────────────────
# Each profile returns (lin_acc_scale, ang_vel_scale, wheel_ang_scale,
#                       pressure_mean, pressure_noise)
_PROFILES = {
    'resting': dict(
        wrist_acc=0.05, wrist_gyro=0.05,
        wheel_acc=0.05, wheel_gyro=0.05,
        chest_acc=0.05,
        pressure_mean=80.0,  pressure_noise=2.0,
    ),
    'self_propulsion': dict(
        wrist_acc=1.5,  wrist_gyro=3.0,
        wheel_acc=2.0,  wheel_gyro=15.0,
        chest_acc=0.8,
        pressure_mean=90.0,  pressure_noise=8.0,
    ),
    'arm_raises': dict(
        wrist_acc=2.5,  wrist_gyro=4.0,
        wheel_acc=0.1,  wheel_gyro=0.1,
        chest_acc=1.5,
        pressure_mean=75.0,  pressure_noise=5.0,
    ),
    'eating': dict(
        wrist_acc=0.8,  wrist_gyro=1.5,
        wheel_acc=0.05, wheel_gyro=0.05,
        chest_acc=0.2,
        pressure_mean=85.0,  pressure_noise=3.0,
    ),
    'pressure_relief': dict(
        wrist_acc=1.0,  wrist_gyro=1.0,
        wheel_acc=0.1,  wheel_gyro=0.1,
        chest_acc=0.5,
        pressure_mean=30.0,  pressure_noise=20.0,   # pressure drops during relief
    ),
}
_DEFAULT_PROFILE = 'resting'


class SyntheticSensorPublisher(Node):
    """Publishes synthetic multi-modal sensor data at a fixed rate."""

    def __init__(self) -> None:
        super().__init__('synthetic_sensor_publisher')

        self.declare_parameter('rate_hz',      10.0)
        self.declare_parameter('duration_sec',  0.0)
        self.declare_parameter('adl_mode', _DEFAULT_PROFILE)

        rate_hz      = self.get_parameter('rate_hz').value
        self._duration = float(self.get_parameter('duration_sec').value)
        mode         = self.get_parameter('adl_mode').value

        self._profile = _PROFILES.get(mode, _PROFILES[_DEFAULT_PROFILE])
        if mode not in _PROFILES:
            self.get_logger().warn(
                f"Unknown adl_mode '{mode}'. "
                f"Valid options: {list(_PROFILES)}. "
                f"Falling back to '{_DEFAULT_PROFILE}'."
            )

        self._pub_imu1     = self.create_publisher(Imu,             '/M5StickC_01_data', 10)
        self._pub_imu2     = self.create_publisher(Imu,             '/M5StickC_02_data', 10)
        self._pub_imu3     = self.create_publisher(Imu,             '/M5StickC_03_data', 10)
        self._pub_polar    = self.create_publisher(Vector3Stamped,  '/polar_acc',        10)
        self._pub_pressure = self.create_publisher(PressureMap,     '/pressure1',        10)

        self._frame_count = 0
        self._start_time  = time.monotonic()

        period = 1.0 / rate_hz
        self._timer = self.create_timer(period, self._publish_frame)

        self.get_logger().info(
            f'Synthetic sensor publisher started  '
            f'[rate={rate_hz} Hz  mode={mode}  '
            f'duration={"∞" if self._duration == 0 else f"{self._duration}s"}]'
        )

    # ── Timer callback ────────────────────────────────────────────────────────

    def _publish_frame(self) -> None:
        if self._duration > 0 and (time.monotonic() - self._start_time) >= self._duration:
            self.get_logger().info(
                f'Duration reached — published {self._frame_count} frames. Shutting down.'
            )
            self._timer.cancel()
            rclpy.shutdown()
            return

        now  = self.get_clock().now().to_msg()
        p    = self._profile

        # M5 Wrist Left & Right (similar motion, small independent noise)
        for pub in (self._pub_imu1, self._pub_imu2):
            pub.publish(self._make_imu(
                now,
                acc_scale=p['wrist_acc'],
                gyro_scale=p['wrist_gyro'],
            ))

        # M5 Wheel (stronger angular velocity when propelling)
        self._pub_imu3.publish(self._make_imu(
            now,
            acc_scale=p['wheel_acc'],
            gyro_scale=p['wheel_gyro'],
        ))

        # Polar Chest accelerometer
        polar = Vector3Stamped()
        polar.header = self._make_header(now)
        polar.vector.x = float(np.random.randn() * p['chest_acc'])
        polar.vector.y = float(np.random.randn() * p['chest_acc'])
        polar.vector.z = 9.81 + float(np.random.randn() * p['chest_acc'] * 0.1)
        self._pub_polar.publish(polar)

        # Sensomative pressure mat (12 cells, kPa)
        pmap = PressureMap()
        pmap.header = self._make_header(now)
        pmap.pressures = [
            float(p['pressure_mean'] + np.random.randn() * p['pressure_noise'])
            for _ in range(12)
        ]
        self._pub_pressure.publish(pmap)

        self._frame_count += 1
        if self._frame_count % 50 == 0:
            self.get_logger().info(f'Published {self._frame_count} frames  (mode={self.get_parameter("adl_mode").value})')

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _make_header(self, stamp) -> Header:
        h = Header()
        h.stamp    = stamp
        h.frame_id = 'synthetic'
        return h

    def _make_imu(self, stamp, acc_scale: float, gyro_scale: float) -> Imu:
        msg = Imu()
        msg.header = self._make_header(stamp)
        msg.linear_acceleration.x = float(np.random.randn() * acc_scale)
        msg.linear_acceleration.y = float(np.random.randn() * acc_scale)
        msg.linear_acceleration.z = 9.81 + float(np.random.randn() * acc_scale * 0.1)
        msg.angular_velocity.x    = float(np.random.randn() * gyro_scale)
        msg.angular_velocity.y    = float(np.random.randn() * gyro_scale)
        msg.angular_velocity.z    = float(np.random.randn() * gyro_scale)
        return msg


def main(args=None) -> None:
    rclpy.init(args=args)
    node = SyntheticSensorPublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
