# =============================================================================
# ros-adl-classifier — ROS2 Humble + ML stack, CPU-only, x86_64
# Multi-stage build:
#   Stage 1 (builder)  — builds the ROS2 Python package with colcon
#   Stage 2 (runtime)  — minimal runtime image with ML dependencies
# =============================================================================

# ── Stage 1: Build the ROS2 workspace ────────────────────────────────────────

FROM ros:humble AS builder

WORKDIR /build/ros_ws

COPY ros_ws/src           ./src
COPY healthcare_msgs/     ./src/healthcare_msgs/

RUN bash -c "\
    source /opt/ros/humble/setup.bash && \
    colcon build \
        --packages-select healthcare_msgs adl_classifier \
        --cmake-args -DCMAKE_BUILD_TYPE=Release \
    "

# ── Stage 2: Runtime image ───────────────────────────────────────────────────
FROM ros:humble-ros-base AS runtime

ARG UID=1000
ARG GID=1000

# ── Environment ───────────────────────────────────────────────────────────────
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    MPLBACKEND=Agg \
    ROS_DOMAIN_ID=0 \
    ROS_LOG_DIR=/app/logs \
    ROS_HOME=/app/.ros

WORKDIR /app


RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        python3-pip \
        python3-dev \
        libgomp1 \
        libfontconfig1 \
        libfreetype6 \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# ── Python ML dependencies ───────────────────────────────────────────────────

COPY requirements-prod.txt ./

RUN pip3 install --no-cache-dir --upgrade pip \
    && pip3 install --no-cache-dir -r requirements-prod.txt

# ── Application source code ───────────────────────────────────────────────────

COPY src/     ./src/
COPY scripts/ ./scripts/
COPY config/  ./config/

# ── ROS2 workspace (pre-built in stage 1) ────────────────────────────────────
COPY --from=builder /build/ros_ws/install ./ros_ws/install

# ── Docker entrypoint (sources ROS + workspace before any CMD) ───────────────
COPY docker/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

# Source ROS automatically in every interactive bash shell (docker exec included)
RUN echo "source /opt/ros/humble/setup.bash" >> /etc/bash.bashrc \
    && echo "[ -f /app/ros_ws/install/setup.bash ] && source /app/ros_ws/install/setup.bash" >> /etc/bash.bashrc

# ── Runtime directory skeleton ────────────────────────────────────────────────
RUN mkdir -p \
        data/raw \
        data/features \
        data/models \
        results \
        logs \
        .ros

# ── Non-root user ─────────────────────────────────────────────────────────────
RUN groupadd --gid ${GID} appuser \
    && useradd --uid ${UID} --gid ${GID} --no-create-home appuser \
    && chown -R appuser:appuser /app /entrypoint.sh

USER appuser

# ── Build-time smoke tests ────────────────────────────────────────────────────
# Test 1: ML packages import correctly
RUN python3 - <<'EOF'
import xgboost, tsfresh, pandas, numpy, sklearn, matplotlib, yaml, joblib, tqdm
print("ML smoke test passed — all packages imported successfully")
EOF

# Test 2: ROS2 Python bindings are reachable (including healthcare_msgs)
RUN bash -c "\
    source /opt/ros/humble/setup.bash && \
    source /app/ros_ws/install/setup.bash && \
    python3 -c '\
import rclpy, sensor_msgs, geometry_msgs, std_msgs; \
from healthcare_msgs.msg import ActivityDailyLife, ADLModelClassificationResult, PressureMap; \
print(\"ROS2 smoke test passed — healthcare_msgs OK\")' \
    "

# ── Entrypoint + default command ─────────────────────────────────────────────
ENTRYPOINT ["/entrypoint.sh"]


CMD ["python3", "scripts/run_feature_extraction.py"]
