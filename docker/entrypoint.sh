#!/bin/bash
# =============================================================================
# Docker entrypoint for ros-adl-classifier
#
# Sourced automatically via ENTRYPOINT — never call this manually.
# Guarantees that every process started by CMD or `docker run ... <cmd>`
# sees a fully initialised ROS2 + workspace environment.
# =============================================================================
set -e

# ROS2 Humble base installation
source /opt/ros/humble/setup.bash

# Built adl_classifier workspace (adds adl_classifier to PYTHONPATH + PATH)
if [ -f /app/ros_ws/install/setup.bash ]; then
    source /app/ros_ws/install/setup.bash
fi

exec "$@"
