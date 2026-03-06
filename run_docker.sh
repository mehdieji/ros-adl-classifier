#!/usr/bin/env bash
# =============================================================================
# run_docker.sh — menu-driven launcher for ros-adl-classifier
# Delegates all container configuration to docker-compose.yml.
# =============================================================================
set -e

IMAGE_NAME="ros-adl-classifier:latest"

echo "======================================"
echo " ROS ADL Classifier Docker Runner"
echo "======================================"

# Ensure host-side mount directories exist and are accessible by the container user
mkdir -p data/raw data/features data/models results logs
chmod a+w results logs
chmod -R a+rX data/models

# Build image via compose if it doesn't exist locally
if [[ "$(docker images -q $IMAGE_NAME 2>/dev/null)" == "" ]]; then
    echo "Docker image not found — building via docker compose..."
    docker compose build
else
    echo "Docker image already exists. Skipping build."
    echo "  To force a rebuild: docker compose build --no-cache"
fi

echo ""
echo "Choose task to run:"
echo "  1) Feature extraction            (scripts/run_feature_extraction.py)"
echo "  2) Realtime classifier demo      (scripts/realtime_clf.py, no ROS)"
echo "  3) Generate ADL event plots      (scripts/generate_adl_event_plots.py)"
echo "  4) ROS2 ADL classifier node      (ros2 run adl_classifier adl_classifier_node)"
echo "  5) Interactive shell             (ROS2 pre-sourced; try: ros2 topic list)"
echo "  6) Synthetic sensor publisher    (ros2 run adl_classifier synthetic_sensor_node)"
echo "  7) Test: classifier + synthetic  (ros2 launch adl_classifier test_with_synthetic.launch.py)"
echo ""

read -rp "Enter option [1-7]: " option

case $option in
1)
    echo "Running batch feature extraction..."
    docker compose run --rm feature-extraction
    ;;
2)
    echo "Running realtime classifier demo (no ROS required)..."
    docker compose run --rm realtime-clf
    ;;
3)
    echo "Generating ADL event plots..."
    docker compose run --rm plot
    ;;
4)
    echo "Starting ROS2 ADL classifier node..."
    echo "  Subscribing to: /M5StickC_01_data  /M5StickC_02_data  /M5StickC_03_data"
    echo "                  /polar_acc  /pressure1"
    echo "  Publishing to:  /adl_classifier/prediction"
    echo "  Stop with Ctrl-C"
    docker compose run --rm adl-node
    ;;
5)
    echo "Opening interactive shell..."
    echo "  Source ROS manually if needed:"
    echo "    source /opt/ros/humble/setup.bash"
    echo "    source /app/ros_ws/install/setup.bash"
    docker compose run --rm shell
    ;;
6)
    echo "Running synthetic sensor publisher..."
    echo "  adl_mode options: resting | self_propulsion | arm_raises | eating | pressure_relief"
    read -rp "  adl_mode [resting]: " adl_mode
    adl_mode="${adl_mode:-resting}"
    docker compose run --rm synthetic-sensor \
        ros2 run adl_classifier synthetic_sensor_node \
        --ros-args -p adl_mode:="$adl_mode"
    ;;
7)
    echo "Launching classifier + synthetic sensor publisher..."
    echo "  adl_mode options: resting | self_propulsion | arm_raises | eating | pressure_relief"
    read -rp "  adl_mode [resting]: " adl_mode
    adl_mode="${adl_mode:-resting}"
    docker compose run --rm test-launch \
        ros2 launch adl_classifier test_with_synthetic.launch.py adl_mode:="$adl_mode"
    ;;
*)
    echo "Invalid option."
    exit 1
    ;;
esac

echo ""
echo "Done."
