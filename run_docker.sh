#!/usr/bin/env bash
# =============================================================================
# run_docker.sh — build and run the ros-adl-classifier Docker image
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

# Build the image if it doesn't exist locally
if [[ "$(docker images -q $IMAGE_NAME 2>/dev/null)" == "" ]]; then
    echo "Docker image not found — building..."
    _uid=$(id -u)
    _gid=$(id -g)
    docker build \
        --build-arg UID="$_uid" \
        --build-arg GID="$_gid" \
        -t "$IMAGE_NAME" .
else
    echo "Docker image already exists. Skipping build."
    echo "  To force a rebuild: docker build --no-cache -t $IMAGE_NAME ."
fi

echo ""
echo "Choose task to run:"
echo "  1) Feature extraction            (scripts/run_feature_extraction.py)"
echo "  2) Realtime classifier demo      (scripts/realtime_clf.py, no ROS)"
echo "  3) Generate ADL event plots      (scripts/generate_adl_event_plots.py)"
echo "  4) ROS2 ADL classifier node      (ros2 run adl_classifier adl_classifier_node)"
echo "  5) Interactive shell"
echo "  6) Synthetic sensor publisher    (ros2 run adl_classifier synthetic_sensor_node)"
echo "  7) Test: classifier + synthetic  (ros2 launch adl_classifier test_with_synthetic.launch.py)"
echo ""

read -rp "Enter option [1-7]: " option

# Common volume mounts shared by most tasks
BASE_VOLS=(
    -v "$(pwd)/data:/app/data"
    -v "$(pwd)/results:/app/results"
    -v "$(pwd)/logs:/app/logs"
)

case $option in
1)
    echo "Running batch feature extraction..."
    docker run --rm \
        "${BASE_VOLS[@]}" \
        "$IMAGE_NAME" \
        python3 scripts/run_feature_extraction.py
    ;;
2)
    echo "Running realtime classifier demo (synthetic data, no ROS required)..."
    docker run --rm \
        "${BASE_VOLS[@]}" \
        "$IMAGE_NAME" \
        python3 scripts/realtime_clf.py
    ;;
3)
    echo "Generating ADL event plots..."
    docker run --rm \
        "${BASE_VOLS[@]}" \
        "$IMAGE_NAME" \
        python3 scripts/generate_adl_event_plots.py
    ;;
4)
    echo "Starting ROS2 ADL classifier node..."
    echo ""
    echo "  Subscribing to:"
    echo "    /M5StickC_01_data  /M5StickC_02_data  /M5StickC_03_data"
    echo "    /polar_acc  /pressure1"
    echo "  Publishing to: /adl_classifier/prediction"
    echo ""
    echo "  Stop with Ctrl-C"
    echo ""
    # --network host: required for ROS2 DDS discovery to reach the host ROS graph.
    # config/ is mounted so you can tune feature_config.yaml without rebuilding.
    docker run --rm \
        --network host \
        "${BASE_VOLS[@]}" \
        -v "$(pwd)/config:/app/config" \
        -e "ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-0}" \
        "$IMAGE_NAME" \
        ros2 run adl_classifier adl_classifier_node
    ;;
5)
    echo "Opening interactive container shell..."
    echo "  ROS2 environment is pre-sourced by the entrypoint."
    echo "  Try: ros2 topic list"
    docker run --rm -it \
        --network host \
        "${BASE_VOLS[@]}" \
        -v "$(pwd)/config:/app/config" \
        -e "ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-0}" \
        "$IMAGE_NAME" \
        bash
    ;;
6)
    echo "Running synthetic sensor publisher (publishes to all 5 sensor topics)..."
    echo "  adl_mode options: resting | self_propulsion | arm_raises | eating | pressure_relief"
    read -rp "  adl_mode [resting]: " adl_mode
    adl_mode="${adl_mode:-resting}"
    docker run --rm \
        --network host \
        "${BASE_VOLS[@]}" \
        -e "ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-0}" \
        "$IMAGE_NAME" \
        ros2 run adl_classifier synthetic_sensor_node \
            --ros-args -p adl_mode:="$adl_mode"
    ;;
7)
    echo "Launching classifier + synthetic sensor publisher in a single container..."
    echo "  adl_mode options: resting | self_propulsion | arm_raises | eating | pressure_relief"
    read -rp "  adl_mode [resting]: " adl_mode
    adl_mode="${adl_mode:-resting}"
    docker run --rm \
        --network host \
        "${BASE_VOLS[@]}" \
        -v "$(pwd)/config:/app/config" \
        -e "ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-0}" \
        "$IMAGE_NAME" \
        ros2 launch adl_classifier test_with_synthetic.launch.py adl_mode:="$adl_mode"
    ;;
*)
    echo "Invalid option."
    exit 1
    ;;
esac

echo ""
echo "Done."
