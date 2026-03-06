"""
test_with_synthetic.launch.py

Launches the ADL classifier node together with the synthetic sensor publisher
in a single process group so DDS discovery is guaranteed.

Usage
-----
  ros2 launch adl_classifier test_with_synthetic.launch.py
  ros2 launch adl_classifier test_with_synthetic.launch.py adl_mode:=self_propulsion
  ros2 launch adl_classifier test_with_synthetic.launch.py adl_mode:=arm_raises rate_hz:=20.0
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    return LaunchDescription([
        DeclareLaunchArgument(
            'adl_mode',
            default_value='resting',
            description='Simulated motion profile: resting | self_propulsion | '
                        'arm_raises | eating | pressure_relief',
        ),
        DeclareLaunchArgument(
            'rate_hz',
            default_value='10.0',
            description='Publish rate of the synthetic sensor publisher (Hz)',
        ),
        DeclareLaunchArgument(
            'window_size_sec',
            default_value='5.0',
            description='Sliding window length for the classifier (seconds)',
        ),

        Node(
            package='adl_classifier',
            executable='adl_classifier_node',
            name='adl_classifier',
            output='screen',
            parameters=[{
                'window_size_sec': LaunchConfiguration('window_size_sec'),
            }],
        ),

        Node(
            package='adl_classifier',
            executable='synthetic_sensor_node',
            name='synthetic_sensor_publisher',
            output='screen',
            parameters=[{
                'adl_mode': LaunchConfiguration('adl_mode'),
                'rate_hz':  LaunchConfiguration('rate_hz'),
            }],
        ),
    ])
