import os
from glob import glob
from setuptools import find_packages, setup

package_name = 'adl_classifier'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        # ament resource index marker — required for ros2 run discovery
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        # install launch files
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='SCAI Lab',
    maintainer_email='scai@example.com',
    description='ADL classifier ROS2 node for wheelchair user activity recognition',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'adl_classifier_node   = adl_classifier.adl_classifier_node:main',
            'synthetic_sensor_node = adl_classifier.synthetic_sensor_publisher:main',
        ],
    },
)
