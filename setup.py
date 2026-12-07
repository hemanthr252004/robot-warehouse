from glob import glob

from setuptools import find_packages, setup

package_name = 'warehouse_fleet'

setup(
    name=package_name,
    version='1.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
        ('share/' + package_name + '/launch', glob('launch/*.py')),
        ('share/' + package_name + '/maps', glob('maps/*')),
        ('share/' + package_name + '/models', glob('models/*')),
        ('share/' + package_name + '/rviz', glob('rviz/*.rviz')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Your Name',
    maintainer_email='you@example.com',
    description='GA multi-robot task allocation in a Gazebo warehouse with RViz',
    license='MIT-0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'control_panel = warehouse_fleet.control_panel:main',
            'allocator_node = warehouse_fleet.allocator_node:main',
            'task_manager_node = warehouse_fleet.task_manager_node:main',
            'viz_node = warehouse_fleet.viz_node:main',
            'validate_config = warehouse_fleet.validate_config:main',
        ],
    },
)
