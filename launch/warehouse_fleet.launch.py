"""One launch file for everything:
Gazebo (AWS small warehouse) + 5 robots + GA allocator + task manager + RViz visualisation.

  ros2 launch warehouse_fleet warehouse_fleet.launch.py
  ros2 launch warehouse_fleet warehouse_fleet.launch.py gui:=false rviz:=true
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, IncludeLaunchDescription,
                            SetEnvironmentVariable, TimerAction)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from warehouse_fleet.config import load_config


def generate_launch_description():
    pkg = get_package_share_directory('warehouse_fleet')
    aws = get_package_share_directory('aws_robomaker_small_warehouse_world')
    gazebo_ros = get_package_share_directory('gazebo_ros')
    cfg = load_config()

    world = os.path.join(aws, 'worlds', 'no_roof_small_warehouse', 'no_roof_small_warehouse.world')
    models = os.path.join(aws, 'models')
    old = os.environ.get('GAZEBO_MODEL_PATH', '')

    # ---- one SDF per robot (name + colour filled into the template) ---------------
    with open(os.path.join(pkg, 'models', 'robot.sdf.template')) as f:
        template = f.read()
    out_dir = '/tmp/warehouse_fleet_models'
    os.makedirs(out_dir, exist_ok=True)
    spawns = []
    for i, r in enumerate(cfg['robots']):
        sdf = (template.replace('__NAME__', r['name'])
               .replace('__R__', str(r['color'][0])).replace('__G__', str(r['color'][1]))
               .replace('__B__', str(r['color'][2])))
        path = os.path.join(out_dir, r['name'] + '.sdf')
        with open(path, 'w') as f:
            f.write(sdf)
        spawns.append(TimerAction(period=3.0 + 0.8 * i, actions=[Node(
            package='gazebo_ros', executable='spawn_entity.py', output='screen',
            arguments=['-file', path, '-entity', r['name'],
                       '-x', str(r['x']), '-y', str(r['y']), '-z', '0.0', '-Y', str(r['yaw'])])]))

    sim_time = {'use_sim_time': True}
    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='true', description='start gzclient'),
        DeclareLaunchArgument('rviz', default_value='true', description='start RViz'),
        SetEnvironmentVariable('GAZEBO_MODEL_PATH', models + (os.pathsep + old if old else '')),

        IncludeLaunchDescription(PythonLaunchDescriptionSource(
            os.path.join(gazebo_ros, 'launch', 'gzserver.launch.py')),
            launch_arguments={'world': world}.items()),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(
            os.path.join(gazebo_ros, 'launch', 'gzclient.launch.py')),
            condition=IfCondition(LaunchConfiguration('gui'))),

        *spawns,

        Node(package='tf2_ros', executable='static_transform_publisher', output='log',
             arguments=['0', '0', '0', '0', '0', '0', 'map', 'world']),
        Node(package='warehouse_fleet', executable='allocator_node', output='screen',
             parameters=[sim_time]),
        Node(package='warehouse_fleet', executable='task_manager_node', output='screen',
             parameters=[sim_time]),
        Node(package='warehouse_fleet', executable='viz_node', output='log',
             parameters=[sim_time]),
        Node(package='rviz2', executable='rviz2', output='log', parameters=[sim_time],
             arguments=['-d', os.path.join(pkg, 'rviz', 'warehouse_fleet.rviz')],
             condition=IfCondition(LaunchConfiguration('rviz'))),
    ])
