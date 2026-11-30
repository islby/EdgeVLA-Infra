"""Adapt the shared runtime YAML to ROS parameters at launch time."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from edgevla_runtime import load_runtime_config


def launch_bridge(context):
    cfg = load_runtime_config(LaunchConfiguration('config').perform(context))
    cfg.prepare_run('robot')
    # Explicit types keep ROS from interpreting strings as YAML scalars.
    parameters = {key: ParameterValue(value, value_type=type(value))
                  for key, value in cfg.robot_parameters().items()}
    return [Node(package='panda_mock', executable='traj_bridge_node',
                 name='traj_bridge', output='screen', parameters=[parameters])]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('config', description='Absolute path to shared runtime.yaml'),
        OpaqueFunction(function=launch_bridge),
    ])
