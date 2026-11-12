from launch import LaunchDescription
from launch_ros.actions import Node
from launch.substitutions import Command, FindExecutable
from launch_ros.parameter_descriptions import ParameterValue
from launch.actions import RegisterEventHandler, EmitEvent
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():
    pkg = get_package_share_directory('panda_mock')
    xacro_file = os.path.join(pkg,'urdf','panda_mock.urdf.xacro')
    ctrl_yaml = os.path.join(pkg,'config','ros2_control.yaml')
    robot_description = ParameterValue(
        Command([FindExecutable(name='xacro'), ' ', xacro_file]),
        value_type=str
    )
    rsp = Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            parameters=[{'robot_description': robot_description}],
            output='screen',
        )
    
    rviz_config = os.path.join(pkg, 'config', 'display.rviz')
    rviz_args = ['-d', rviz_config] if os.path.exists(rviz_config) else []

    rviz = Node(
        package='rviz2',
        executable='rviz2',
        arguments=rviz_args,
        output='screen',
    )
    
    # MOCK HARDWARE：ros2_control_node 由 URDF 里的 mock_components 提供接口
    cm = Node(
    package='controller_manager',
    executable='ros2_control_node',
    parameters=[{'robot_description': robot_description},
    ctrl_yaml],
    output='screen',
    )
    #顺序启动：joint_state_broadcaster → joint_trajectory_controller
    jsb_spawner = Node(
    package='controller_manager',
    executable='spawner',
    arguments=['joint_state_broadcaster','-c','/controller_manager'],
    output='screen',
    )

    jtc_spawner = Node(
    package='controller_manager',
    executable='spawner',
    arguments=['joint_trajectory_controller','-c',
    '/controller_manager'],
    output='screen',
    )

    traj_bridge = Node(
        package='panda_mock',
        executable='traj_bridge_node',
        name='traj_bridge',
        output='screen',
        parameters=[{
            # 这里的 IP 改成你 Spark 的真实 IP 和端口
            'server_ip': 'tcp://192.168.5.36:5555' 
        }]
    )
# 等 controller_manager 起来后再 spawn
    return LaunchDescription([rsp, cm,RegisterEventHandler(
            OnProcessExit(target_action=cm,
                on_exit=EmitEvent(event=Shutdown(reason='cm exited')))
                ),
                jsb_spawner,
                jtc_spawner,
                traj_bridge,
                rviz,
                ])