from launch import LaunchDescription
from launch_ros.actions import Node
import os

def generate_launch_description():
    # 直接启动你的 TrajBridge 节点
    traj_bridge = Node(
        package='panda_mock',
        executable='traj_bridge_node',
        name='traj_bridge',
        output='screen',
        parameters=[{
            # Spark 的 IP 和端口
            'server_ip': 'tcp://192.168.5.36:5555' 
        }]
    )

    
    '''
    from launch_ros.actions import Node
    from launch.substitutions import Command, FindExecutable
    from launch_ros.parameter_descriptions import ParameterValue
    from ament_index_python.packages import get_package_share_directory
    
    pkg = get_package_share_directory('panda_mock')
    xacro_file = os.path.join(pkg, 'urdf', 'panda_mock.urdf.xacro')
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
    rviz = Node(
        package='rviz2',
        executable='rviz2',
        output='screen',
    )
    return LaunchDescription([traj_bridge, rsp, rviz])
    '''

    return LaunchDescription([
        traj_bridge
    ])