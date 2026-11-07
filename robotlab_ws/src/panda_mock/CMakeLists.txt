cmake_minimum_required(VERSION 3.8)
project(panda_mock)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# find dependencies
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_components REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(trajectory_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(robot_state_publisher REQUIRED)
find_package(controller_manager REQUIRED)
find_package(joint_state_broadcaster REQUIRED)
find_package(joint_trajectory_controller REQUIRED)
find_package(ros2_control REQUIRED)
find_package(hardware_interface REQUIRED)
find_package(control_msgs REQUIRED)
find_package(rclcpp_action REQUIRED)


if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  # the following line skips the linter which checks for copyrights
  # comment the line when a copyright and license is added to all source files
  set(ament_cmake_copyright_FOUND TRUE)
  # the following line skips cpplint (only works in a git repo)
  # comment the line when this package is in a git repo and when
  # a copyright and license is added to all source files
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

add_executable(sine_traj_pub src/sine_traj_pub.cpp)
ament_target_dependencies(sine_traj_pub
rclcpp rclcpp_action control_msgs trajectory_msgs)

add_executable(
    traj_bridge_node
    src/traj_bridge_node.cpp
    src/traj_bridge.cpp
)
target_include_directories(
    traj_bridge_node PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)
ament_target_dependencies(
    traj_bridge_node
    rclcpp
    rclcpp_action
    control_msgs
    trajectory_msgs
    sensor_msgs
)

install(DIRECTORY urdf config launch
DESTINATION share/${PROJECT_NAME})
#ROS 2 规定，所有的模型、配置、Launch 文件，都必须放在 install/share/包名/ 下面

install(TARGETS sine_traj_pub DESTINATION lib/${PROJECT_NAME})
# ROS 2 的 ros2 run <package> <executable> 指令，默认是去 install/lib/包名/ 下面找可执行文件的

install(TARGETS traj_bridge_node DESTINATION lib/${PROJECT_NAME})
ament_package()
