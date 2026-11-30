cmake_minimum_required(VERSION 3.8)
project(panda_mock)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# ---------------- 查找系统依赖 ----------------
find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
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
find_package(Protobuf REQUIRED)

# 查找 ZeroMQ
find_package(PkgConfig REQUIRED)
pkg_check_modules(ZMQ REQUIRED libzmq)
# ------------------------------------------------

# ---------------- Protobuf 静态库 ----------------
# 假设你把生成的 .pb.cc 和 .pb.h 都放在了当前包的 proto/ 目录下
set(PROTOCOL_GENERATED_DIR "${CMAKE_CURRENT_SOURCE_DIR}/proto")

add_library(panda_protocol STATIC
    "${PROTOCOL_GENERATED_DIR}/common.pb.cc"
    "${PROTOCOL_GENERATED_DIR}/observation.pb.cc"
    "${PROTOCOL_GENERATED_DIR}/action_chunk.pb.cc"
    "${PROTOCOL_GENERATED_DIR}/control.pb.cc"
)

target_include_directories(panda_protocol PUBLIC "${PROTOCOL_GENERATED_DIR}")
target_link_libraries(panda_protocol PUBLIC protobuf::libprotobuf)
# ------------------------------------------------

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  set(ament_cmake_copyright_FOUND TRUE)
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

# ---------------- 节点编译 ----------------
add_executable(sine_traj_pub src/sine_traj_pub.cpp)
ament_target_dependencies(sine_traj_pub
  rclcpp rclcpp_action control_msgs trajectory_msgs)

add_executable(
    traj_bridge_node
    src/ros2/traj_bridge_node.cpp
    src/ros2/traj_bridge.cpp
    src/transport/zmq_client.cpp
)

target_include_directories(
    traj_bridge_node PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    /usr/local/include 
)

ament_target_dependencies(
    traj_bridge_node
    rclcpp
    rclcpp_action
    control_msgs
    trajectory_msgs
    sensor_msgs
)

# 链接自定义协议库 panda_protocol 和 ZeroMQ 库
target_link_libraries(traj_bridge_node 
    panda_protocol 
    ${ZMQ_LIBRARIES}
)
# ------------------------------------------------

# ---------------- 测试程序编译 ----------------
# 如果你想在同一个 CMake 里编译你的双机通信测试程序
# 假设你的 cpp_zmq_test.cpp 放在了 tests/ 目录下，如果没有请改成实际路径
add_executable(cpp_zmq_test tests/cpp_zmq_test.cpp)

target_include_directories(cpp_zmq_test PRIVATE 
    /usr/local/include
    ${PROTOCOL_GENERATED_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(cpp_zmq_test 
    panda_protocol 
    ${ZMQ_LIBRARIES}
)
# ------------------------------------------------

# ---------------- 安装规则 ----------------
ament_python_install_package(edgevla_runtime
  PACKAGE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../shared/edgevla_runtime/edgevla_runtime"
)

install(DIRECTORY urdf config launch
DESTINATION share/${PROJECT_NAME}
PATTERN "runtime.yaml" EXCLUDE)

install(TARGETS sine_traj_pub DESTINATION lib/${PROJECT_NAME})
install(TARGETS traj_bridge_node DESTINATION lib/${PROJECT_NAME})

ament_package()