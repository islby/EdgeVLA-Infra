#include "panda_mock/ros2/traj_bridge.hpp"

int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);

    rclcpp::spin(
        std::make_shared<panda_mock::TrajBridge>()
    );

    rclcpp::shutdown();

    return 0;
}
