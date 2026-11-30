#pragma once

#include <rclcpp/rclcpp.hpp>
#include <rclcpp_action/rclcpp_action.hpp>
#include <control_msgs/action/follow_joint_trajectory.hpp>
#include <trajectory_msgs/msg/joint_trajectory.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include "observation.pb.h"
#include "panda_mock/safety/joint_limits.hpp"
#include "panda_mock/safety/watchdog.hpp"
#include "panda_mock/transport/protocol_codec.hpp"
#include "panda_mock/transport/zmq_client.hpp"
#include "panda_mock/data/action_chunk.hpp"

#include <thread>
#include <atomic>
#include <optional>

#include <zmq_addon.hpp>
#include <zmq.h>
#include <fstream>
#include <chrono>
#include <unordered_map>

namespace panda_mock {

using Follow = control_msgs::action::FollowJointTrajectory;

class TrajBridge : public rclcpp::Node {
public:
    TrajBridge();
    ~TrajBridge() override;

private:
    // --- 1. 线程与 ZMQ 通信 ---
    void net_loop(std::stop_token st);
    std::jthread net_thread_;
    std::unique_ptr<ZMQClient> zmq_client_;
    std::string server_ip;
    std::string ready_endpoint_, policy_name_, backend_name_;
    std::string action_endpoint_;
    std::string observation_endpoint_;
    std::string metrics_path_;
    int64_t action_step_ns_;
    int64_t max_chunk_horizon_;
    int64_t network_poll_ms_;
    std::atomic<bool> safe_action_requested_{false};

    // --- 2. 看门狗与安全保护  ---
    void check_watchdogs();
    rclcpp::TimerBase::SharedPtr safety_timer_; // 100ms 兜底定时器
    std::atomic<bool> has_sent_safe_action_{false};

    panda_utils::Watchdog spark_watchdog_{1, "Spark"};
    panda_utils::Watchdog libero_watchdog_{1, "LIBERO"};
    
    void send_safe_action_to_libero();

    // --- 3. 数据校验 ---
    bool validate(const panda_utils::PolicyActionChunk& c);

    // --- 4. (可选/保留) ROS Action Client ---
    // 如果不直接发 ROS Action 给真机了，这部分连同 .cpp 里的 forward_to_controller 都可以删。
    using GoalHandle = rclcpp_action::ClientGoalHandle<Follow>;
    rclcpp_action::Client<Follow>::SharedPtr action_client_;
    void forward_to_controller(const panda_utils::PolicyActionChunk& c);

};

} // namespace panda_mock