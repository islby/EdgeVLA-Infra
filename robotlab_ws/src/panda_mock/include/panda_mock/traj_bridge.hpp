#pragma once

#include <rclcpp/rclcpp.hpp>
#include <rclcpp_action/rclcpp_action.hpp>
#include <control_msgs/action/follow_joint_trajectory.hpp>
#include <trajectory_msgs/msg/joint_trajectory.hpp>
#include <sensor_msgs/msg/joint_state.hpp>

#include "panda_mock/bounded_queue.hpp"
#include "panda_mock/traj_chunk.hpp"
#include "panda_mock/joint_limits.hpp"

#include <thread>
#include <atomic>
#include <unordered_set>


namespace panda_mock{
using Follow = control_msgs::action::FollowJointTrajectory;

class TrajBridge :public rclcpp::Node{
public:
    TrajBridge();
    ~TrajBridge() override;


private:
    rclcpp_action::Client<Follow> :: SharedPtr action_client_;
    panda_utils::BoundedQueue<panda_mock::TrajChunk> queue_;
    std::jthread net_thread_;
    
    rclcpp::TimerBase::SharedPtr timer_;
    uint64_t last_seq_ = 0;
    std::unordered_set<uint64_t> seen_seqs_;

    void net_loop(std::stop_token st);
    void drain_and_forward();
    bool validate(const panda_mock::TrajChunk& c);
void forward_to_controller(const panda_mock::TrajChunk& c);

};





}