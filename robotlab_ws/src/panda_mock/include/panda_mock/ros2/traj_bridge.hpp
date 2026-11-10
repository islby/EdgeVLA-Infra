#pragma once

#include <rclcpp/rclcpp.hpp>
#include <rclcpp_action/rclcpp_action.hpp>
#include <control_msgs/action/follow_joint_trajectory.hpp>
#include <trajectory_msgs/msg/joint_trajectory.hpp>
#include <sensor_msgs/msg/joint_state.hpp>

#include "panda_mock/buffer/bounded_queue.hpp"
#include "panda_mock/traj_chunk.hpp"
#include "panda_mock/safety/joint_limits.hpp"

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
    using GoalHandle = rclcpp_action::ClientGoalHandle<Follow>;
    enum class GoalState {
        Idle,
        Sending,       // 已发送，等待接受/拒绝
        Active,        // 已接受，等待 Result
        Canceling,     // 已请求取消，仍等待 Result
        Fault          // 状态不确定，暂停发送
    };
    rclcpp_action::Client<Follow> :: SharedPtr action_client_;
    panda_utils::BoundedQueue<panda_mock::TrajChunk> queue_;
    std::jthread net_thread_;
    
    rclcpp::TimerBase::SharedPtr timer_;
    
    std::unordered_set<uint64_t> seen_seqs_;

    GoalState goal_state_ = GoalState::Idle;

    //多线程的时候 还要加锁！！！
    std::optional<TrajChunk> pending_chunk_;//防止 Server 未准备好导致丢数据
    GoalHandle::SharedPtr active_goal_;
    uint64_t current_goal_seq_ = 0; //正在等待响应或执行的 Goal 对应序号
    uint64_t last_validated_seq_ = 0; //已通过校验并进入本地调度的最大序号
    uint64_t last_accepted_seq_ = 0; //Server 明确接受的最大序号
    void try_send_pending();


    void net_loop(std::stop_token st);
    void drain_and_forward();
    bool validate(const panda_mock::TrajChunk& c);
void forward_to_controller(const panda_mock::TrajChunk& c);

};





}
