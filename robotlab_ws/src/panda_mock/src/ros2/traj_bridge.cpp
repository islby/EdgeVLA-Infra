#include "panda_mock/ros2/traj_bridge.hpp"
using namespace std::chrono_literals;
namespace panda_mock{

    TrajBridge::TrajBridge():Node("traj_bridge"),queue_(8)
   {
        server_ip = this->declare_parameter<std::string>("server_ip", "tcp://192.168.5.36:5555");
        // 网络侧独立线程，不进 executor
        net_thread_ = std::jthread([this](std::stop_token st){
            net_loop(st);
        });
        // ROS 100 Hz 消费 + 转发
        timer_ = create_wall_timer(10ms,[this]{drain_and_forward();});
        
        action_client_ = rclcpp_action::create_client<Follow>(
        this,"/joint_trajectory_controller/follow_joint_trajectory");
        
        RCLCPP_INFO(get_logger(),
        "traj_bridge ready (MOCK HARDWARE, not real-robot deployment)");

    }
    TrajBridge::~TrajBridge(){
        queue_.close();
        // jthread 析构：request_stop + join
    }
    void TrajBridge::net_loop(std::stop_token st){
        zmq::context_t context(1);
        zmq::socket_t socket(context, zmq::socket_type::dealer);
        std::printf("get in network loop\n");
        socket.connect(server_ip);
        socket.set(zmq::sockopt::rcvtimeo,1000);
        RCLCPP_INFO(get_logger(), "Network thread connected to %s", server_ip.c_str());
        uint64_t msg_id = 0;
        while(!st.stop_requested()){
            // 【测试阶段】伪造一个 Observation 发过去
            
            edgevla::v1::RobotObservation obs;
            obs.mutable_header()->set_message_id(++msg_id);
            obs.mutable_header()->set_protocol_version(1);
            obs.mutable_header()->set_timestamp_ns(std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count());
            
            obs.set_robot_type("panda");
            obs.set_task_instruction("test");

            // 填充 8 维假状态，防止 Python 端报错
            for(int j=0; j<8; ++j) {
                obs.add_robot_state(0.0f); 
            }
            // 2. 序列化并发送
            std::string payload;
            obs.SerializeToString(&payload);
            zmq::message_t req(payload.size());
            memcpy(req.data(), payload.data(), payload.size());
            socket.send(req, zmq::send_flags::none);

            // 接收 ActionChunk
            std::vector<zmq::message_t> recv_msgs;
            zmq::recv_result_t res = zmq::recv_multipart(socket, std::back_inserter(recv_msgs));
           
            if (res) { // 收到了数据
                std::string reply_str(static_cast<char*>(recv_msgs.back().data()), recv_msgs.back().size());
                panda_utils::PolicyActionChunk c;
                
                if (panda_mock::DeserializeActionChunk(reply_str, c)) { // 解析成功
                    if (!queue_.push(std::move(c))) {
                        RCLCPP_INFO(get_logger(), "queue closed, net_loop exit");
                        return;
                    }
                } else { // 解析失败
                    RCLCPP_ERROR(get_logger(), "Failed to parse ActionChunk from network!");
                }
            } else { // 接收超时
                RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000, "Network timeout, waiting for Spark...");
            }

            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    }

    void TrajBridge:: drain_and_forward(){
        // 每 tick 最多检查 8 个，避免生产者持续入队时循环无界。
        constexpr size_t max_drain = 8;

        for (size_t i = 0; i < max_drain; ++i) {
            auto c = queue_.try_pop();
            if (!c) {
                break;
            }

            if (c->chunk_id <= last_validated_seq_) {
                continue;
            }

            if (!validate(*c)) {
                continue;
            }

            pending_chunk_ = std::move(*c);
            last_validated_seq_ = pending_chunk_->chunk_id; //最新覆盖旧 pending
        }

        try_send_pending();
    }

    bool TrajBridge:: validate(const panda_utils::PolicyActionChunk& c){ //常引用
        // 旧 chunk：seq 必须大于已处理的最大 seq
        if (c.chunk_id <= last_validated_seq_){
            RCLCPP_WARN(get_logger(),"reject: stale chunk seq=%lu(last=%lu)",
            (unsigned long)c.chunk_id,(unsigned long)last_validated_seq_);
            return false;
        }
        
        if(c.horizon == 0 || c.action_dim != 7){
            RCLCPP_WARN(get_logger(), "reject: invalid dims (horizon=%u, action_dim=%u)", c.horizon, c.action_dim);
            return false;
        }
        if(c.actions.size() != c.horizon * c.action_dim){
            RCLCPP_WARN(get_logger(), "reject: action array size mismatch! Got %zu, expected %u",
            c.actions.size(), c.horizon * c.action_dim);
            return false;
        }
        constexpr size_t MAX_HORIZON = 200;

        if(c.horizon > MAX_HORIZON){
            RCLCPP_WARN(get_logger(), "reject: MAX_HORIZON chunk_id=%lu", (unsigned long)c.chunk_id);
            return false;
        }
            
        // NaN / 越界
        JointLimits lim;
        for (size_t i =0; i < c.horizon;++i){
            for (uint32_t j = 0; j < c.action_dim; ++j) {
                double q = c.actions[i * c.action_dim + j]; // 一维展开读取
                if (!std::isfinite(q)) {
                    RCLCPP_WARN(get_logger(), "reject: NaN/inf at pt %lu j%u", i, j);
                    return false;
                }

                if (q < lim.min[j] - 1e-6 || q > lim.max[j] + 1e-6) {
                    RCLCPP_WARN(get_logger(), "reject: OOB q[%u]=%.3f (lim [%.3f, %.3f])",
                        j, q, lim.min[j], lim.max[j]);
                    return false;
                }
            }
        }
           
        return true;
    }

    // 发送器：状态机 + 扁平数组转 ROS 轨迹
    void TrajBridge::forward_to_controller(const panda_utils::PolicyActionChunk& c){
        //设置回调并进入 Sending
        //Server 未就绪：保留 pending。
        //明确拒绝 Goal：丢弃该 Goal，允许下一条；不自动重试同 seq。
        //收到 Result：释放当前 Goal，下个 tick 再发送 pending。
        //发送抛异常：进入 Fault，后续恢复机制单独设计，避免状态不明时继续发送
        Follow::Goal goal;
        goal.trajectory.joint_names ={
        "panda_joint1","panda_joint2","panda_joint3","panda_joint4",
        "panda_joint5","panda_joint6","panda_joint7"};
        goal.trajectory.header.stamp =now();
        for (size_t i =0; i < c.horizon;++i){
            trajectory_msgs::msg::JointTrajectoryPoint p;
            for (uint32_t j = 0; j < c.action_dim; ++j) {
                p.positions.push_back(c.actions[i * c.action_dim + j]);
            }
            // 根据 action_step_ns 计算时间戳
            double t_sec = (i * c.action_step_ns) / 1e9;
            p.time_from_start = rclcpp::Duration::from_seconds(t_sec);
            goal.trajectory.points.push_back(std::move(p));
        }
        
        // 异步发，不阻塞 100 Hz 定时器
        rclcpp_action::Client<Follow>::SendGoalOptions options;
        const uint64_t seq = c.chunk_id;

        options.goal_response_callback = [this,seq](GoalHandle::SharedPtr handle){
            if (goal_state_ != GoalState::Sending ||
                current_goal_seq_ != seq) {
                return;
            }
            if (!handle) {
                RCLCPP_WARN(
                    get_logger(), "goal rejected seq=%lu",
                    static_cast<unsigned long>(seq));

                current_goal_seq_ = 0;
                goal_state_ = GoalState::Idle;
                return;
            }
            active_goal_ = handle;
            last_accepted_seq_ = seq;
            goal_state_ = GoalState::Active;

            RCLCPP_INFO(
            get_logger(), "goal accepted seq=%lu",
            static_cast<unsigned long>(seq));
        };

        options.result_callback = [this,seq](const GoalHandle::WrappedResult & result){
            if(current_goal_seq_ != seq || !active_goal_ ||
            result.goal_id != active_goal_->get_goal_id()){
                return;
            }
            const bool succeeded =
            result.code == rclcpp_action::ResultCode::SUCCEEDED &&
            result.result &&
            result.result->error_code == Follow::Result::SUCCESSFUL;
            if (succeeded) {
            RCLCPP_INFO(
                get_logger(), "goal succeeded seq=%lu",
                static_cast<unsigned long>(seq));
            }else{
                RCLCPP_WARN(
                get_logger(),
                "goal ended seq=%lu action_code=%d",
                static_cast<unsigned long>(seq),
                static_cast<int>(result.code));

                if (result.result) {
                RCLCPP_WARN(
                    get_logger(), "controller error=%d: %s",
                    result.result->error_code,
                    result.result->error_string.c_str());
                }
            }
            //完成回调，重置状态
            active_goal_.reset();
            current_goal_seq_ = 0;
            goal_state_ = GoalState::Idle;
        };
        // 必须在调用 async_send_goal 前设置。
        current_goal_seq_ = seq;
        goal_state_ = GoalState::Sending;

        try {
            action_client_->async_send_goal(goal, options);
        }catch(const std::exception & e){
            // 保守处理：发送异常后不自动放行下一条 Goal。
            goal_state_ = GoalState::Fault;
            //后续还有处理函数没写，防止死锁！！！
            RCLCPP_ERROR(
                get_logger(), "send failed seq=%lu: %s",
                static_cast<unsigned long>(seq), e.what());
        }
    }

    void panda_mock::TrajBridge::try_send_pending(){
        if (goal_state_ != GoalState::Idle || !pending_chunk_) {
            return;
        }

        if (!action_client_->action_server_is_ready()) {
            return; // pending 保留，下个 tick 再检查
        }

        auto chunk = std::move(*pending_chunk_);
        pending_chunk_.reset();

        forward_to_controller(chunk);

    }


}
