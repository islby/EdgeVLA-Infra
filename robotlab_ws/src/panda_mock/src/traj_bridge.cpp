#include "panda_mock/ros2/traj_bridge.hpp"
using namespace std::chrono_literals;
namespace panda_mock{

    TrajBridge::TrajBridge():Node("traj_bridge"),queue_(8){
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
        uint64_t seq =0;
        while(!st.stop_requested()){
            // 模拟网络/推理阻塞 500 m
            std::this_thread::sleep_for(500ms);

            panda_mock::TrajChunk c;
            c.seq = ++seq;

            //auto t0 = std::chrono::steady_clock::now();
            for(int i=0;i<20;i++){
                double t =0.05* i;
                std::array<double,7> q{};
                for (size_t j =0; j <7;++j)
                    q[j]=0.3/(j +1)* std::sin(2.0* M_PI *0.5* t);
                c.points.push_back(q);
                c.times.push_back(t);
            }
            if(!queue_.push(std::move(c))){
                RCLCPP_INFO(get_logger(),"queue closed, net_loop exit");
                return;
            }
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

            if (c->seq <= last_validated_seq_) {
                continue;
            }

            if (!validate(*c)) {
                continue;
            }

            pending_chunk_ = std::move(*c);
            last_validated_seq_ = pending_chunk_->seq; //最新覆盖旧 pending
        }

        try_send_pending();
    }

    bool TrajBridge:: validate(const TrajChunk& c){ //常引用
        // 旧 chunk：seq 必须大于已处理的最大 seq
        if (c.seq <= last_validated_seq_){
            RCLCPP_WARN(get_logger(),"reject: stale chunk seq=%lu(last=%lu)",
            (unsigned long)c.seq,(unsigned long)last_validated_seq_);
            return false;
        }
        
        if(c.points.empty()){
            RCLCPP_WARN(get_logger(),"reject: c.points.empty seq=%lu",
            (unsigned long)c.seq);
            return false;
        }
         if(c.points.size() != c.times.size())
            return false;

        constexpr size_t MAX_HORIZON = 100;

        if(c.points.size() > MAX_HORIZON){
            RCLCPP_WARN(get_logger(),"reject: MAX_HORIZON seq=%lu",
                        (unsigned long)c.seq);
            return false;
        }
            
        // NaN / 越界
        JointLimits lim;
        for (size_t i =0; i < c.points.size();++i){
            const double t = c.times[i];
            if (!std::isfinite(t) || t < 0.0) {
                RCLCPP_WARN(get_logger(),"reject: t inf or t<0 seq=%lu",
                        (unsigned long)c.seq);
                return false;
            }

            if (i > 0 && t <= c.times[i - 1]) {
                RCLCPP_WARN(get_logger(),"reject: t unorder seq=%lu",
                        (unsigned long)c.seq);
                return false;
            }
            for(size_t j=0 ;j<7 ;j++){
                double q = c.points[i][j];
                if (!std::isfinite(q)){
                    RCLCPP_WARN(get_logger(),"reject: NaN/inf at pt %zuj%zu", i, j);
                    return false;
                }
                if (q < lim.min[j]-1e-6|| q > lim.max[j]+1e-6){
                    RCLCPP_WARN(get_logger(),
                    "reject: OOB q[%zu]=%.3f (lim [%.3f, %.3f])",
                    j, q, lim.min[j], lim.max[j]);
                    return false;
                }
            }
        }
        
        return true;
    }
    void TrajBridge::forward_to_controller(const TrajChunk& c){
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
        for (size_t i =0; i < c.points.size();++i){
            trajectory_msgs::msg::JointTrajectoryPoint p;
            p.positions.assign(c.points[i].begin(),c.points[i].end());
            p.time_from_start = rclcpp::Duration::from_seconds(c.times[i]);
            goal.trajectory.points.push_back(std::move(p));
        }


        // 异步发，不阻塞 100 Hz 定时器
        rclcpp_action::Client<Follow>::SendGoalOptions options;
        const uint64_t seq = c.seq;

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
