#include "panda_mock/traj_bridge.hpp"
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
        // 本 tick 最多消费 1 个 chunk，避免阻塞型转发拖垮 100 Hz
        while(auto c_opt = queue_.try_pop()){ //std::optional 对象，可能存在也可能不存在
            if(!validate(*c_opt)) continue;//拿出里面的东西：用 * 解引用
            forward_to_controller(*c_opt);
            break;
        }
    }
    bool TrajBridge:: validate(const TrajChunk& c){ //常引用
        // 旧 chunk：seq 必须大于已处理的最大 seq
        if (c.seq <= last_seq_){
            RCLCPP_WARN(get_logger(),"reject: stale chunk seq=%lu(last=%lu)",
            (unsigned long)c.seq,(unsigned long)last_seq_);
            return false;
        }
        // 重复 chunk：same seq 已记录
        if(!seen_seqs_.insert(c.seq).second){ //插入成功返回true，说明还没存在过
            RCLCPP_WARN(get_logger(),"reject: duplicate seq=%lu",
            (unsigned long)c.seq);
            return false;
        }
        // NaN / 越界
        JointLimits lim;
        for (size_t i =0; i < c.points.size();++i){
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
        last_seq_ = c.seq;
        return true;
    }
    void TrajBridge::forward_to_controller(const TrajChunk& c){
        if (!action_client_->action_server_is_ready())return;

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
        action_client_->async_send_goal(goal);
        RCLCPP_INFO(get_logger(),"forwarded seq=%lu (%zu pts)",
        (unsigned long)c.seq, c.points.size());
    }



}
