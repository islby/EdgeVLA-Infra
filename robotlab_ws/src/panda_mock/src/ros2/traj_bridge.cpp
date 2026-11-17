#include "panda_mock/ros2/traj_bridge.hpp"
using namespace std::chrono_literals;

namespace panda_mock {

    TrajBridge::TrajBridge() : Node("traj_bridge") 
    {
        server_ip = this->declare_parameter<std::string>("server_ip", "tcp://192.168.5.36:5555");

        // 1. 网络侧独立线程
        net_thread_ = std::jthread([this](std::stop_token st){
            net_loop(st);
        });
        
        // 2. 独立的安全监控定时器 (10Hz / 100ms)
        safety_timer_ = create_wall_timer(100ms, [this](){
            check_watchdogs();
        });
        
        // (可选) 如果代码里还有需要给真实机械臂发 ROS Action 的需求，这行保留
        action_client_ = rclcpp_action::create_client<Follow>(
            this, "/joint_trajectory_controller/follow_joint_trajectory");
        
        RCLCPP_INFO(get_logger(), "traj_bridge ready (Simple Pass-through Mode)");
    }

    TrajBridge::~TrajBridge() {}

    void TrajBridge::net_loop(std::stop_token st)
    {
        zmq_client_ = std::make_unique<ZMQClient>(server_ip);
        zmq_client_->bind_libero_ports();
        RCLCPP_INFO(get_logger(), "Network thread connected to %s", server_ip.c_str());
        
        zmq::pollitem_t items[] = {
            { zmq_client_->libero_sub_handle(), 0, ZMQ_POLLIN, 0 }, // 监听 LIBERO
            { zmq_client_->spark_dealer_handle(), 0, ZMQ_POLLIN, 0 } // 监听 Spark
        };
        std::ofstream csv_file("metrics_cpp.csv", std::ios::app);
                if (csv_file.tellp() == 0) {
                    csv_file << "obs_id,rtt_ms\n"; // 表头
                }
        // 哈希表：用于记录每个 obs_id 发送出去的时间戳
        std::unordered_map<uint64_t, std::chrono::steady_clock::time_point> send_times_;
        while(!st.stop_requested()) {
            zmq::poll(items, 2, std::chrono::milliseconds(10));
            
            // =========================================================
            // 1. 收到 LIBERO 的观测 -> 更新心跳 -> 源头拦截 -> 发给 Spark
            // =========================================================
            if (items[0].revents & ZMQ_POLLIN) {
                std::string obs_payload;
                if (zmq_client_->recv_obs_from_libero(obs_payload)) {
                    libero_watchdog_.kick(); // 喂狗：LIBERO 还活着
                    //RCLCPP_INFO(get_logger(), "收到 LIBERO 的图，大小: %zu，准备发给 Spark...", obs_payload.size());
                    //解析 obs_payload 拿到 obs_id，并记录发送时间
                    edgevla::v1::RobotObservation obs;
                    if(obs.ParseFromString(obs_payload)){
                        uint64_t id = obs.header().message_id();
                        send_times_[id] = std::chrono::steady_clock::now();
                        
                        // 防止极端情况下（如 Spark 丢包）哈希表无限膨胀
                        if (send_times_.size() > 1000) { 
                            send_times_.clear(); 
                        }
                    }
                    zmq_client_->send_to_spark(obs_payload);
                }else{
                    RCLCPP_WARN(get_logger(), "收到 LIBERO 信号，但解析失败或为空！");
                }
            }
            
            // =========================================================
            // 2. 收到 Spark 的动作 -> 抽干缓存取最新 -> 校验 -> 透传给 LIBERO
            // =========================================================
            if (items[1].revents & ZMQ_POLLIN) {
                std::string action_payload;
                std::string latest_payload;
                bool has_new_data = false;

                // 【核心防御】：一口气把 ZMQ 缓冲里的包全抽干，只保留最后一个最新的！
                while (zmq_client_->recv_chunk_from_spark(action_payload, 0)) {
                    spark_watchdog_.kick(); // 喂狗：Spark 还活着
                    latest_payload = action_payload; 
                    has_new_data = true;
                }

                if (has_new_data) {
                    panda_utils::PolicyActionChunk c;
                    if (panda_mock::DeserializeActionChunk(latest_payload, c)) {
                       //计算 RTT 并写入 CSV
                        auto it = send_times_.find(c.observation_id);
                        if (it != send_times_.end()) {
                            auto t_recv = std::chrono::steady_clock::now();
                            double rtt_ms = std::chrono::duration<double, std::milli>(t_recv - it->second).count();
                            
                            csv_file << c.observation_id << "," << rtt_ms << "\n";
                            csv_file.flush(); // 实测频率很低（10Hz），直接 flush 写入即可，不影响性能
                            send_times_.erase(it); // 从哈希表中删除，防止内存泄漏
                        }
                       //校验并转发
                        if (validate(c)) {
                            edgevla::v1::ActionChunk proto_chunk;
                            proto_chunk.mutable_header()->set_message_id(c.chunk_id);
                            proto_chunk.set_horizon(c.horizon);
                            proto_chunk.set_action_dim(c.action_dim);
                            proto_chunk.set_action_step_ns(c.action_step_ns);
                            
                            for(float a : c.actions) proto_chunk.add_actions(a);
                            
                            std::string out_payload;
                            proto_chunk.SerializeToString(&out_payload);
                            
                            zmq_client_->send_action_to_libero(out_payload);
                        }
                    }
                }
            }
        }
    }

    // =========================================================
    // 看门狗与安全兜底
    // =========================================================
    void TrajBridge::check_watchdogs()
    {
        // 1. 查 Spark 是不是挂了
        if (spark_watchdog_.is_timeout()) {
            // 【极致优化】：只在刚死掉的那一刻发一次安全动作，绝不刷屏！
            if (!has_sent_safe_action_) {
                RCLCPP_ERROR(get_logger(), "🚨 WATCHDOG: Spark timeout! Sending Safe Action.");
                send_safe_action_to_libero();
                has_sent_safe_action_ = true;
            }
        } else {
            // 如果 Spark 恢复了，重置标志位，允许下一轮重新兜底
            has_sent_safe_action_ = false; 
        }
        
        // 2. 查 LIBERO 是不是挂了
        if (libero_watchdog_.is_timeout()) {
            RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 1000, 
                "🚨 WATCHDOG: LIBERO timeout! Simulator might be dead.");
        }
    }

    bool TrajBridge::validate(const panda_utils::PolicyActionChunk& c)
    {
        if (c.horizon == 0 || c.action_dim != 7) return false;
        if (c.actions.size() != c.horizon * c.action_dim) return false;
        if (c.horizon > 200) return false;
            
        for (size_t i = 0; i < c.horizon; ++i) {
            for (uint32_t j = 0; j < c.action_dim; ++j) {
                if (!std::isfinite(c.actions[i * c.action_dim + j])) return false;
            }
        }
        return true;
    }

    void TrajBridge::send_safe_action_to_libero() 
    {
        edgevla::v1::ActionChunk safe_chunk;
        safe_chunk.mutable_header()->set_message_id(9999999);
        safe_chunk.mutable_header()->set_protocol_version(1);
        safe_chunk.mutable_header()->set_timestamp_ns(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count()
        );
        safe_chunk.set_horizon(1);
        safe_chunk.set_action_dim(7);
        safe_chunk.set_action_step_ns(100000000);

        for (int i = 0; i < 7; ++i) safe_chunk.add_actions(0.0f);

        std::string payload;
        safe_chunk.SerializeToString(&payload);
        
        if (zmq_client_->send_action_to_libero(payload)) {
            RCLCPP_WARN(get_logger(), "🛡️ Safe Action (Hold Position) sent to LIBERO.");
        }
    }

} // namespace panda_mock