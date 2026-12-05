#include "panda_mock/ros2/traj_bridge.hpp"
#include <filesystem>
#include <stdexcept>
using namespace std::chrono_literals;

namespace panda_mock {

    TrajBridge::TrajBridge() : Node("traj_bridge") 
    {
        // No duplicated runtime defaults: launch supplies every required parameter.
        rcl_interfaces::msg::ParameterDescriptor descriptor;
        descriptor.read_only = true;
        auto text_parameter = [this, &descriptor](const std::string& name) {
            declare_parameter(name, rclcpp::ParameterType::PARAMETER_STRING, descriptor);
            auto value = get_parameter(name).as_string();
            if (value.empty()) throw std::invalid_argument(name + " must not be empty");
            return value;
        };
        auto positive_parameter = [this, &descriptor](const std::string& name) {
            declare_parameter(name, rclcpp::ParameterType::PARAMETER_INTEGER, descriptor);
            auto value = get_parameter(name).as_int();
            if (value <= 0) throw std::invalid_argument(name + " must be positive");
            return value;
        };
        server_ip = text_parameter("server_ip");
        ready_endpoint_ = text_parameter("ready_endpoint");
        policy_name_ = text_parameter("policy_name");
        backend_name_ = text_parameter("backend_name");
        action_endpoint_ = text_parameter("libero_action_endpoint");
        observation_endpoint_ = text_parameter("libero_observation_endpoint");
        if (action_endpoint_ == observation_endpoint_)
            throw std::invalid_argument("IPC endpoints must be distinct");
        metrics_path_ = text_parameter("metrics_path");
        action_step_ns_ = positive_parameter("action_step_ns");
        max_chunk_horizon_ = positive_parameter("max_chunk_horizon");
        network_poll_ms_ = positive_parameter("network_poll_ms");
        const auto safety_period = positive_parameter("safety_check_period_ns");
        spark_watchdog_.set_timeout(positive_parameter("spark_timeout_ms"));
        libero_watchdog_.set_timeout(positive_parameter("libero_timeout_ms"));

        // The timer requests a safe action; only the network thread uses ZMQ sockets.
        safety_timer_ = create_wall_timer(std::chrono::nanoseconds(safety_period), [this](){
            check_watchdogs();
        });

        // (可选) 如果代码里还有需要给真实机械臂发 ROS Action 的需求，这行保留
        action_client_ = rclcpp_action::create_client<Follow>(
            this, "/joint_trajectory_controller/follow_joint_trajectory");
        
        net_thread_ = std::jthread([this](std::stop_token st){
            try {
                net_loop(st);
            } catch (const std::exception& error) {
                RCLCPP_FATAL(get_logger(), "Network thread failed: %s", error.what());
                rclcpp::shutdown();
            }
        });
        RCLCPP_INFO(get_logger(), "traj_bridge configured; action period=%ld ns", action_step_ns_);
    }

    TrajBridge::~TrajBridge() {
        if (safety_timer_) safety_timer_->cancel();
        net_thread_.request_stop();
        if (net_thread_.joinable()) net_thread_.join();
    }

    void TrajBridge::net_loop(std::stop_token st)
    {
        zmq_client_ = std::make_unique<ZMQClient>(server_ip, ready_endpoint_);
        zmq_client_->bind_libero_ports(action_endpoint_, observation_endpoint_);
        RCLCPP_INFO(get_logger(), "Network thread connected to %s", server_ip.c_str());
        
        zmq::pollitem_t items[] = {
            { zmq_client_->libero_sub_handle(), 0, ZMQ_POLLIN, 0 }, // 监听 LIBERO
            { zmq_client_->spark_dealer_handle(), 0, ZMQ_POLLIN, 0 } // 监听 Spark
        };
        const auto parent = std::filesystem::path(metrics_path_).parent_path();
        if (!parent.empty()) std::filesystem::create_directories(parent);
        std::ofstream csv_file(metrics_path_, std::ios::app);
        if (!csv_file) throw std::runtime_error("Cannot open metrics file: " + metrics_path_);
                if (csv_file.tellp() == 0) {
                    csv_file << "obs_id,rtt_ms\n"; // 表头
                }
        // 哈希表：用于记录每个 obs_id 发送出去的时间戳
        std::unordered_map<uint64_t, std::chrono::steady_clock::time_point> send_times_;
        using Clock = std::chrono::steady_clock;
        std::string session;
        auto next_probe = Clock::now();
        auto expires = next_probe;
        RCLCPP_INFO(get_logger(), "Waiting for READY on %s", ready_endpoint_.c_str());
        while(!st.stop_requested()) {
            const auto now = Clock::now();
            std::string reply;
            if (zmq_client_->receive_ready(reply)) {
                edgevla::v1::Ready ready;
                if (ready.ParseFromString(reply) && !ready.session_id().empty() &&
                    ready.action_step_ns() == static_cast<uint64_t>(action_step_ns_) &&
                    ready.policy_name() == policy_name_ && ready.backend_name() == backend_name_) {
                    if (session != ready.session_id()) {
                        session = ready.session_id();
                        send_times_.clear();
                        std::string discarded;
                        while (zmq_client_->recv_obs_from_libero(discarded)) libero_watchdog_.kick();
                        RCLCPP_INFO(get_logger(), "READY session=%s policy=%s backend=%s",
                                    session.c_str(), ready.policy_name().c_str(), ready.backend_name().c_str());
                    }
                    expires = now + 2s;
                } else {
                    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "Incompatible READY reply");
                    expires = now;
                }
            }
            if (!session.empty() && now >= expires) {
                session.clear();
                send_times_.clear();
                RCLCPP_WARN(get_logger(), "READY expired; waiting for Spark");
            }
            if (now >= next_probe) {
                zmq_client_->probe_ready();
                next_probe = now + 500ms;
            }
            if (safe_action_requested_.exchange(false)) send_safe_action_to_libero();
            zmq::poll(items, 2, std::chrono::milliseconds(network_poll_ms_));
            
            // =========================================================
            // 1. 收到 LIBERO 的观测 -> 更新心跳 -> 源头拦截 -> 发给 Spark
            // =========================================================
            if (items[0].revents & ZMQ_POLLIN) {
                std::string obs_payload;
                if (zmq_client_->recv_obs_from_libero(obs_payload)) {
                    libero_watchdog_.kick(); // 喂狗：LIBERO 还活着
                    edgevla::v1::RobotObservation obs;
                    if (!session.empty() && obs.ParseFromString(obs_payload) &&
                        zmq_client_->send_to_spark(session, obs_payload)) {
                        if (send_times_.size() >= 1000) send_times_.clear();
                        send_times_[obs.header().message_id()] = Clock::now();
                    }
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
                std::string reply_session;
                while (zmq_client_->recv_chunk_from_spark(reply_session, action_payload, 0)) {
                    if (session.empty() || reply_session != session) continue;
                    spark_watchdog_.kick(); // 喂狗：Spark 还活着
                    latest_payload = action_payload; 
                    has_new_data = true;
                }

                if (has_new_data) {
                    panda_utils::PolicyActionChunk c;
                    if (panda_mock::DeserializeActionChunk(latest_payload, c)) {
                       //计算 RTT 并写入 CSV
                        auto it = send_times_.find(c.observation_id);
                        if (it == send_times_.end()) continue;
                        {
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
                safe_action_requested_.store(true);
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
        if (c.horizon > static_cast<uint64_t>(max_chunk_horizon_)) return false;
        if (c.action_step_ns != static_cast<uint64_t>(action_step_ns_)) {
            RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 1000,
                "Action period differs from runtime.yaml; check Spark configuration");
            return false;
        }
            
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
        safe_chunk.set_action_step_ns(action_step_ns_);

        for (int i = 0; i < 7; ++i) safe_chunk.add_actions(0.0f);

        std::string payload;
        safe_chunk.SerializeToString(&payload);
        
        if (zmq_client_->send_action_to_libero(payload)) {
            RCLCPP_WARN(get_logger(), "🛡️ Safe Action (Hold Position) sent to LIBERO.");
        }
    }

} // namespace panda_mock