#include "panda_mock/transport/zmq_client.hpp"
#include <iostream>
#include <array>
#include "control.pb.h"

namespace panda_mock{
    ZMQClient::ZMQClient(const std::string& spark_ip, const std::string& ready_addr):
    context_(1),
      spark_dealer_(context_, zmq::socket_type::dealer),
      ready_req_(context_, zmq::socket_type::req),
      libero_pub_(context_, zmq::socket_type::pub),
      libero_sub_(context_, zmq::socket_type::sub) {
    
    // Do not block shutdown waiting for queued messages after the worker stops.
    spark_dealer_.set(zmq::sockopt::linger, 0);
    libero_pub_.set(zmq::sockopt::linger, 0);
    libero_sub_.set(zmq::sockopt::linger, 0);
    // 初始化 Spark 连接
   
    spark_dealer_.set(zmq::sockopt::immediate, 1);
    spark_dealer_.connect(spark_ip);
    ready_req_.set(zmq::sockopt::linger, 0);
    ready_req_.set(zmq::sockopt::immediate, 1);
    ready_req_.set(zmq::sockopt::req_relaxed, 1);
    ready_req_.set(zmq::sockopt::req_correlate, 1);
    ready_req_.connect(ready_addr);
    spark_dealer_.set(zmq::sockopt::rcvtimeo, 1000); // 1秒超时
    }

    ZMQClient::~ZMQClient(){
        close();
    }

    void ZMQClient::probe_ready() {
        edgevla::v1::Hello hello;
        hello.set_client_name("traj_bridge");
        hello.set_protocol_version(1);
        const auto request = hello.SerializeAsString();
        (void)ready_req_.send(zmq::buffer(request), zmq::send_flags::dontwait);
    }

    bool ZMQClient::receive_ready(std::string& reply) {
        // A REQ socket cannot recv before a successful send, or after its reply.
        if (!(ready_req_.get(zmq::sockopt::events) & ZMQ_POLLIN)) return false;
        zmq::message_t msg;
        if (!ready_req_.recv(msg, zmq::recv_flags::dontwait)) return false;
        reply = msg.to_string();
        return true;
    }

    bool ZMQClient::send_to_spark(const std::string& session, const std::string& payload) {
         // 1. 保护 socket 线程安全
        std::lock_guard<std::mutex> lock(send_mtx_);
        
        try {
            // 2. 使用 zmq::buffer 避免手动 memcpy（提升性能）
            // dontwait: 如果缓冲区满了，立刻返回失败，绝对不卡住网络线程
            std::array<zmq::const_buffer, 2> frames{zmq::buffer(session), zmq::buffer(payload)};
            auto res = zmq::send_multipart(spark_dealer_, frames, zmq::send_flags::dontwait);
            // 3. 检查是否发送成功
            if (!res.has_value()) {
                // 没发出去（缓冲区满），返回 false 让上层处理
                return false;
            }
            return true;
            
        } catch (const zmq::error_t& e) {
            // 4. 捕获底层的 ZMQ 异常（比如 ETERM，上下文关闭）
            std::cerr << "[ZMQClient] Send failed: " << e.what() << std::endl;
            return false;
        }
    }

    bool ZMQClient::recv_chunk_from_spark(std::string& session, std::string& reply_payload, int timeout_ms) {
        spark_dealer_.set(zmq::sockopt::rcvtimeo, timeout_ms);
        std::vector<zmq::message_t> recv_msgs;
        zmq::recv_result_t res = zmq::recv_multipart(spark_dealer_, std::back_inserter(recv_msgs));
        
        if (res && recv_msgs.size() == 2) {
            session = recv_msgs.front().to_string();
            reply_payload = std::string(static_cast<char*>(recv_msgs.back().data()), recv_msgs.back().size());
            return true;
        }
        return false;
    }
    void ZMQClient::bind_libero_ports(const std::string& pub_addr, const std::string& sub_addr) {
        // C++ 向 LIBERO 发 Action，用 bind (这样 LIBERO 端用 connect)
        libero_pub_.bind(pub_addr);
        
        // C++ 从 LIBERO 收 Obs，用 bind
        libero_sub_.bind(sub_addr);
        libero_sub_.set(zmq::sockopt::subscribe, ""); // 订阅所有消息
        libero_sub_.set(zmq::sockopt::rcvtimeo, 100); // 非阻塞接收
    }

    bool ZMQClient::send_action_to_libero(const std::string& payload) {
        std::lock_guard<std::mutex> lock(send_mtx_);
        zmq::message_t msg(payload.size());
        memcpy(msg.data(), payload.data(), payload.size());
        auto res = libero_pub_.send(msg, zmq::send_flags::none);
        return res.has_value();

        
    }

    bool ZMQClient::recv_obs_from_libero(std::string& obs_payload) {
        zmq::message_t msg;
        // 用 NOBLOCK 尝试接收
        zmq::recv_result_t res = libero_sub_.recv(msg, zmq::recv_flags::dontwait);
        if (res.has_value()) {
            obs_payload = std::string(static_cast<char*>(msg.data()), msg.size());
            return true;
        }
        return false;
    }

    void ZMQClient::close() {
        ready_req_.close();
        spark_dealer_.close();
        libero_pub_.close();
        libero_sub_.close();
        context_.close();
    }
    void* ZMQClient::libero_sub_handle(){
        return static_cast<void*>(libero_sub_);
    }
    void* ZMQClient::spark_dealer_handle(){
        return static_cast<void*>(spark_dealer_);
    }
}
