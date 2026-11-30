#include <zmq_addon.hpp>
#include <zmq.h>
#include <string>
#include <vector>
#include <mutex>
#include <rclcpp/rclcpp.hpp>

namespace panda_mock{
    class ZMQClient
    {
    private:
        
        zmq::context_t context_;

        zmq::socket_t spark_dealer_;
        zmq::socket_t ready_req_;

        zmq::socket_t libero_pub_; // 向 LIBERO 发送 ActionChunk
        zmq::socket_t libero_sub_; // 从 LIBERO 接收 Observation

        std::mutex send_mtx_;
    public:
        ZMQClient(const std::string& spark_ip, const std::string& ready_addr);
        ~ZMQClient();

        void probe_ready();
        bool receive_ready(std::string& reply);
        bool send_to_spark(const std::string& session, const std::string& payload);
        bool recv_chunk_from_spark(std::string& session, std::string& reply_payload, int timeout_ms = 1000);

        void bind_libero_ports(const std::string& pub_addr,
                           const std::string& sub_addr);
        bool send_action_to_libero(const std::string& payload);
        bool recv_obs_from_libero(std::string& obs_payload);

        void close();
        void* libero_sub_handle();
        void* spark_dealer_handle();
    };
    
    
}