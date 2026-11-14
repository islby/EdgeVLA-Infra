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

        zmq::socket_t libero_pub_; // 向 LIBERO 发送 ActionChunk
        zmq::socket_t libero_sub_; // 从 LIBERO 接收 Observation

        std::mutex send_mtx_;
    public:
        ZMQClient(const std::string& spark_ip = "tcp://192.168.5.36:5555");
        ~ZMQClient();

        bool connect_spark();
        bool send_to_spark(const std::string& payload);
        bool recv_chunk_from_spark(std::string& reply_payload, int timeout_ms = 1000);

        void bind_libero_ports(const std::string& pub_addr = "ipc:///tmp/cpp_to_libero.ipc",
                           const std::string& sub_addr = "ipc:///tmp/libero_to_cpp.ipc");
        bool send_action_to_libero(const std::string& payload);
        bool recv_obs_from_libero(std::string& obs_payload);

        void close();
        void* libero_sub_handle();
        void* spark_dealer_handle();
    };
    
    
}