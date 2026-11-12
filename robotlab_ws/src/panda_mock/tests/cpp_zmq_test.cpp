// #include <zmq.hpp>
// #include <iostream>
// #include <chrono>
// #include <thread>
// #include <vector>
// #include "common.pb.h"
// #include "observation.pb.h"
// #include "action_chunk.pb.h"
// #include <zmq_addon.hpp>

// int main() {
//     zmq::context_t context(1);
//     zmq::socket_t socket(context, zmq::socket_type::dealer);
    
//     // ⚠️ 这里填 DGX Spark 的 IP！
//     std::string server_ip = "tcp://192.168.5.36:5555"; 
//     socket.connect(server_ip);
//     std::cout << "🔌 已连接至 " << server_ip << std::endl;

//     // 构造 Observation
//     edgevla::v1::RobotObservation obs;
//     obs.mutable_header()->set_message_id(1);
//     obs.mutable_header()->set_protocol_version(1);
//     obs.mutable_header()->set_timestamp_ns(std::chrono::duration_cast<std::chrono::nanoseconds>(
//         std::chrono::steady_clock::now().time_since_epoch()).count());
    
//     obs.set_robot_type("franka_panda");
//     obs.set_state_schema("panda_8d");
//     obs.set_task_instruction("pick up cube");
//     obs.add_robot_state(0.1);
//     obs.add_robot_state(0.2);

//     // 序列化并发送
//     std::string serialized_obs;
//     obs.SerializeToString(&serialized_obs);
    
//     // DEALER 发送：自动加空帧，直接发 payload 即可
//     zmq::message_t req(serialized_obs.size());
//     memcpy(req.data(), serialized_obs.data(), serialized_obs.size());
    
//     std::cout << "📤 发送 Observation..." << std::endl;
//     socket.send(req, zmq::send_flags::none);

//     // 接收 ActionChunk
//     std::vector<zmq::message_t> recv_msgs;
//     zmq::recv_result_t result = zmq::recv_multipart(socket, std::back_inserter(recv_msgs));
    
//     if (result) {
//         // DEALER 收到的是单帧，但为了安全，我们取最后一帧
//         std::string reply_str(static_cast<char*>(recv_msgs.back().data()), recv_msgs.back().size());
        
//         edgevla::v1::ActionChunk chunk;
//         if (chunk.ParseFromString(reply_str)) {
//             std::cout << "📥 收到 ActionChunk!" << std::endl;
//             std::cout << "   Obs ID: " << chunk.observation_id() << std::endl;
//             std::cout << "   Horizon: " << chunk.horizon() << std::endl;
//             std::cout << "   Action size: " << chunk.actions_size() << std::endl;
            
//             // 打印前几个动作
//             for (int i=0; i<7; ++i) {
//                 std::cout << "   Action[" << i << "]: " << chunk.actions(i) << std::endl;
//             }
//         } else {
//             std::cerr << "❌ 解析 ActionChunk 失败!" << std::endl;
//         }
//     }

//     return 0;
// }

#include <fstream>
#include <iostream>
#include <iterator>
#include "action_chunk.pb.h"
#include "panda_mock/transport/protocol_codec.hpp" // 之前写好的
int main() {
    // 1. 读取二进制文件
    std::ifstream input("/home/robot/Desktop/USERS/lby/cpp/Embodied-AI-Infra-Journey/robotlab_ws/src/panda_mock/tests/golden_action_payload.bin", std::ios::binary);
    std::vector<char> buffer((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());

    // 2. Protobuf 解析
    edgevla::v1::ActionChunk proto_chunk;
    if (!proto_chunk.ParseFromArray(buffer.data(), buffer.size())) {
        std::cerr << "Parse failed!" << std::endl;
        return -1;
    }

    // 3. 转换为你手写的结构体
    auto cpp_chunk = panda_mock::FromProtoActionChunk(proto_chunk);

    // 4. 存盘对比
    std::ofstream out("cpp_received_action.txt");
    for (float val : cpp_chunk.actions) {
        out << val << "\n";
    }
    out.close();
    std::cout << "Received " << cpp_chunk.actions.size() << " actions, saved to cpp_received_action.txt" << std::endl;
    return 0;
}