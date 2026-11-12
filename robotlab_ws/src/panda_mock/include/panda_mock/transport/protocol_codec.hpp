#pragma once

#include <string>
#include <vector>
#include <chrono>
#include <cstring>

#include <panda_mock/data/observation.hpp>
#include <panda_mock/data/action_chunk.hpp>

#include <action_chunk.pb.h>
#include <common.pb.h>
#include <control.pb.h>
#include <observation.pb.h>

namespace panda_mock{

// 1. C++ 结构体 -> Protobuf (发送端打包)
    inline edgevla::v1::RobotObservation ToProtoObservation(const panda_utils::RobotObservation& cpp_obs){
        edgevla::v1::RobotObservation proto_obs;
        // 1.填充Header
        auto* header = proto_obs.mutable_header();
        header->set_protocol_version(1);
        header->set_message_id(cpp_obs.observation_id);
        header->set_timestamp_ns(cpp_obs.timestamp_ns);

        //2.填充基础字段
        proto_obs.set_robot_type("franka_panda");
        proto_obs.set_state_schema("panda_8d");
        proto_obs.set_task_instruction(cpp_obs.task_instruction);
        //3.补充关节状态
        for(float state:cpp_obs.robot_state){
            proto_obs.robot_state(state);
        }
        //4.补充图像
        for (const auto& img:cpp_obs.images){
            auto* proto_img = proto_obs.add_images();
            proto_img->set_camera_name(img.camera_name);
            proto_img->set_width(img.width);
            proto_img->set_height(img.height);
            proto_img->set_encoding(img.encoding);
            // Protobuf 极速写入二进制数据的方式：直接传指针和长度
            if (!img.data.empty()) {
                proto_img->set_data(img.data.data(), img.data.size());
            }
        }
        return proto_obs;
    }

    inline std::string SerializeObservation(const panda_utils::RobotObservation& cpp_obs) {
        edgevla::v1::RobotObservation proto_obs = ToProtoObservation(cpp_obs);
        std::string binary_data;
        proto_obs.SerializeToString(&binary_data);
        return binary_data;
    }

    // 2. Protobuf -> C++ 结构体 (接收端拆包)
    inline panda_utils::PolicyActionChunk FromProtoActionChunk(const edgevla::v1::ActionChunk& proto_chunk) {
        panda_utils::PolicyActionChunk cpp_chunk;
        // 1. 提取基础字段
        cpp_chunk.chunk_id = proto_chunk.header().message_id();
        cpp_chunk.observation_id = proto_chunk.observation_id();
        cpp_chunk.policy_name = proto_chunk.policy_name();
        cpp_chunk.model_version = proto_chunk.model_version();
        cpp_chunk.horizon = proto_chunk.horizon();
        cpp_chunk.action_dim = proto_chunk.action_dim();
        cpp_chunk.action_step_ns = proto_chunk.action_step_ns();
        cpp_chunk.inference_duration_ns = proto_chunk.inference_duration_ns();
        
        // 枚举转换 (Proto enum -> C++ enum class)
        cpp_chunk.action_space = static_cast<panda_utils::ActionSpace>(proto_chunk.action_space());

        // 2. 极速还原一维动作数组 (使用 assign 代替 for 循环)
        // 直接把 proto 里的连续 float 数组内存拷过来
        const auto& proto_actions = proto_chunk.actions();
        cpp_chunk.actions.assign(proto_actions.begin(), proto_actions.end());

        return cpp_chunk;
    }

    inline bool DeserializeActionChunk(const std::string& binary_data, panda_utils::PolicyActionChunk& out_chunk) {
        edgevla::v1::ActionChunk proto_chunk;
        
        // 解析失败 (比如网络传了脏数据)
        if (!proto_chunk.ParseFromString(binary_data)) {
            return false;
        }
        
        out_chunk = FromProtoActionChunk(proto_chunk);
        return true;
    }
}