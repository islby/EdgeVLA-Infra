#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace panda_utils{

struct ImageFrame
{
    std::string camera_name;
    uint32_t width;
    uint32_t height;

    std::string encoding;
    std::vector<uint8_t> data;
};

struct RobotObservation
{
    uint64_t observation_id;

    uint64_t timestamp_ns; //steady_clock

    std::vector<ImageFrame> images;

    std::vector<float> robot_state;

    std::string task_instruction;
};



}
