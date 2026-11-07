#pragma once
#include <cstdint>
#include <vector>
#include <array>

// ------- 第 1 周的 chunk 结构 + 边界检查 -------
namespace panda_mock{

struct TrajChunk
{
    uint64_t seq;
    std::vector<std::array<double,7>> points;
    std::vector<double> times; //time_from_satrt
};

}