#pragma once
#include <array>

namespace panda_mock{
    
struct JointLimits {
    std::array<double,7> min{-3.14, -3.14, -3.14, -3.14, -3.14, -3.14, -3.14};
    std::array<double,7> max{ 3.14,  3.14,  3.14,  3.14,  3.14,  3.14,  3.14};
};

}