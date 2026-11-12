#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace panda_utils {

enum class ActionSpace : uint32_t {

    UNKNOWN = 0,

    LIBERO_EEF_DELTA_GRIPPER = 1,

    PANDA_JOINT_POSITION = 2

};

struct PolicyActionChunk {

    uint64_t chunk_id;
    uint64_t observation_id;

    std::string policy_name;

    std::string model_version;

    ActionSpace action_space;

    uint32_t horizon;

    uint32_t action_dim;

    uint64_t action_step_ns;

    uint64_t inference_duration_ns;

    std::vector<float> actions;
    
    bool is_valid;
};

}