#pragma once
#include <cstdint>

namespace edgevla {

enum class RuntimeState {
    DISCONNECTED,
    CONNECTING,
    READY,
    RUNNING,
    DEGRADED,
    FAULT
};

struct RuntimeStatus {
    RuntimeState state = RuntimeState::DISCONNECTED;

    uint64_t received_chunks = 0;
    uint64_t rejected_chunks = 0;
    uint64_t last_chunk_id = 0;
    uint64_t queue_size = 0;

    // -1.0 表示尚无测量结果；0.0 是合法测量值。
    double last_inference_ms = -1.0;
    double last_network_rtt_ms = -1.0;
};

}  