#pragma once

#include <atomic>
#include <chrono>
#include <string>
#include <iostream>

namespace panda_utils {

class Watchdog {
public:
    // 构造函数：传入超时阈值（毫秒）和看门狗的名字（用于打印日志）
    explicit Watchdog(int64_t timeout_ms, std::string name = "Watchdog")
        : timeout_ms_(timeout_ms), name_(std::move(name)) {
        // 初始化时，将最后活跃时间设为当前时间（给一次启动宽限期）
        last_kick_time_ms_.store(now_ms());
    }

    //动态设置超时时间
    void set_timeout(int64_t new_timeout_ms) {
        timeout_ms_.store(new_timeout_ms);
        kick(); // 更新阈值的瞬间，顺便重置一下计时，防止刚改完就立刻超时
    }
    // 喂狗：每当收到有效数据时调用，重置计时器
    void kick() {
        last_kick_time_ms_.store(now_ms());
    }

    // 查岗：检查是否超时
    bool is_timeout() const {
        return (now_ms() - last_kick_time_ms_.load()) > timeout_ms_;
    }

    // 重置：用于故障恢复后，重新激活看门狗
    void reset() {
        last_kick_time_ms_.store(now_ms());
    }

    // 获取距离上次喂狗过去的时间（用于 Metrics 统计）
    int64_t get_elapsed_ms() const {
        return now_ms() - last_kick_time_ms_.load();
    }

private:
    std::atomic<int64_t> timeout_ms_;
    std::string name_;
    std::atomic<int64_t> last_kick_time_ms_;

    // 获取当前单调时钟（毫秒级）
    int64_t now_ms() const {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }
};

} // namespace panda_utils