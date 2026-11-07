#pragma once
#include <mutex>
#include <condition_variable>
#include <optional>
#include <deque>

//------- 第 1 周的 BoundedQueue（稍作简化，能返回可关闭状态）-------
namespace panda_utils{
    
template <typename T>
class BoundedQueue{
private:
    std::mutex mtx_;
    std::condition_variable nf_,ne_;
    std::deque<T> q_;
    size_t cap_;
    bool closed_ = false;
public:
    explicit BoundedQueue(size_t cap) : cap_(cap){}
    bool push(T v){
        std::unique_lock lk(mtx_);
        nf_.wait(lk,[&]{return q_.size()<cap_ || closed_ ;});
        if(closed_) return false;
        q_.push_back(std::move(v));
        ne_.notify_one();
        return true;
    }
    // 非阻塞 try_pop：ROS 100 Hz 定时器里用它，绝不挂住 executor
    std::optional<T> try_pop(){
        std::lock_guard lk(mtx_);
        if(q_.empty()) return std::nullopt;
        T v = std::move(q_.front());
        q_.pop_front();
        nf_.notify_one();
        return v;
    }
    void close(){
        std::lock_guard lk(mtx_);
        closed_ = true;
        nf_.notify_all();
        nf_.notify_all();

    }

    size_t size(){
        std::lock_guard lk(mtx_);
        return q_.size();
    }
};

}