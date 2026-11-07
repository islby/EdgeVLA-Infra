#include <thread>
#include <mutex>
#include <condition_variable>
#include <deque>
#include <optional>
#include <atomic>
#include <chrono>
#include <cstdio>

template <typename T>
class BoundedQueue
{
    std::mutex mtx_;
    std::condition_variable nf_, ne_;
    std::deque<T> q_;
    size_t cap_;
    bool closed_ =false;
public:
    explicit BoundedQueue(size_t cap):cap_(cap){}
    bool push(T item){
        std::unique_lock lk(mtx_);
        nf_.wait(lk,[&]{return q_.size()< cap_ || closed_;});
        if (closed_)return false;
            q_.push_back(std::move(item));
            ne_.notify_one();
            return true;
    }
    std::optional<T>pop(){
        std::unique_lock lk(mtx_);
        ne_.wait(lk,[&]{return !q_.empty()|| closed_;});
        if (q_.empty())return std::nullopt;// closed 且空
        T item = std::move(q_.front());
        q_.pop_front();
        nf_.notify_one();
        return item;
    }
    void close(){
        std::lock_guard lk(mtx_);
        closed_ =true;
        nf_.notify_all();
        ne_.notify_all();
    }
    size_t size(){
        std::lock_guard lk(mtx_);
        return q_.size();
    }
};

int main(){
    BoundedQueue<int> q(1);
    std::atomic<int> produced{0},consumed{0};
    {
    std::jthread producer([&](std::stop_token st){
        for (int i=0; i<20 && !st.stop_requested();++i){
            q.push(i);
            ++produced;
            std::printf("[P] push %2d  (size=%zu)\n", i, q.size());
            std::this_thread::sleep_for(std::chrono::milliseconds(50)); 
        }
        q.close();
        std::printf("[P] done\n");
    });

    std::jthread consumer([&](std::stop_token){
        while(auto v = q.pop()){
            ++consumed;
            std::printf(" [C] pop %2d\n",*v);
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
        }
        std::printf("[C] done, consumed=%d\n", consumed.load());
    });
    }
    std::printf("produced=%d, consumed=%d\n", produced.load(),consumed.load());
}