#include <thread>
#include <mutex>
#include <memory>
#include <atomic>
#include <chrono>
#include <cstdio>

//需求：生产者高频写"当前状态"，消费者只读最新值，中间值可以丢弃
struct Status {
    long seq;
    double value;
};
class LockedSlot {
    mutable std::mutex m_;
    std::shared_ptr<const Status> cur_;
public:
    void publish(std::shared_ptr<const Status> s){
        std::lock_guard lk(m_);
        cur_ = std::move(s);
    }
    std::shared_ptr<const Status>load()const {
        std::lock_guard lk(m_);
        return cur_;
    }
};

int main(){
    LockedSlot slot;
    std::atomic<long> published{0},read{0};
    long last_seq = -1;
    std::jthread writer([&](std::stop_token st){
        long i =0;
        while(!st.stop_requested()){
            slot.publish(std::make_shared<const Status>(Status{i,i*0.5}));
            std::this_thread::sleep_for(std::chrono::microseconds(100));
            ++published;
            ++i;
        }
    });
    std::jthread reader([&](std::stop_token st){
        while(!st.stop_requested()){
            auto s = slot.load();
            if(s){
                if(s->seq <= last_seq){
                    std::printf("OUT OF ORDER: %ld after %ld\n", s->seq,last_seq);
                }
                last_seq = s->seq;
                ++read;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    });
    std::this_thread::sleep_for(std::chrono::seconds(2));
    std::printf("published=%ld read=%ld last_seq=%ld\n",published.load(), read.load(), last_seq);
}