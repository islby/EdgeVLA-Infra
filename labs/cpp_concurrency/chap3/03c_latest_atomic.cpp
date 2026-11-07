#include <thread>
#include <mutex>
#include <memory>
#include <atomic>
#include <chrono>
#include <cstdio>

// std::atomic<std::shared_ptr<T>>。
//内部实现通常是无锁的指针交换（或在小规模下退化为锁），但接口上不要求你拿锁
struct Status {
    long seq;
    double value;
};
class AtomicSlot {
   std::atomic<std::shared_ptr<const Status>> cur_{nullptr};
public:
    void publish(std::shared_ptr<const Status> s){
        cur_.store(std::move(s), std::memory_order_release);
    }
    std::shared_ptr<const Status>load()const {
        return cur_.load(std::memory_order_acquire);
    }
};

int main(){
    AtomicSlot slot;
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
/*
“发布不可变快照”简短总结：

核心思想：写者要更新数据时，绝不修改原有对象，而是新建一个 const 对象（快照），改好后通过原子指针直接替换旧指针。

代码三步曲：

写者：make_shared<const T>(...) 创造不可变数据。

写者：atomic.store(新指针, release) 发布。

读者：atomic.load(acquire) 获取，拿到的是绝对完整、只读的副本。

最大优点：读写完全无锁、互不阻塞。读者在慢慢处理数据时，写者可以疯狂换新，互不干扰，且读者永远不会读到“半新半旧”的脏数据。

唯一代价：写者每次都要在堆上分配新内存（make_shared），适合“读多写少、对实时性要求高”的场景（如高频传感器数据发布、配置热更新）。

*/
