#include <thread>
#include <atomic>
#include <memory>
#include <mutex>
#include <chrono>
#include <cstdio>
#include <vector>
#include <iostream>

struct Config
{
    int version;
    std::string name;
};

class Configstore {
    mutable std::mutex m_ ;
    std::shared_ptr<const Config> cur_;
public:
    //读写分离，以时间换空间
    void update(std::shared_ptr<const Config> c){
        std::lock_guard lk(m_);
        cur_ = std::move(c);
    }

    std::shared_ptr<const Config> get() const{ //这个函数是const的
        //mutable std::mutex m_ ;
        //强行打破 const 的限制
        std::lock_guard lk(m_);
        return cur_;
    }

};

int main(){
    Configstore store;
    store.update(std::make_shared<const Config>(Config{1,"v1"}));
    std::atomic<bool> run{true};
    // 多个读者：拿快照后各自使用，不互相阻塞
    std::vector<std::jthread> readers;
    for (int r =0; r <3;++r){
        readers.emplace_back([&,r](std::stop_token st){
            while(!st.stop_requested()){
                auto snap = store.get();// shared_ptr<const Config>
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
                (void)snap;
            }
            std::printf("reader %d exit\n", r);
        });
    }
    // 写者：每 200ms 更新一次
    std::jthread writer([&](std::stop_token st){
        int v =2;
    while (!st.stop_requested()){
        store.update(std::make_shared<const Config>(Config{v,"v"+std::to_string(v)}));
        //因为对象是 const Config，读者只能看，不能改。所以 3 个读者加上写者，可以同时存在、互不干扰
        ++v;
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        }
    });
    std::this_thread::sleep_for(std::chrono::seconds(1));
    // jthread 析构自动停止并 join
}