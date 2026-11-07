#include <thread>
#include <mutex>
#include <deque>
#include <memory>
#include <optional>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <iostream>
//unique_ptr 通过队列传递所有权
struct Payload {
    int id;
    static std::atomic<int> live;
    explicit Payload(int i):id(i){++live; std::printf("  ctor #%d(live=%d)\n", id, live.load());}
~Payload(){--live; std::printf("  dtor #%d (live=%d)\n", id,live.load());}
};

std::atomic<int> Payload::live{0};
std::mutex mtx;
std::deque<std::unique_ptr<Payload>> dq;

void consumer(std::stop_token st){
    while(!st.stop_requested()){
        std::unique_ptr<Payload> p;
        {
            std::lock_guard lk(mtx);
            if(!dq.empty()){
                // unique_ptr 是可移动不可拷⻉的，所以它的所有权在队列中"显式转移"
                // 多个  unique_ptr 实例分散在线程间，每个实例只被一个线程拥有——没有析构竞争；
                // 这比  shared_ptr 更轻（没有原子引用计数），是"一个对象只属于一个线程"时的首选
                p = std::move(dq.front());// 所有权从队列移动到 p
                dq.pop_front();
            }
        }
        if (p){
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
            // p 离开作用域 → Payload 析构
        }else{
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    //clear
    std::lock_guard lk(mtx);
    dq.clear();
}
int main(){
    {
    std::jthread c(consumer);
    for (int i=0;i<10;++i){
        auto p = std::make_unique<Payload>(i);
        std::lock_guard lk(mtx);
        dq.push_back(std::move(p));// 所有权移入队列
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    }
    std::printf("final live=%d (should be 0)\n", Payload::live.load());
    // 调用普通成员（id）：用 对象.成员 或 对象->成员。
    // 调用静态成员（live）：永远用 类名::成员
}