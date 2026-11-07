#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <chrono>
#include <cstdio>

// 有时候线程主循环不是每次迭代都能及时检查  stop_requested()（例如阻塞在某个⻓函数
// 里）。std::stop_callback 让你在线程被通知停止的那一刻执行一个回调，可以在里面做唤
// 醒、置标志等

// std::atomic 适用于“极短小、单个变量的数据安全”，比如计数器、标志位。
// 它不能用来做等待。如果你用 atomic 写个 while (!ready) {}，CPU 会直接 100% 满载。

// std::condition_variable 适用于“复杂的等待条件”和“线程间的睡眠唤醒”。
// 比如“队列里有数据了，消费者线程醒来去取”

std::mutex mtx;
std::condition_variable cv;
std::atomic <int> events{0};

void worker(std::stop_token st){
    // 一旦有人 request_stop，就 notify cv 唤醒下面的 wait
    std::stop_callback wake_on_stop(st,[]{
        std:printf("[callback] stop requested, notifying\n");
        std::lock_guard lk(mtx);
        cv.notify_one();
        //唤醒一个正在这个条件变量（cv）上睡觉（阻塞）的线程
    });
    while(!st.stop_requested()){
        std::unique_lock lk(mtx);
        // 带超时的等待，避免长时间睡眠看不见停止请求
        cv.wait_for(lk,std::chrono::milliseconds(200));
        //cv.wait(lk);
        //周期轮询
        ++events;
        std::printf("[worker] event %d\n", events.load());
    }
    std::printf("[worker] leaving\n");
}

int main(){
    {
        std::jthread t(worker);
        std::this_thread::sleep_for(std::chrono::milliseconds(1000));
        std::printf("main leaving scope, will request_stop\n");
    }
    std::printf("main done\n");
}