#include <thread>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <vector>

// jthread 内部 token 只对它自己那个线程可⻅。
// 如果想让多个线程同时响应一个停止信号，就
// 自己造一个  stop_source 分发 token。

std::atomic<long> work_count{0};

void worker(int id, std::stop_token st){
    while (!st.stop_requested()){
        ++work_count;
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    std::printf("worker %d stopped\n", id);
}
// atomic 只保证在修改数值的那一哆嗦（读-改-写）不会出错。
// 它绝对不会把整个 while 循环锁死，更不会阻止其他线程去执行 sleep。
// 所以 4 个线程的睡眠是并行的，累加的次数自然就是叠加的。
int main(){
    std::stop_source src;
    std::vector <std::jthread> threads;
    for(int i=0;i<4;++i){
        // 传入同一个 token：所有 jthread 会响应同一次 request_stop
        threads.emplace_back(worker, i, src.get_token());
    }

    std::this_thread::sleep_for(std::chrono::seconds(2));
    std::printf("main calls request_stop, work_count=%ld\n",
work_count.load());
    src.request_stop();// 一次触发，4 个 worker 都看到
    // threads 向量析构 → 每个 jthread 先 request_stop（无事发生，已 stop）再 join
    std::printf("main done\n");
}