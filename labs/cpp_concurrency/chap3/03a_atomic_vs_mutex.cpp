#include <thread>
#include <atomic>
#include <mutex>
#include <chrono>
#include <cstdio>
#include <vector>

long g_plain =0;
std::mutex g_mtx;
long g_locked =0;
std::atomic<long> g_atomic{0};
constexpr int N =5'000'000;
constexpr int T =8;
template <typename F>
long long time_it(F f){
    auto t0 = std::chrono::steady_clock::now();
    f();
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
}

int main(){
    auto t_locked = time_it([]{
        std::vector<std::jthread> ts;
        for(int i=0;i<T;i++){
            ts.emplace_back([]{
                for (int j=0;j<N;j++){
                    std::lock_guard lk(g_mtx);
                    g_locked++;
                }
            });
        }
    });

    auto t_atomic = time_it([]{
        std::vector<std::jthread> ts;
        for(int i = 0;i<T;i++){
            ts.emplace_back([]{
                for(int j=0;j<N;j++){
                    g_atomic++;
                }
            });
        }
    });
    // 原因是mutex的锁争用导致大量 futex 系统调用和线程睡眠，
    // atomic 的  fetch_add 在 CPU 上用  lock xadd指令完成，几乎没有内核参与
    std::printf("mutex  : %lld ms, result=%ld\n", t_locked, g_locked);
    std::printf("atomic : %lld ms, result=%ld\n", t_atomic, g_atomic.load());
}