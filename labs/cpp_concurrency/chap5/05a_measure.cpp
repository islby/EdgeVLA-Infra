#include <chrono>
#include <thread>
#include <cstdio>
using namespace std::chrono;
int main(){
    auto s0 = steady_clock::now();
    auto w0 = system_clock::now();
    std::this_thread::sleep_for(milliseconds(300));
    auto s1 = steady_clock::now();
    auto w1 = system_clock::now();
    auto ds =duration_cast<microseconds>(s1 - s0).count();
    auto dw =duration_cast<microseconds>(w1 - w0).count();
    std::printf("steady elapsed : %lld us\n",(long long)ds);
    std::printf("system elapsed : %lld us\n",(long long)dw);
}