#include <thread>
#include <cstdio>
#include <vector>
#include <atomic>
#include <iostream>
std::atomic<long> counter = 0 ;// 非原子、非保护
void work(){
    for (int i =0; i <1'000'000;++i)
    ++counter;
}
int main(){
    {std::vector<std::jthread> ts;
        for (int i =0; i <4;++i) ts.emplace_back(work);
    }
    std::cout << "counter =" << counter << "(expected 4000000)\n";
}
// jthread 析构自动 join