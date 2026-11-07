#include <thread>
#include <cstdio>
#include <chrono>


void work(){
    std::printf("work running\n");
    std:: this_thread::sleep_for(std::chrono::milliseconds(200));
    std::printf("worker done\n");

}
// void maybe_throw(bool t){if (t)throw std::runtime_error("boom");}

int main(){
    std:: thread t(work);
    std:: printf("main returning\n");
    t.detach();
    //不立刻退出，给子线程一些缓冲
    std::this_thread::sleep_for(std::chrono::seconds(1));
}