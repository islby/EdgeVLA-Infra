#include <thread>
#include <mutex>
#include <condition_variable>
#include <chrono>
#include <cstdio>

std::mutex mtx;
std::condition_variable cv;
bool ready = false;
void worker(std::stop_token st){
    std::printf("[W] waiting\n");
    std::unique_lock lk(mtx);
    cv.wait(lk,[]{return ready;});// 谓词：ready 为 true 才返回
    std::printf("[W] resumed\n");
}

int main(){
    std::jthread t(worker);
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    std::printf("[M] setting ready\n");
    {
        std::lock_guard lk(mtx);
        ready = true;
    }
   cv.notify_one();
}