#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <iostream>
#include <string>
#include <vector>
#include <queue>
std::mutex mtx;
std::condition_variable cv;
std::atomic <int> process_counter[4];
std::queue <std::string> task_queue;

void worker(int id,std::stop_token st){
    std::stop_callback wake_on_stop(st,[]{
        std::printf("[callback] stop requested, notifying\n");
        std::lock_guard lk(mtx);
        cv.notify_all();
        //唤醒所有正在这个条件变量（cv）上睡觉（阻塞）的线程
    });

    while (true)
    {
        std::unique_lock lk(mtx);
        //cv.wait 在内部需要临时解锁，让主线程能抢到锁去塞数据，然后再重新加锁。
        // lock_guard 不支持中途解锁，所以只能用 unique_lock
        // 要求4：等待条件变量（有新任务 或 收到停止请求）
        cv.wait(lk, [&] { 
            return !task_queue.empty() || st.stop_requested(); 
        }); // 如果没数据，就死在这里
        if(st.stop_requested() && task_queue.empty()) break;

        if(!task_queue.empty()){
            std::string msg = task_queue.front();
            task_queue.pop();
            std::cout << "thread ID:" << id << " , info: " << msg << "\n";
            process_counter[id]++;
        }
        
    }
    
}

int main(){
    std::string line;
    std::stop_source src;
    std::vector <std::jthread> threads;
    for(int i=0;i<4;++i){
    // 传入同一个 token：所有 jthread 会响应同一次 request_stop
    threads.emplace_back(worker, i, src.get_token());
    }
    while(std::getline(std::cin,line)){
        if(line == "quit" || std::cin.eof()) break;
        {
            std::lock_guard lk(mtx);
            task_queue.push(line);
        }
        cv.notify_one();
    }
    src.request_stop();
    threads.clear();
    std:: cout << "stoped" << std::endl;
    for (int i = 0; i < 4; ++i) {
        std::cout << "worker " << i << " processed " << process_counter[i].load() << " msgs\n";
    }
    std::cout << "main done\n";

}