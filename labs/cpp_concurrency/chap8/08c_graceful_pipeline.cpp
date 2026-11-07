#include <thread>
#include <mutex>
#include <condition_variable>
#include <deque>
#include <optional>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <csignal>
#include <sys/signalfd.h>
#include <sys/epoll.h>
#include <unistd.h>
template <typename T>
//把阶段 1 的  jthread、阶段 2 的有界队列、阶段 8 的 signalfd 
//合成一个能按 Ctrl-C 优雅退出的程序
class BoundedQueue{
    std::mutex mtx_;
    std::condition_variable nf_,ne_;
    std::deque<T> q_;
    size_t cap_;
    bool closed_ = false;
public:
    explicit BoundedQueue(size_t cap) : cap_(cap) {}
    bool push(T v){
        std::unique_lock lk(mtx_);
        nf_.wait(lk,[&](){return q_.size() < cap_ || closed_;});
        if(closed_) return false;
        q_.push_back(std::move(v));
        ne_.notify_one();
        return true;
    }

    std::optional<T> pop(){
        std::unique_lock lk(mtx_);
        ne_.wait(lk,[&](){return !q_.empty() || closed_;});
        if (q_.empty())return std::nullopt;
        T v = std::move(q_.front());
        q_.pop_front();
        nf_.notify_one();
        return v;
    }
    void close(){
        std::lock_guard lk(mtx_);
        closed_ = true;
        nf_.notify_all();
        ne_.notify_all();
    }
};

int main(){
    //1.屏蔽信号+创建signalfd
    sigset_t set;
    sigemptyset(&set);
    sigaddset(&set,SIGINT);
    sigaddset(&set,SIGTERM);
    sigprocmask(SIG_BLOCK,&set,nullptr);
    int sfd = signalfd(-1,&set,SFD_CLOEXEC|SFD_NONBLOCK);
    //2.数据管道
    BoundedQueue<int> q(8);
    std::atomic<int> produced{0},consumed{0};
    std::jthread producer([&](std::stop_token st){
        int i = 0;
        while (!st.stop_requested())
        {
            if(!q.push(i)) break;
            ++produced;
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            ++i;
        }
        std::printf("[P] exit, produced=%d\n", produced.load());
    });
    std::jthread consumer([&](std::stop_token st){
        while (!st.stop_requested())
        {
            while(auto v = q.pop()){
                ++consumed;
                std::this_thread::sleep_for(std::chrono::milliseconds(200));
            }
        }
        std::printf("[C] exit, consumed=%d\n", consumed.load());
    });
    // 3. 主线程：epoll 等信号
    int ep =epoll_create1(0);
    epoll_event ev{}; ev.events = EPOLLIN; ev.data.fd = sfd;
    epoll_ctl(ep, EPOLL_CTL_ADD, sfd,&ev);
    std::printf("running... Ctrl-C to stop\n");
    epoll_event out;
    epoll_wait(ep,&out,1,-1);
    signalfd_siginfo si;
    (void)!read(sfd,&si,sizeof(si));
    std::printf("main got signal %u, shutting down\n", si.ssi_signo);
    // 4. 优雅退出：先关闭队列，让 producer/consumer 自然退出
    q.close();
    // jthread 析构：先 request_stop 再 join
    std::printf("main done\n");
}


