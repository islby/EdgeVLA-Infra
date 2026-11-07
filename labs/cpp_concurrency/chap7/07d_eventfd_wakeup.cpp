#include <sys/eventfd.h>
#include <sys/epoll.h>
#include <thread>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <unistd.h>

/*
为什么不直接把队列加到 epoll 里？
因为 epoll 只能监控 文件描述符（FD）（比如 socket、文件、管道）。
普通的 std::queue 或者数组，在内存里连个 FD 编号都没有，epoll 
根本“看”不到它。

难道我只能用轮询（轮询队列）的方式吗？
如果不加 eventfd，你的 epoll 线程只能通过 epoll_wait 设置超时
（比如 10ms 超时）。每 10ms 醒来一次，去 epoll_wait 看一眼网络，
再去普通队列看一眼有没有数据。这会导致极大的 CPU 浪费，并且
网络响应会产生高达 10ms 的延迟。
*/

int main(){
    int efd = eventfd(0,EFD_CLOEXEC|EFD_NONBLOCK);
    int ep = epoll_create1(0);
    epoll_event ev{}; 
    ev.events = EPOLLIN; 
    ev.data.fd = efd;
    epoll_ctl(ep, EPOLL_CTL_ADD, efd,&ev); //绑到ep上
    std::atomic<int> pending{0};
    std::jthread producer([&](std::stop_token st){
        while (!st.stop_requested()){
            ++pending;
            uint64_t one =1;
            (void)!write(efd,&one,sizeof(one));// 唤醒 epoll
            std::this_thread::sleep_for(std::chrono::milliseconds(300));
            }
        });
    for (int i =0; i <10;++i){
        epoll_event out;
        epoll_wait(ep,&out,1,-1);// 阻塞到有事件
        uint64_t val;
        (void)!read(efd,&val,sizeof(val));
        std::printf("woke up: pending=%d, val=%lu\n", pending.load(),(unsigned long)val);
    }
    std::printf("done\n");

    /*
    意义：eventfd 让"非 fd 事件"（比如队列来了数据）也能统一进 epoll 
    的事件循环，是阶段 8 信号优雅退出的基础之一*/
}