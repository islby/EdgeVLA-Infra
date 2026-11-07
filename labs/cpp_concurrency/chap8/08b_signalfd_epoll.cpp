#include <sys/signalfd.h>
#include <sys/epoll.h>
#include <unistd.h>
#include <csignal>
#include <cstdio>
/*
signalfd 不支持 EPOLLET，必须用水平触发。这是 FAQ。
加入 epoll 后，可以把信号和网络 fd、eventfd 一起调度
*/
int main(){
    sigset_t set;
    sigemptyset(&set);
    sigaddset(&set, SIGINT);
    sigaddset(&set, SIGTERM);
    sigprocmask(SIG_BLOCK,&set,nullptr);
    int sfd =signalfd(-1,&set, SFD_CLOEXEC | SFD_NONBLOCK);
    int ep = epoll_create1(0);
    epoll_event ev{};
    ev.events = EPOLLIN; // LT 水平触发模式
    ev.data.fd = sfd;//当 epoll_wait 醒来时，它需要知道是哪个 FD 触发的。我们把 sfd 绑定在这个结构体上
    epoll_ctl(ep,EPOLL_CTL_ADD,sfd,&ev);//EPOLL_CTL_ADD 表示把 sfd 加进 ep 的监控红黑树里
    std::printf("pid=%d, waiting for signal via epoll...\n",(int)getpid());
    epoll_event out;
    epoll_wait(ep,&out,1,-1);
    signalfd_siginfo si;
    (void)!read(sfd,&si,sizeof(si));//为了消除编译器对“忽略 read 返回值”的警告
    std::printf("main got signal %u\n", si.ssi_signo);
}