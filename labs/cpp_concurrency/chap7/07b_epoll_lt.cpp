#include <sys/epoll.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#include <fcntl.h>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <vector>
/*
epoll 是 Linux 内核提供的一个“超级事件调度器（Reactor）”
专门用来高效地监控多个文件描述符（FD）的状态变化

观察：水平触发LT下，一次  read 只读一部分、没读干净，
epoll_wait 会再次返回该 fd——这就是"水平"的含义

假设客户端一口气发了 10000 字节，而你只读了 4096 字节，缓冲区里还剩 5904 字节没读。

因为在 LT 模式下：下一次循环执行 epoll_wait 时，它依然会把这个 fd 吐给你
告诉你：“兄弟，这个 fd 还有数据没读完呢，接着读！”

*/
static void set_nonblock(int fd){
    int fl =fcntl(fd, F_GETFL,0);
    fcntl(fd, F_SETFL, fl | O_NONBLOCK); //设置fd为非阻塞
}
int main(){
    const char* path ="/tmp/epoll_lt.sock";
    unlink(path);
    int lfd =socket(AF_UNIX, SOCK_STREAM,0);
    sockaddr_un addr{}; addr.sun_family = AF_UNIX;
    std::strncpy(addr.sun_path, path,sizeof(addr.sun_path)-1);
    bind(lfd,(sockaddr*)&addr,sizeof(addr));
    listen(lfd,128);
    set_nonblock(lfd);
    int ep = epoll_create1(0);
    epoll_event ev{};
    ev.events = EPOLLIN;
    ev.data.fd = lfd;
    epoll_ctl(ep,EPOLL_CTL_ADD,lfd,&ev);
    std::vector<epoll_event>events(64);
    std::printf("LT server on %s\n", path);
    for(;;){
        int n = epoll_wait(ep,events.data(),events.size(),-1);
        for (int i=0;i<n;++i){
            int fd = events[i].data.fd;
            if(fd == lfd){
                int cfd =accept(lfd,nullptr,nullptr);
                if (cfd >=0){
                    set_nonblock(cfd);
                    epoll_event ce{}; 
                    ce.events = EPOLLIN; 
                    ce.data.fd = cfd;
                    // LT
                    epoll_ctl(ep, EPOLL_CTL_ADD, cfd,&ce);
                    std::printf("accept fd=%d\n", cfd);
                }
            }
            else{
                char buf[4096];
                ssize_t r =read(fd, buf,sizeof(buf));
                if(r>0){
                    write(fd,buf,r);
                }else if(r == 0){
                    std::printf("close fd=%d\n", fd);
                    epoll_ctl(ep,EPOLL_CTL_DEL,fd,nullptr);
                } else if(errno != EAGAIN && errno != EWOULDBLOCK){
                    epoll_ctl(ep, EPOLL_CTL_DEL, fd,nullptr);
                    close(fd);
                }

            }
        }
    }
}