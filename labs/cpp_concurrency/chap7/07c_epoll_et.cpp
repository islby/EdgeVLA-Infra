#include <sys/epoll.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#include <fcntl.h>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <vector>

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
    ev.events = EPOLLIN | EPOLLET;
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
                if(cfd < 0){
                    if(errno == EAGAIN || errno == EWOULDBLOCK)
                            //errno == EAGAIN表示目前暂时没有数据，过会再来试试
                                break;
                    else{
                        std::printf("get in error");
                    }
                }
                set_nonblock(cfd);
                epoll_event ce{}; 
                ce.events = EPOLLIN | EPOLLET; 
                ce.data.fd = cfd;
                // LT
                epoll_ctl(ep, EPOLL_CTL_ADD, cfd,&ce);
                std::printf("accept fd=%d\n", cfd);
                
            }
            else{
                for(;;){
                    char buf[4096];
                    ssize_t r =read(fd, buf,sizeof(buf));
                    if(r>0){
                        write(fd,buf,r);
                    }else if(r == 0){
                        std::printf("close fd=%d\n", fd);
                        epoll_ctl(ep,EPOLL_CTL_DEL,fd,nullptr);
                        close(fd);break;
                    } else{
                            if(errno == EAGAIN || errno == EWOULDBLOCK)
                            //errno == EAGAIN表示目前暂时没有数据，过会再来试试
                                break;
                            else{
                                epoll_ctl(ep, EPOLL_CTL_DEL, fd,nullptr);
                                close(fd);
                            }
                    }
                }
            }
        }
    }
}