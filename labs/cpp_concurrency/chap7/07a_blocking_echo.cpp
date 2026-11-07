#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#include <cstdio>
#include <cstring>
//阻塞 echo —— 一次只能服务一个连接
int main(){
    const char* path = "/tmp/block_echo.sock";
    unlink(path);
    int lfd = socket(AF_UNIX,SOCK_STREAM,0);
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    std::strncpy(addr.sun_path,path,sizeof(addr.sun_path)-1);
    bind(lfd,(sockaddr*)&addr,sizeof(addr));
    listen(lfd,8);
    std::printf("blocking server on %s\n",path);
    for(;;){
        int cfd = accept(lfd,nullptr,nullptr);//阻塞
        char buf[1024];
        ssize_t n;
        while((n = read(cfd,buf,sizeof(buf))) > 0){ // 阻塞在单个连接上
            std::printf("served %zd bytes\n", n);
            write(cfd, buf, n);
        }
        close(cfd);
    }
}
/*
在单线程下，任何一个阻塞调用，都会拖死整个程序，让程序无法响应其他事件。
这就是为什么你做那个 100Hz 的机器人控制节点时，绝对不能把阻塞的网络调用放在 
ROS 回调里，而必须交给子线程（std::jthread）或者用 epoll 的原因
要么多线程/多进程，要么改成非阻塞 + epoll
*/