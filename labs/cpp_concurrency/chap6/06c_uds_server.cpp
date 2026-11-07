#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#include <cstdio>
#include <cstring>
// 本机进程间的 socket，不走网络协议栈，直接在内核里传递数据。比 TCP 环回延迟更
// 低、吞吐更高

int main(){
    const char* path ="/tmp/demo_uds.sock";
    unlink(path);
    int lfd = socket(AF_UNIX,SOCK_STREAM,0);
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    std::strncpy(addr.sun_path, path,sizeof(addr.sun_path)-1);
    bind(lfd,(sockaddr*)&addr,sizeof(addr));
    listen(lfd,8);
    std::printf("listening on %s\n", path);
    //接受：阻塞等待，直到有客户端连上来
    int cfd =accept(lfd,nullptr,nullptr);
    char buf[256];
    ssize_t n;
    while ((n =read(cfd, buf,sizeof(buf)-1))>0){
        buf[n]=0;
        std::printf("server got: %s", buf);
        write(cfd, buf, n);
    }
    close(cfd);
    close(lfd);
    unlink(path);
}