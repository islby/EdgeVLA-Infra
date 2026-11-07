#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <unistd.h>
#include <cstdio>
#include <cstring>
int main(){
    int lfd = socket(AF_INET, SOCK_STREAM, 0);
    int one = 1;
    setsockopt(lfd,SOL_SOCKET,SO_REUSEADDR,&one,sizeof(one));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr =htonl(INADDR_LOOPBACK);// 127.0.0.1
    addr.sin_port =htons(18080);
    bind(lfd,(sockaddr*)&addr,sizeof(addr));
    listen(lfd,8);
    std::printf("listening on 127.0.0.1:18080\n");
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
}