#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#include <cstdio>
#include <cstring>
int main(){
    int fd =socket(AF_UNIX, SOCK_STREAM,0);
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    std::strncpy(addr.sun_path,"/tmp/demo_uds.sock",sizeof(addr.sun_path)-1);
    if (connect(fd,(sockaddr*)&addr,sizeof(addr))<0){
        perror("connect");return 1;
    }
    const char* msgs[]={"hello\n","world\n","bye\n"};
    for (auto m : msgs){
        write(fd, m, std::strlen(m));
        char buf[256];
        ssize_t n =read(fd, buf,sizeof(buf)-1);
        if (n >0){ buf[n]=0; std::printf("client echo: %s", buf);}
    }
    close(fd);
}