#include <unistd.h>
#include <sys/wait.h>
#include <thread>
#include <cstdio>

int g = 0;
int main(){
    // ---- fork：进程地址空间独立 ----
    std::printf("=== fork ===\n");
    pid_t pid = fork();
    if(pid == 0){
        g = 42;
        std::printf("child : g=%d\n", g);
        _exit(0);
    }
    waitpid(pid,nullptr,0);
    std::printf("parent: g=%d\n", g);// 仍是 0
    // ---- thread：共享 g ----
    std::printf("=== thread ===\n");
    g =0;
    std::jthread t([]{ g =99;});
    t.join();
    std::printf("main  : g=%d\n", g);// 99
    /*
    fork 后父子有相同的虚拟地址，但物理⻚是写时复制——一方改了另一方看不到；
    线程共享同一份内存，改了对所有线程可⻅。
    */
}