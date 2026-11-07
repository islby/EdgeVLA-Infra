#include <sys/mman.h>
#include <sys/wait.h>
#include <fcntl.h>
#include <unistd.h>
#include <cstdio>
#include <cstring>

//POSIX 共享内存：跨进程"看到同一个物理内存"
//让两个完全独立的进程，直接读写同一块物理内存
struct Shared {
    int counter;
    char msg[64];
};
int main(){
    const char* name = "/demo_shm";
    shm_unlink(name);// 如果系统里之前有叫这个名字的共享内存，先删掉（清理现场）
    // 1. 在内核中创建或打开一块共享内存，返回一个文件描述符 fd
    int fd = shm_open(name, O_CREAT | O_RDWR, 0600);
    // 2.设置共享内存的大小
    ftruncate(fd,sizeof(Shared));
    // 3. 内存映射（核心魔法）：把刚才那块内存，映射到当前进程的虚拟地址空间
    // MAP_SHARED 意思是：我在这里改的数据，要同步给别人看！
    /*
    当你调用 shm_open 时，操作系统内核会在物理内存（RAM）中开辟一块特殊的区域（由内核直接管理）。
    当你调用 mmap 并且传入 MAP_SHARED 标志时，内核就修改了进程的页表：
    进程 A（父）的虚拟地址 s，映射到了内核的 共享物理内存页 P。
    进程 B（子）的虚拟地址 s，也映射到了内核的 共享物理内存页 P
    */
    auto* s =(Shared*)mmap(nullptr,sizeof(Shared),PROT_READ | PROT_WRITE, MAP_SHARED, fd,0);
    s->counter-0;
    std::strcpy(s->msg,"init");
    pid_t pid =fork();
    //在默认情况下，Linux 的 fork() 就是无序并发的
    if (pid == 0){
        for(int i=0;i<5;i++){
            ++s->counter;
            std::snprintf(s->msg,sizeof(s->msg),"child wrote %d", i);
            usleep(200000);
        }
        _exit(0);
    }
    for (int i=0;i<5;i++){
        // 注意看！父进程并没有去接收子进程的消息，而是直接读取 s 指针里的内容
        std::printf("parent sees: counter=%d msg=\"%s\"\n", s->counter, s->msg);
        usleep(200000);
    }
    waitpid(pid,nullptr,0);
    munmap(s,sizeof(Shared));
    close(fd);
    shm_unlink(name);
    /*
    在并发编程里（无论是多进程还是多线程），只要没加锁/没同步，你就永远不能假设谁的代码先执行
    共享内存只负责“传数据”，不负责“同步”。标准做法是引入信号量（Semaphore），
    比如 POSIX 命名信号量 sem_open，或者进程间互斥锁（pthread_mutex_t 配置为 PTHREAD_PROCESS_SHARED 属性）
    */
}
