#include <sys/signalfd.h>
#include <unistd.h>
#include <csignal>
#include <cstdio>

/*
坑 1：异步安全（Async-signal-safe）
    打断的时机是不可预测的：信号可能在你主程序执行 malloc() 分配内存、或者 printf() 往屏幕写字的任意一条汇编指令时突然到来。
    内部有锁和状态：printf 底层往往有内部的互斥锁和全局缓冲区。如果信号到来时，主线程刚好持有了 printf 的锁，然后在信号处理函数里又调用了 printf，它就会去抢同一把锁。自己抢自己持有的锁，直接死锁！
    什么是安全的？ 只有极少数几十个 C 标准库函数是“异步信号安全”的。这意味着它们的内部实现绝没有全局变量、没有锁、不分配内存。比如 write()（直接陷入内核发系统调用）和 _exit()（直接退出）。
    (注意：std::cout、new、malloc 全都不安全！)
坑 2：竞态（Race Condition）
    只能用 volatile sig_atomic_t（通常就是个 32 位的 int）。
    sig_atomic_t 保证了对它的读写是绝对的单个原子操作（一步完成，不会被打断）。
    volatile 告诉编译器：“这变量随时会被信号偷偷改掉，别把它缓存到 CPU 寄存器里，每次都老老实实去内存里读。”
    局限性：它只能用来做一个简单的标志位（比如 volatile sig_atomic_t flag = 1;），你绝对不能在里面放数组、结构体或者做复杂逻辑
坑 3：多线程（Multi-threading）
    现象：你的程序开了 8 个线程。此时外部用 kill 发来一个信号。Linux 内核会随机抽签，挑这 8 个线程中的一个，把信号塞给它。 你根本无法控制是谁接电话。

    灾难发生：
    假设线程 A 抢到了 std::mutex mtx;，正在临界区里修改数据。
    此时信号来了，恰好内核把这个信号分发给了线程 A。线程 A 立刻暂停手头的工作，跳进信号处理函数去接电话。
    如果信号处理函数里，你写了 lock(mtx) —— 完了！死锁了！ 因为锁在线程 A 自己手里，它永远等不到自己释放锁，直接原地升天。
*/

int main(){
    sigset_t set;
    sigemptyset(&set);
    sigaddset(&set ,SIGINT); //把 SIGINT（你在终端按 Ctrl+C 发出的信号）加入名单
    sigaddset(&set, SIGTERM);//把 SIGTERM（系统关机或 kill 命令默认发出的信号）加入名单
    sigprocmask(SIG_BLOCK, &set, nullptr); //必须先阻塞
    int sfd = signalfd(-1,&set,SFD_CLOEXEC);
    //&set：告诉内核：“只要有我这个名单（SIGINT 和 SIGTERM）里的信号来了，你就往这个 sfd 里塞数据
    std::printf("waiting for SIGINT/SIGTERM... (Ctrl-C or kill -TERM %d)\n",(int)getpid());
    signalfd_siginfo si; //这是内核专门为 signalfd 定制的结构体，用来存放读出来的信号详情（比如是几号信号、是谁发的、附带数据等
    ssize_t n = read(sfd,&si,sizeof(si)); //如果当前没有信号到来，这个 read 会像读空管道一样死死阻塞（休眠，不占 CPU）
    if(n == sizeof(si)){
        std::printf("got signal %u\n", si.ssi_signo);
    }
    close(sfd);
}
/*
它的核心思路是：把信号“物理隔离”。
    先把所有线程的信号全部屏蔽掉（sigprocmask）。
    创建一个 signalfd。当信号到来时，它根本不会去执行任何处理函数，而是变成了一个普通的“文件描述符（FD）”里的数据！
    把这个 FD 扔进你的 epoll 循环里。
这样一来，信号就变成了一个“普通的事件”。主线程在 epoll_wait 醒来，从容地从 signalfd 里 read 出来，这期间你想怎么 printf 就怎么 printf，想怎么加锁就怎么加锁，完全不存在任何异步抢占和死锁风险！

    唯一的例外：如果你发 kill -9（SIGKILL），程序会直接秒死。因为 SIGKILL 是内核级的终极杀招，
    操作系统不允许任何程序阻塞或捕获它，这也是系统设计的最后一道保险
*/