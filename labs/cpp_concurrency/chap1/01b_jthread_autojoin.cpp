#include <thread>
#include <chrono>
#include <cstdio>

void worker(std::stop_token st){
    for (int i =0; i <50;++i){
        if (st.stop_requested()){
        std::printf("worker stopped early at tick %d\n", i);
    return;
    }
        std::printf("tick %d\n", i);
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }
        std::printf("worker done\n");
}
    //  std::jthread 的析构函数。当大括号 } 结束，t 被销毁时，
    //它做了两件事：
    // 第一步：发送停止请求。它自动调用 t.request_stop()，
    //   这会将内部的 std::stop_token（也就是你 worker 函数接收到的参数 st）的状态设置为“已请求停止”。
    // 第二步：阻塞等待。它自动调用 t.join()，主线程停在这里，等子线程彻底结束才能继续往下走。

    //因为主线程打印完 "main leaving scope soon" 后立刻撞上了 }，
    //它立刻发出了“停止请求”。子线程在下一次循环检查时，发现 st.stop_requested()
    //变成了 true，于是触发了 return，提前结束了。
int main(){
    {
        std::jthread t(worker);
        //std::this_thread::sleep_for(std::chrono::milliseconds(200));
        std::printf("main leaving scope soon\n"); 
    }
    //大括号 {} 在 C++ 中划定了一个作用域（Scope）。
    //变量在离开作用域时会立刻被销毁。
    std::printf("main done\n");
}