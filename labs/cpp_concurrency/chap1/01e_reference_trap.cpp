#include <thread>
#include <chrono>
#include <cstdio>

//std::thread /  std::jthread 的构造函数会按值拷⻉参数（除非用  std::ref），然后在新线程
//里以引用的形式把它们传给线程函数
//传  int、std::string 等值类型——安全，拷⻉一份；
///传  &x（引用）——危险，x 必须活到线程结束；
//传  std::ref(x) 或  std::cref(x)——显式声明"我要引用"，
//同样要求 x 存活

void by_value(int x){
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    std::printf("by_value: x=%d\n", x);
}

void by_ref(int& x){
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    x++;
    std::printf("by_ref: x=%d\n", x);
}

int main(){
    
    {
        int a =10;
        //std::jthread t1(by_value, a);// 拷贝 a
        
        std::jthread t2(by_ref, std::ref(a));// 显式引用
        
    }
    std::this_thread::sleep_for(std::chrono::seconds(2));
    std::printf("main done\n");
}