#include <mutex>
#include <stdexcept>
#include <cstdio>
#include <iostream>
std::mutex mtx;
void may_throw(){
    std::lock_guard lk(mtx);
    std::cout<<"inside critical section\n";
    throw std::runtime_error("boom");// 异常逃逸
    // lk 析构 → unlock
    /*
    throw后面的代码都不会执行，但是C++编译器为了保证内存不泄露，
    会强制清理当前函数的局部作用域，局部变量lk的生命周期被强制结束，编译器调用
    lk的析构函数，执行mtx.unlock，锁被打开了
    然后异常被main catch住，再尝试mtx.try_lock()，发现是可以上锁的，
    因为mtx被析构函数，锁被打开了
    */
}

int main(){
    try{may_throw();}
    catch (const std::exception& e){
        std::cout << "caught:" << e.what() << std::endl;
        }
    if(mtx.try_lock()){
        std::cout << "mutex is free (RAII worked)\n";
        mtx.unlock();
    }
    else{
        std::cout << "mutex is LOCKED (bug!)\n";
    }
}