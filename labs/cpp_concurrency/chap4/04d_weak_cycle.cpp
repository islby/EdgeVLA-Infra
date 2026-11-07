#include <memory>
#include <cstdio>
struct Node {
    int id;
    std::shared_ptr<Node> next;
    std::weak_ptr<Node> prev;// 反向用 weak_ptr 打破循环
    explicit Node(int i):id(i){ std::printf("ctor %d\n", id);}
    ~Node(){ std::printf("dtor %d\n", id);}
};
int main(){
{
    auto a = std::make_shared<Node>(1);
    auto b = std::make_shared<Node>(2);
    a->next = b;
    b->prev = a;//weak，不增加引用计数
}
    // a 的引用计数：main 作用域 + b->prev（weak，不计）
    // b 的引用计数：a->next
    // 两个都归零 → dtor 2、dtor 1
    std::printf("end\n");
    /*
    shared_ptr 是一条真绳子，把两个对象绑在一起。相互绑定，就变成了死结（谁也别想走）。
    weak_ptr 是一条虚线，它能指着对方，但它不增加对方的寿命。
    当本体死了，虚线自动断开（所以用 weak_ptr 访问对象时，一定要先 .lock() 检查对方是不是还活着）
    */
}