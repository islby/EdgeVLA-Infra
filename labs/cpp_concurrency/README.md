# C++ 并发与 Linux 实验

第一周基础学习代码，与机器人端主工程独立保存。

| 目录 | 内容 |
| --- | --- |
| chap1 | thread、jthread、stop token、生命周期 |
| chap2 | 数据竞争、condition_variable、BoundedQueue |
| chap3 | atomic / mutex、Latest-only |
| chap4 | RAII、智能指针、共享快照 |
| chap5 | 时间测量 |
| chap6 | 进程、共享内存、Unix Domain Socket、TCP |
| chap7 | 阻塞 I/O、epoll、eventfd |
| chap8 | signalfd、事件循环与优雅退出 |

## 编译示例

在支持 C++20 的 Linux 编译环境中，从本目录运行：

```bash
mkdir -p build
g++ -std=c++20 -pthread -Wall -Wextra chap2/02c_bounded_queue.cpp -o build/bounded_queue
./build/bounded_queue
```

各文件是独立实验，不应把全部 `.cpp` 链接成一个程序。部分示例有意演示数据竞争、死锁、线程终止或引用生命周期错误；阅读源码后逐项运行，不能把它们全部作为应当正常退出的测试。

网络实验需要按对应源码启动服务端与客户端。原目录中的可执行文件未纳入本仓库，构建时统一输出到 `build/`。
