#include <thread>
#include <cstdio>
    int main(){
    unsigned n = std::thread::hardware_concurrency();
    std::printf("hardware_concurrency = %u\n", n);
    std::printf("(note: may report 0 if not determinable, may include HT threads)\n");
}