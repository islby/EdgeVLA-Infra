import rclpy
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from std_msgs.msg import String
import time

# 多线程执行器 + 显式分组（拯救死锁
'''
在你的代码里，具体是这样跑的：
终端发送 /trigger 消息。线程 A 抢到了任务，进入 trigger_cb,然后遇到了你的死循环 while not self.data_ready,线程 A 彻底卡死（睡在原地）。
此时，终端发送 /data 消息。如果只有一个线程（单线程），整个程序就死锁了。
但因为你有 4 个线程，线程 B 闲着呢！执行器就把 /data 的任务交给了线程 B。
线程 B 执行 data_cb 把 self.data_ready 改成了 True。
线程 A 在睡梦中检查到 data_ready 变了 开心地跳出死循环，打印“成功拿到数据”。
此时，线程 C 和线程 D 在干嘛？ 它们在睡觉（挂起） 因为只有两个任务，不需要那么多人。
'''
class GroupedNode(Node):
    def __init__(self):
        super().__init__('grouped_node')

        #创建两个不同的回调组
        self.group_a = MutuallyExclusiveCallbackGroup()
        self.group_b = MutuallyExclusiveCallbackGroup()
        # 将不同的回调绑定到不同的组
        self.create_subscription(String,'/trigger', self.trigger_cb,10,
        callback_group=self.group_a)
        self.create_subscription(String,'/data', self.data_cb,10,
        callback_group=self.group_b)    
        self.data_ready = False
    def data_cb(self, msg):
        self.get_logger().info("收到数据！")
        self.data_ready =True
    def trigger_cb(self, msg):
        self.get_logger().warning("开始死循环...")
        while not self.data_ready:
        #同一时刻，无论你开了多少个 Python 线程，只能有一个线程能拿到 GIL 并执行 Python 代码
        #除了 sleep，当你做网络请求、读写文件、甚至用 PyTorch 跑大模型推理时，底层也会自动释放 GIL。
            time.sleep(0.01)
        self.get_logger().info("成功拿到数据，退出循环！")

def main():
    rclpy.init()
    node = GroupedNode()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    executor.spin()
    rclpy.shutdown()