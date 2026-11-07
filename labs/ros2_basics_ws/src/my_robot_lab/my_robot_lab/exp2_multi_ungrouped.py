import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from rclpy.executors import MultiThreadedExecutor
import time

class UngroupedNode(Node):
    def __init__(self):
        super().__init__('deadlock_node')
        self.create_subscription(String,'/trigger',self.trigger_cb,10)
        self.create_subscription(String,'/data',self.data_cb,10)
        self.data_ready = False

    def data_cb (self,msg):
        self.get_logger().info("收到数据,data_ready 设为 True")
        self.data_ready =True
    def trigger_cb(self, msg):
        self.get_logger().warning("触发 Trigger,开始死循环等待 data_ready...")
        # 忙等待
        while not self.data_ready:
            time.sleep(0.01)
        self.get_logger().info("死锁解除，拿到了 data_ready！")
def main(args=None):
    rclpy.init(args=args)
    node = UngroupedNode()
    # 使用多线程执行器，分配 4 个线程
    '''
    把执行器换成  MultiThreadedExecutor 但不加 Callback Group
    默认都在MutuallyExclusive 互斥组里  
    '''
    executor = MultiThreadedExecutor(num_threads=4)
    #执行器虽然有多线程，但在这个组内一次只允许执行一个回调
    executor.add_node(node)
    executor.spin()
    rclpy.shutdown()

if __name__ =='__main__':
    main()