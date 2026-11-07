import rclpy
from rclpy.node import Node
from std_msgs.msg import String

#事件驱动或定时器
class BestPracticeNode(Node):
    def __init__(self):
        super().__init__('best_practice_node')
        self.create_subscription(String,'/trigger', self.trigger_cb,10)
        self.create_subscription(String,'/data', self.data_cb,10)
        self.data_ready =False
        self.timer =None
    def data_cb(self, msg):
        self.get_logger().info("收到数据！")
        self.data_ready =True
    def trigger_cb(self, msg):
        self.get_logger().warning("触发！启动定时器检查状态...")
        # 不要用 while 循环死等，而是创建一个定时器，每 100ms 检查一次
        self.timer = self.create_timer(0.1, self.check_status)
    def check_status(self):
        if self.data_ready:
            self.get_logger().info("定时器发现数据准备好了，干活！")
            self.timer.cancel()# 停止定时器
            self.data_ready =False # 重置状态
def main(args=None):
    rclpy.init(args=args)
    node = BestPracticeNode()
    # 即使是单线程执行器，也不会卡死
    rclpy.spin(node)
    rclpy.shutdown()