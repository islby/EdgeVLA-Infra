import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray

class SubscriberNode(Node):
    def __init__(self):
        super().__init__("minimal_sub")
        self.sub = self.create_subscription(Float64MultiArray,'/joint_target',self.subcallback,10)
        self.count = 0
        self.get_logger().info('minimal_node started')

    def subcallback(self,msg):
        # 用 list() 把它转成普通列表，或者直接转成字符串
        data_list = list(msg.data) 
        self.get_logger().info(f"Received: {data_list}")

def main(args=None):
    rclpy.init(args=args)
    node = SubscriberNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

    if __name__ == "__main__":
        main()