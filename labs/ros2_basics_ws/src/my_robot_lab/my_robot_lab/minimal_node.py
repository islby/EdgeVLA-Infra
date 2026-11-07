import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray

class MinimalNode(Node):
    def __init__(self):
        super().__init__("minimal_node")
        self.pub = self.create_publisher(Float64MultiArray,'/joint_target',10)
        self.timer = self.create_timer(0.5,self.tick)
        self.count = 0
        self.get_logger().info('minimal_node started')

    def tick(self):
        msg = Float64MultiArray()
        msg.data = [0.1*self.count,-0.2,0.3]
        self.pub.publish(msg)
        self.get_logger().info(f"published:{msg.data}")
        self.count += 1

def main(args=None):
    rclpy.init(args=args)
    node = MinimalNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ =='__main__':
    main()

