import rclpy
from rclpy.node import Node
from example_interfaces.srv import Trigger  # 导入服务接口
import time
class ResetServer(Node):
    def __init__(self):
        super().__init__('reset_server')
        
        # 核心区别：创建 Service
        # 参数1：接口类型
        # 参数2：服务名称
        # 参数3：回调函数
        # “不需要告诉服务端任何具体数值，只需要让它执行一个特定动作并反馈结果”，那就无脑用 Trigger
        self.srv = self.create_service(Trigger, '/reset_odom', self.handle_reset)
        self.get_logger().info("Service /reset_odom is ready.")

    # 服务端的回调函数必须接收两个参数：request 和 response
    def handle_reset(self, request, response):
        self.get_logger().info("Received reset request!")
        
        # 模拟重置里程计的耗时操作（比如把坐标清零）
        # ...
        time.sleep(5)
        # 填写返回结果（必须返回 response 对象）
        response.success = True
        response.message = 'odometry reset successfully'
        return response

def main(args=None):
    rclpy.init(args=args)
    node = ResetServer()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()