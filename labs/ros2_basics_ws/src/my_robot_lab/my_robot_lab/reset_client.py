import rclpy
from rclpy.node import Node
from example_interfaces.srv import Trigger

class ResetClient(Node):
    def __init__(self):
        super().__init__('reset_client')
        # 创建 Client
        self.cli = self.create_client(Trigger, '/reset_odom')
        
        # 等待服务端上线（非常重要！）
        while not self.cli.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('waiting for service /reset_odom...')
            
        self.req = Trigger.Request()

    def send_request(self):
        # 发起异步请求
        self.future = self.cli.call_async(self.req)
        # 等待结果
        rclpy.spin_until_future_complete(self, self.future)
        return self.future.result()

def main(args=None):
    rclpy.init(args=args)
    client = ResetClient()
    
    # 发送请求并拿到 response
    response = client.send_request()
    client.get_logger().info(f"Result: success={response.success}, message={response.message}")
    
    client.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()