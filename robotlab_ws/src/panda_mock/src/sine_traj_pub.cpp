#include <rclcpp/rclcpp.hpp>
#include <trajectory_msgs/msg/joint_trajectory.hpp>// 轨迹消息类型（包含一串点）
#include <control_msgs/action/follow_joint_trajectory.hpp> // 控制器专用的 Action 接口
#include <rclcpp_action/rclcpp_action.hpp> // ROS 2 Action 核心库
#include <chrono>
#include <cmath>

using namespace std::chrono_literals;// 允许直接写 500ms, 1s
using Follow = control_msgs::action::FollowJointTrajectory;// 给长类名起个短别名

class SineTrajPub :public rclcpp::Node{
public:
    SineTrajPub():Node("sine_traj_pub"){
        // 1. 创建 Action 客户端
        // 连接到 /joint_trajectory_controller 提供的 follow_joint_trajectory 服务
        action_client_ = rclcpp_action::create_client<Follow>(
            this,"/joint_trajectory_controller/follow_joint_trajectory");
        // 2. 初始化 7 个关节的名字（必须和 URDF 里的名字一字不差）
    //     joints_ = {"panda_joint1","panda_joint2","panda_joint3",
    // "panda_joint4","panda_joint5","panda_joint6","panda_joint7"};
        joints_ = {"panda_joint1"};
        // 3. 创建一个周期触发一次的定时器，回调函数是 send_goal()
        timer_ =create_wall_timer(5000ms,[this]{send_goal();});
    }
private:
    void send_goal(){
        if(!action_client_->wait_for_action_server(1s)){
            RCLCPP_WARN(get_logger(),"action server not available");
            return;
        }
        auto in = std::chrono::system_clock::now();
        std::time_t now_time = std::chrono::system_clock::to_time_t(in);
        RCLCPP_INFO(get_logger(), "Triggered at: %s", std::ctime(&now_time));
        Follow::Goal goal;
        goal.trajectory.joint_names = joints_;

        int num_points = 30;
        double start_rad = -2.89;
        double end_rad = 2.89;
        double totol_time = 3.0;
        auto t0 =now();
        goal.trajectory.header.stamp = t0;
        for (int i=0;i<num_points;i++){
            trajectory_msgs::msg::JointTrajectoryPoint p;
            double t = (totol_time/ (num_points -1))*i;
            double ratio = static_cast<double>(i) / (num_points - 1);
            //线性插值
            double current_q = start_rad + (end_rad - start_rad) * ratio;
            for (size_t j =0; j < joints_.size();++j){
                p.positions.push_back(current_q);
            }
            p.time_from_start = rclcpp::Duration::from_seconds(t);
            goal.trajectory.points.push_back(p);
        }
        auto opt = rclcpp_action::Client<Follow>::SendGoalOptions();
        //异步发送
        action_client_->async_send_goal(goal,opt);
        RCLCPP_INFO(get_logger(),"goal sent, %zu points",
        goal.trajectory.points.size());
    }
    rclcpp_action::Client<Follow>::SharedPtr action_client_;
    std::vector<std::string> joints_;
    rclcpp::TimerBase::SharedPtr timer_;
};
int main(int argc,char** argv){
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<SineTrajPub>());
    rclcpp::shutdown();
    }