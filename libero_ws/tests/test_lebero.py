import libero
from libero.libero import benchmark
from libero.libero.envs import OffScreenRenderEnv

# 拿一个任务环境测试
benchmark_dict = benchmark.get_benchmark_dict()
task_suite_name = "libero_goal" 
task_suite = benchmark_dict[task_suite_name]()
task_id = 0
task = task_suite.get_task(task_id)

env_args = {
    "bddl_file_name": task_suite.get_task_bddl_file_path(task_id),
    "camera_heights": 256,
    "camera_widths": 256,
}
env = OffScreenRenderEnv(**env_args)
try:
    obs = env.reset()

    # 渲染出一帧图像
    img = obs["agentview_image"]
    print("图像形状:", img.shape) # 应该是 (256, 256, 3)
finally:
    env.close()
