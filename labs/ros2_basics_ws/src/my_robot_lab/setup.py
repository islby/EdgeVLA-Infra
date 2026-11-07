from setuptools import find_packages, setup

package_name = 'my_robot_lab'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='robot',
    maintainer_email='isBoyuan.Liu@outlook.com',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
        'minimal_node = my_robot_lab.minimal_node:main',
        'minimal_sub_node = my_robot_lab.minimal_sub_node:main',
        'reset_server = my_robot_lab.reset_server:main',
        'reset_client = my_robot_lab.reset_client:main',
        'exp1_deadlock = my_robot_lab.exp1_deadlock:main',
        'exp3_multi_grouped = my_robot_lab.exp3_multi_grouped:main',
        'exp4_best_practice = my_robot_lab.exp4_best_practice:main',
        ],
    },
)
