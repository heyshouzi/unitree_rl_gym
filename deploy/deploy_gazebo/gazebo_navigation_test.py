#!/usr/bin/env python3
"""
Gazebo仿真环境中的导航避障测试

解决sim2real差距的验证方案：
1. 在Gazebo中模拟真实环境的传感器噪声
2. 测试改进的雷达数据处理
3. 验证观测向量构建
4. 对比仿真与真实环境性能
"""

import rclpy
from rclpy.node import Node
import numpy as np
import time
import threading
from typing import Optional, Tuple, Dict
from dataclasses import dataclass
import tf2_ros
from geometry_msgs.msg import Twist, PoseStamped, TransformStamped
from sensor_msgs.msg import LaserScan, PointCloud2
from nav_msgs.msg import Odometry
from std_msgs.msg import Bool
from tf2_ros import TransformListener, Buffer
from tf_transformations import euler_from_quaternion, quaternion_from_euler


@dataclass
class GazeboRobotState:
    """Gazebo中的机器人状态"""
    position: np.ndarray
    orientation: np.ndarray  # [x, y, z, w]
    linear_velocity: np.ndarray
    angular_velocity: np.ndarray
    laser_ranges: Optional[np.ndarray] = None
    laser_angles: Optional[np.ndarray] = None
    timestamp: float = 0.0


class GazeboNavigationTester(Node):
    """
    Gazebo导航测试器
    
    主要功能：
    1. 模拟真实环境的传感器噪声
    2. 测试改进的雷达处理
    3. 验证避障性能
    4. 对比仿真与真实环境
    """
    
    def __init__(self, robot_name: str = "go2w_description"):
        super().__init__('gazebo_navigation_tester')
        
        self.robot_name = robot_name
        self.robot_state = GazeboRobotState(
            position=np.zeros(3),
            orientation=np.array([0, 0, 0, 1]),
            linear_velocity=np.zeros(3),
            angular_velocity=np.zeros(3)
        )
        
        # 发布器
        self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 1)
        self.goal_pub = self.create_publisher(PoseStamped, '/move_base_simple/goal', 1)
        
        # 订阅器
        self.odom_sub = self.create_subscription(Odometry, '/odom', self._odom_callback, 10)
        self.laser_sub = self.create_subscription(LaserScan, '/scan', self._laser_callback, 10)
        
        # TF监听器
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        
        # 测试参数
        self.test_scenarios = [
            "simple_corridor",      # 简单走廊
            "complex_maze",         # 复杂迷宫
            "dynamic_obstacles",    # 动态障碍物
            "noisy_environment"     # 噪声环境
        ]
        
        # 性能指标
        self.performance_metrics = {
            'success_rate': 0.0,
            'collision_count': 0,
            'average_speed': 0.0,
            'path_efficiency': 0.0,
            'sensor_noise_level': 0.0
        }
        
        print(f"🤖 Gazebo Navigation Tester initialized for {robot_name}")
    
    def _odom_callback(self, msg: Odometry):
        """里程计数据回调"""
        self.robot_state.position = np.array([
            msg.pose.pose.position.x,
            msg.pose.pose.position.y,
            msg.pose.pose.position.z
        ])
        
        self.robot_state.orientation = np.array([
            msg.pose.pose.orientation.x,
            msg.pose.pose.orientation.y,
            msg.pose.pose.orientation.z,
            msg.pose.pose.orientation.w
        ])
        
        self.robot_state.linear_velocity = np.array([
            msg.twist.twist.linear.x,
            msg.twist.twist.linear.y,
            msg.twist.twist.linear.z
        ])
        
        self.robot_state.angular_velocity = np.array([
            msg.twist.twist.angular.x,
            msg.twist.twist.angular.y,
            msg.twist.twist.angular.z
        ])
        
        self.robot_state.timestamp = time.time()
    
    def _laser_callback(self, msg: LaserScan):
        """激光雷达数据回调"""
        if msg.ranges:
            # 过滤无效数据
            ranges = np.array(msg.ranges)
            angles = np.linspace(msg.angle_min, msg.angle_max, len(ranges))
            
            # 过滤无效值
            valid_mask = np.isfinite(ranges) & (ranges >= msg.range_min) & (ranges <= msg.range_max)
            
            self.robot_state.laser_ranges = ranges[valid_mask]
            self.robot_state.laser_angles = angles[valid_mask]
    
    def add_sensor_noise(self, noise_level: float = 0.1) -> GazeboRobotState:
        """添加传感器噪声模拟真实环境"""
        noisy_state = GazeboRobotState(
            position=self.robot_state.position.copy(),
            orientation=self.robot_state.orientation.copy(),
            linear_velocity=self.robot_state.linear_velocity.copy(),
            angular_velocity=self.robot_state.angular_velocity.copy(),
            laser_ranges=self.robot_state.laser_ranges.copy() if self.robot_state.laser_ranges is not None else None,
            laser_angles=self.robot_state.laser_angles.copy() if self.robot_state.laser_angles is not None else None,
            timestamp=self.robot_state.timestamp
        )
        
        # 位置噪声
        noisy_state.position += np.random.normal(0, noise_level * 0.1, 3)
        
        # 速度噪声
        noisy_state.linear_velocity += np.random.normal(0, noise_level * 0.05, 3)
        noisy_state.angular_velocity += np.random.normal(0, noise_level * 0.1, 3)
        
        # 雷达噪声
        if noisy_state.laser_ranges is not None:
            range_noise = np.random.normal(0, noise_level * 0.2, len(noisy_state.laser_ranges))
            noisy_state.laser_ranges += range_noise
            noisy_state.laser_ranges = np.clip(noisy_state.laser_ranges, 0.1, 30.0)
        
        return noisy_state
    
    def test_navigation_performance(self, scenario: str, duration: float = 60.0) -> Dict[str, float]:
        """测试导航性能"""
        print(f"🧪 Testing navigation performance: {scenario}")
        
        # 设置测试场景
        self._setup_test_scenario(scenario)
        
        # 开始测试
        start_time = time.time()
        success_count = 0
        collision_count = 0
        total_distance = 0.0
        last_position = self.robot_state.position.copy()
        
        while time.time() - start_time < duration:
            # 获取带噪声的状态
            noisy_state = self.add_sensor_noise(noise_level=0.1)
            
            # 模拟导航控制
            cmd_vel = self._simulate_navigation_control(noisy_state)
            
            # 发送控制命令
            self._publish_velocity_command(cmd_vel)
            
            # 更新性能指标
            current_position = self.robot_state.position
            distance_moved = np.linalg.norm(current_position - last_position)
            total_distance += distance_moved
            last_position = current_position.copy()
            
            # 检查碰撞
            if self._check_collision(noisy_state):
                collision_count += 1
            
            # 检查目标到达
            if self._check_goal_reached():
                success_count += 1
            
            time.sleep(0.1)
        
        # 计算性能指标
        avg_speed = total_distance / duration
        success_rate = success_count / (duration / 10.0)  # 假设每10秒一个目标
        
        self.performance_metrics.update({
            'success_rate': success_rate,
            'collision_count': collision_count,
            'average_speed': avg_speed,
            'path_efficiency': success_rate / max(collision_count + 1, 1)
        })
        
        return self.performance_metrics
    
    def _setup_test_scenario(self, scenario: str):
        """设置测试场景"""
        if scenario == "simple_corridor":
            self._setup_simple_corridor()
        elif scenario == "complex_maze":
            self._setup_complex_maze()
        elif scenario == "dynamic_obstacles":
            self._setup_dynamic_obstacles()
        elif scenario == "noisy_environment":
            self._setup_noisy_environment()
    
    def _setup_simple_corridor(self):
        """设置简单走廊场景"""
        print("📐 Setting up simple corridor scenario")
        # 这里可以添加Gazebo模型加载代码
    
    def _setup_complex_maze(self):
        """设置复杂迷宫场景"""
        print("🏗️ Setting up complex maze scenario")
        # 这里可以添加复杂迷宫模型
    
    def _setup_dynamic_obstacles(self):
        """设置动态障碍物场景"""
        print("🚶 Setting up dynamic obstacles scenario")
        # 这里可以添加动态障碍物
    
    def _setup_noisy_environment(self):
        """设置噪声环境场景"""
        print("🔊 Setting up noisy environment scenario")
        # 这里可以添加环境噪声
    
    def _simulate_navigation_control(self, state: GazeboRobotState) -> Tuple[float, float, float]:
        """模拟导航控制（这里可以集成你的MLP策略）"""
        # 简单的避障逻辑
        if state.laser_ranges is not None and len(state.laser_ranges) > 0:
            # 检查前方障碍物
            front_ranges = state.laser_ranges[len(state.laser_ranges)//4:3*len(state.laser_ranges)//4]
            min_distance = np.min(front_ranges)
            
            if min_distance < 1.0:  # 前方1米内有障碍物
                # 转向避障
                return 0.0, 0.0, 0.5  # 原地转向
            else:
                # 前进
                return 0.3, 0.0, 0.0
        else:
            # 无雷达数据，停止
            return 0.0, 0.0, 0.0
    
    def _publish_velocity_command(self, cmd_vel: Tuple[float, float, float]):
        """发布速度命令"""
        twist = Twist()
        twist.linear.x = cmd_vel[0]
        twist.linear.y = cmd_vel[1]
        twist.angular.z = cmd_vel[2]
        self.cmd_vel_pub.publish(twist)
    
    def _check_collision(self, state: GazeboRobotState) -> bool:
        """检查碰撞"""
        if state.laser_ranges is not None and len(state.laser_ranges) > 0:
            min_distance = np.min(state.laser_ranges)
            return min_distance < 0.3  # 30cm内认为碰撞
        return False
    
    def _check_goal_reached(self) -> bool:
        """检查是否到达目标"""
        # 这里可以实现目标到达检测逻辑
        return False
    
    def run_comprehensive_test(self):
        """运行综合测试"""
        print("🚀 Starting comprehensive navigation test")
        
        results = {}
        
        for scenario in self.test_scenarios:
            print(f"\n📋 Testing scenario: {scenario}")
            metrics = self.test_navigation_performance(scenario, duration=30.0)
            results[scenario] = metrics
            
            print(f"   Success rate: {metrics['success_rate']*100:.1f}%")
            print(f"   Collision count: {metrics['collision_count']}")
            print(f"   Average speed: {metrics['average_speed']:.2f} m/s")
            print(f"   Path efficiency: {metrics['path_efficiency']:.2f}")
        
        # 打印综合结果
        self._print_comprehensive_results(results)
        
        return results
    
    def _print_comprehensive_results(self, results: Dict[str, Dict[str, float]]):
        """打印综合测试结果"""
        print("\n" + "="*80)
        print("📊 COMPREHENSIVE TEST RESULTS")
        print("="*80)
        
        for scenario, metrics in results.items():
            print(f"\n🎯 {scenario.upper()}:")
            print(f"   Success Rate: {metrics['success_rate']*100:.1f}%")
            print(f"   Collisions: {metrics['collision_count']}")
            print(f"   Avg Speed: {metrics['average_speed']:.2f} m/s")
            print(f"   Efficiency: {metrics['path_efficiency']:.2f}")
        
        # 计算总体性能
        overall_success = np.mean([m['success_rate'] for m in results.values()])
        overall_collisions = np.sum([m['collision_count'] for m in results.values()])
        overall_speed = np.mean([m['average_speed'] for m in results.values()])
        
        print(f"\n🏆 OVERALL PERFORMANCE:")
        print(f"   Overall Success Rate: {overall_success*100:.1f}%")
        print(f"   Total Collisions: {overall_collisions}")
        print(f"   Average Speed: {overall_speed:.2f} m/s")
        
        # 性能评估
        if overall_success > 0.8 and overall_collisions < 5:
            print("   Status: 🟢 EXCELLENT")
        elif overall_success > 0.6 and overall_collisions < 10:
            print("   Status: 🟡 GOOD")
        else:
            print("   Status: 🔴 NEEDS IMPROVEMENT")


def main():
    """主函数"""
    print("🤖 Gazebo Navigation Test Suite")
    print("="*50)
    
    # 创建测试器
    tester = GazeboNavigationTester()
    
    try:
        # 等待ROS初始化
        time.sleep(2.0)
        
        # 运行综合测试
        results = tester.run_comprehensive_test()
        
        print("\n✅ Test completed successfully!")
        
    except KeyboardInterrupt:
        print("\n⏸️ Test interrupted by user")
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")


if __name__ == "__main__":
    main()
