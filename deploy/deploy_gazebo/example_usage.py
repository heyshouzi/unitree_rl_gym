#!/usr/bin/env python3
"""
Gazebo仿真验证使用示例

展示如何在ROS2 Humble环境中使用验证套件
"""

import rclpy
from rclpy.node import Node
import numpy as np
import time
from improved_lidar_processor import ImprovedLidarProcessor, GazeboLidarSimulator


class SimpleNavigationTest(Node):
    """简单的导航测试示例"""
    
    def __init__(self):
        super().__init__('simple_navigation_test')
        
        # 创建雷达处理器
        self.lidar_processor = ImprovedLidarProcessor()
        
        # 订阅雷达数据
        self.laser_sub = self.create_subscription(
            LaserScan, '/scan', self.laser_callback, 10
        )
        
        # 发布控制命令
        self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 1)
        
        # 测试参数
        self.test_duration = 30.0  # 30秒测试
        self.start_time = time.time()
        self.collision_count = 0
        self.success_count = 0
        
        print("🤖 Simple Navigation Test Started")
        print("⏳ Test duration: 30 seconds")
        print("📡 Waiting for laser scan data...")
    
    def laser_callback(self, msg):
        """雷达数据回调"""
        # 处理雷达数据
        processed_ranges, quality_metrics = self.lidar_processor.process_laser_scan(
            msg, add_noise=True
        )
        
        # 简单的避障逻辑
        cmd_vel = self.simple_obstacle_avoidance(processed_ranges)
        
        # 发布控制命令
        self.publish_velocity_command(cmd_vel)
        
        # 检查碰撞
        if self.check_collision(processed_ranges):
            self.collision_count += 1
            print(f"⚠️  Collision detected! Total: {self.collision_count}")
        
        # 打印质量报告（每2秒一次）
        if time.time() % 2.0 < 0.1:
            self.lidar_processor.print_quality_report(quality_metrics)
        
        # 检查测试是否完成
        if time.time() - self.start_time > self.test_duration:
            self.print_test_results()
            self.destroy_node()
            rclpy.shutdown()
    
    def simple_obstacle_avoidance(self, lidar_ranges):
        """简单的避障算法"""
        if lidar_ranges is None or len(lidar_ranges) == 0:
            return 0.0, 0.0, 0.0
        
        # 检查前方障碍物
        front_ranges = lidar_ranges[len(lidar_ranges)//4:3*len(lidar_ranges)//4]
        min_distance = np.min(front_ranges)
        
        if min_distance < 1.0:  # 前方1米内有障碍物
            # 转向避障
            return 0.0, 0.0, 0.5
        else:
            # 前进
            return 0.3, 0.0, 0.0
    
    def publish_velocity_command(self, cmd_vel):
        """发布速度命令"""
        from geometry_msgs.msg import Twist
        
        twist = Twist()
        twist.linear.x = cmd_vel[0]
        twist.linear.y = cmd_vel[1]
        twist.angular.z = cmd_vel[2]
        self.cmd_vel_pub.publish(twist)
    
    def check_collision(self, lidar_ranges):
        """检查碰撞"""
        if lidar_ranges is None or len(lidar_ranges) == 0:
            return False
        
        min_distance = np.min(lidar_ranges)
        return min_distance < 0.3  # 30cm内认为碰撞
    
    def print_test_results(self):
        """打印测试结果"""
        print("\n" + "="*60)
        print("📊 TEST RESULTS")
        print("="*60)
        print(f"Test duration: {self.test_duration:.1f} seconds")
        print(f"Collision count: {self.collision_count}")
        print(f"Success rate: {self.success_count/self.test_duration*100:.1f}%")
        
        # 性能评估
        if self.collision_count < 5:
            print("Status: 🟢 GOOD - Ready for real-world testing")
        elif self.collision_count < 10:
            print("Status: 🟡 FAIR - Minor improvements needed")
        else:
            print("Status: 🔴 POOR - Significant improvements needed")
        print("="*60)


def main():
    """主函数"""
    print("🤖 Gazebo Navigation Test Example")
    print("="*50)
    print("This example demonstrates basic navigation testing in Gazebo")
    print("Make sure Gazebo is running with a robot that has a laser scanner")
    print("="*50)
    
    # 初始化ROS2
    rclpy.init()
    
    try:
        # 创建测试节点
        test_node = SimpleNavigationTest()
        
        # 运行测试
        rclpy.spin(test_node)
        
    except KeyboardInterrupt:
        print("\n⏸️ Test interrupted by user")
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
    finally:
        if 'test_node' in locals():
            test_node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
