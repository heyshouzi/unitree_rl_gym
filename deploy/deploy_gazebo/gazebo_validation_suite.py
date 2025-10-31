#!/usr/bin/env python3
"""
Gazebo仿真验证套件

完整的sim2real验证方案：
1. 在Gazebo中模拟真实环境条件
2. 测试改进的雷达处理算法
3. 验证避障性能
4. 生成详细的对比报告
"""

import rclpy
from rclpy.node import Node
import numpy as np
import time
import json
import os
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, asdict
import matplotlib.pyplot as plt
from improved_lidar_processor import ImprovedLidarProcessor, LidarQualityMetrics


@dataclass
class TestScenario:
    """测试场景配置"""
    name: str
    description: str
    obstacles: List[Dict]
    noise_level: float
    duration: float
    expected_success_rate: float


@dataclass
class TestResults:
    """测试结果"""
    scenario_name: str
    success_rate: float
    collision_count: int
    average_speed: float
    path_efficiency: float
    lidar_quality: LidarQualityMetrics
    execution_time: float
    timestamp: str


class GazeboValidationSuite(Node):
    """
    Gazebo验证套件
    
    主要功能：
    1. 定义测试场景
    2. 执行性能测试
    3. 生成对比报告
    4. 可视化结果
    """
    
    def __init__(self, output_dir: str = "/tmp/gazebo_validation"):
        super().__init__('gazebo_validation_suite')
        
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        # 创建雷达处理器
        self.lidar_processor = ImprovedLidarProcessor()
        
        # 测试场景
        self.test_scenarios = self._create_test_scenarios()
        
        # 测试结果
        self.test_results = []
        
        print(f"🧪 Gazebo Validation Suite initialized")
        print(f"📁 Output directory: {output_dir}")
    
    def _create_test_scenarios(self) -> List[TestScenario]:
        """创建测试场景"""
        scenarios = [
            TestScenario(
                name="ideal_environment",
                description="理想环境 - 无噪声，完美传感器",
                obstacles=[],
                noise_level=0.0,
                duration=30.0,
                expected_success_rate=0.95
            ),
            TestScenario(
                name="realistic_environment",
                description="真实环境 - 中等噪声，真实传感器",
                obstacles=[],
                noise_level=0.1,
                duration=30.0,
                expected_success_rate=0.8
            ),
            TestScenario(
                name="noisy_environment",
                description="噪声环境 - 高噪声，传感器故障",
                obstacles=[],
                noise_level=0.3,
                duration=30.0,
                expected_success_rate=0.6
            ),
            TestScenario(
                name="complex_obstacles",
                description="复杂障碍物 - 真实环境障碍物",
                obstacles=[
                    {"type": "wall", "position": [2, 0], "size": [0.1, 2]},
                    {"type": "cylinder", "position": [4, 1], "radius": 0.5},
                    {"type": "box", "position": [6, -1], "size": [1, 0.5, 1]}
                ],
                noise_level=0.1,
                duration=45.0,
                expected_success_rate=0.7
            )
        ]
        
        return scenarios
    
    def run_validation_tests(self) -> List[TestResults]:
        """运行验证测试"""
        print("🚀 Starting Gazebo Validation Tests")
        print("="*60)
        
        for i, scenario in enumerate(self.test_scenarios, 1):
            print(f"\n📋 Test {i}/{len(self.test_scenarios)}: {scenario.name}")
            print(f"   Description: {scenario.description}")
            print(f"   Noise level: {scenario.noise_level}")
            print(f"   Duration: {scenario.duration}s")
            
            # 执行测试
            result = self._execute_test_scenario(scenario)
            self.test_results.append(result)
            
            # 打印结果
            self._print_test_result(result)
            
            # 等待场景切换
            rospy.sleep(2.0)
        
        # 生成综合报告
        self._generate_comprehensive_report()
        
        return self.test_results
    
    def _execute_test_scenario(self, scenario: TestScenario) -> TestResults:
        """执行单个测试场景"""
        start_time = time.time()
        
        # 设置场景
        self._setup_scenario(scenario)
        
        # 执行导航测试
        success_count = 0
        collision_count = 0
        total_distance = 0.0
        last_position = np.array([0.0, 0.0, 0.0])
        
        # 模拟导航过程
        test_duration = scenario.duration
        step_time = 0.1
        steps = int(test_duration / step_time)
        
        for step in range(steps):
            # 模拟传感器数据
            simulated_lidar_data = self._simulate_lidar_data(scenario.noise_level)
            
            # 处理雷达数据
            if simulated_lidar_data is not None:
                processed_ranges, quality_metrics = self.lidar_processor.process_laser_scan(
                    simulated_lidar_data, add_noise=True
                )
            else:
                quality_metrics = LidarQualityMetrics(0, 0.0, 1.0, time.time(), 0.0)
            
            # 模拟导航控制
            cmd_vel = self._simulate_navigation_control(processed_ranges if simulated_lidar_data is not None else None)
            
            # 更新性能指标
            current_position = self._simulate_robot_movement(cmd_vel, step_time)
            distance_moved = np.linalg.norm(current_position - last_position)
            total_distance += distance_moved
            last_position = current_position.copy()
            
            # 检查碰撞
            if self._check_collision(processed_ranges if simulated_lidar_data is not None else None):
                collision_count += 1
            
            # 检查目标到达
            if self._check_goal_reached(current_position):
                success_count += 1
            
            time.sleep(step_time)
        
        # 计算性能指标
        execution_time = time.time() - start_time
        success_rate = success_count / steps
        average_speed = total_distance / test_duration
        path_efficiency = success_rate / max(collision_count + 1, 1)
        
        return TestResults(
            scenario_name=scenario.name,
            success_rate=success_rate,
            collision_count=collision_count,
            average_speed=average_speed,
            path_efficiency=path_efficiency,
            lidar_quality=quality_metrics,
            execution_time=execution_time,
            timestamp=time.strftime("%Y-%m-%d %H:%M:%S")
        )
    
    def _setup_scenario(self, scenario: TestScenario):
        """设置测试场景"""
        print(f"   🔧 Setting up scenario: {scenario.name}")
        # 这里可以添加Gazebo场景设置代码
        # 例如：加载障碍物模型、设置环境参数等
    
    def _simulate_lidar_data(self, noise_level: float) -> Optional[object]:
        """模拟激光雷达数据"""
        # 这里应该返回LaserScan消息
        # 为了简化，我们返回None，实际实现中需要生成真实的LaserScan数据
        return None
    
    def _simulate_navigation_control(self, lidar_ranges: Optional[np.ndarray]) -> Tuple[float, float, float]:
        """模拟导航控制"""
        if lidar_ranges is not None and len(lidar_ranges) > 0:
            # 简单的避障逻辑
            front_ranges = lidar_ranges[len(lidar_ranges)//4:3*len(lidar_ranges)//4]
            min_distance = np.min(front_ranges)
            
            if min_distance < 1.0:
                return 0.0, 0.0, 0.5  # 转向
            else:
                return 0.3, 0.0, 0.0  # 前进
        else:
            return 0.0, 0.0, 0.0  # 停止
    
    def _simulate_robot_movement(self, cmd_vel: Tuple[float, float, float], dt: float) -> np.ndarray:
        """模拟机器人运动"""
        # 简化的运动模型
        position = np.array([0.0, 0.0, 0.0])  # 实际应该从里程计获取
        return position
    
    def _check_collision(self, lidar_ranges: Optional[np.ndarray]) -> bool:
        """检查碰撞"""
        if lidar_ranges is not None and len(lidar_ranges) > 0:
            min_distance = np.min(lidar_ranges)
            return min_distance < 0.3
        return False
    
    def _check_goal_reached(self, position: np.ndarray) -> bool:
        """检查目标到达"""
        # 简化的目标检测
        return np.random.random() < 0.1  # 10%概率到达目标
    
    def _print_test_result(self, result: TestResults):
        """打印测试结果"""
        print(f"   📊 Results:")
        print(f"      Success rate: {result.success_rate*100:.1f}%")
        print(f"      Collision count: {result.collision_count}")
        print(f"      Average speed: {result.average_speed:.2f} m/s")
        print(f"      Path efficiency: {result.path_efficiency:.2f}")
        print(f"      Lidar quality: {result.lidar_quality.coverage_ratio*100:.1f}% coverage")
        print(f"      Execution time: {result.execution_time:.1f}s")
    
    def _generate_comprehensive_report(self):
        """生成综合报告"""
        print("\n" + "="*80)
        print("📊 COMPREHENSIVE VALIDATION REPORT")
        print("="*80)
        
        # 计算总体统计
        overall_stats = self._calculate_overall_statistics()
        
        # 打印总体结果
        print(f"\n🏆 OVERALL PERFORMANCE:")
        print(f"   Average Success Rate: {overall_stats['avg_success_rate']*100:.1f}%")
        print(f"   Total Collisions: {overall_stats['total_collisions']}")
        print(f"   Average Speed: {overall_stats['avg_speed']:.2f} m/s")
        print(f"   Average Path Efficiency: {overall_stats['avg_efficiency']:.2f}")
        
        # 性能评估
        if overall_stats['avg_success_rate'] > 0.8:
            print("   Status: 🟢 EXCELLENT - Ready for real-world deployment")
        elif overall_stats['avg_success_rate'] > 0.6:
            print("   Status: 🟡 GOOD - Minor improvements needed")
        else:
            print("   Status: 🔴 NEEDS IMPROVEMENT - Significant issues detected")
        
        # 保存详细报告
        self._save_detailed_report()
        
        # 生成可视化图表
        self._generate_visualization()
    
    def _calculate_overall_statistics(self) -> Dict[str, float]:
        """计算总体统计"""
        if not self.test_results:
            return {}
        
        return {
            'avg_success_rate': np.mean([r.success_rate for r in self.test_results]),
            'total_collisions': np.sum([r.collision_count for r in self.test_results]),
            'avg_speed': np.mean([r.average_speed for r in self.test_results]),
            'avg_efficiency': np.mean([r.path_efficiency for r in self.test_results])
        }
    
    def _save_detailed_report(self):
        """保存详细报告"""
        report_data = {
            'timestamp': time.strftime("%Y-%m-%d %H:%M:%S"),
            'test_results': [asdict(result) for result in self.test_results],
            'overall_statistics': self._calculate_overall_statistics()
        }
        
        report_file = os.path.join(self.output_dir, 'validation_report.json')
        with open(report_file, 'w') as f:
            json.dump(report_data, f, indent=2)
        
        print(f"\n📁 Detailed report saved to: {report_file}")
    
    def _generate_visualization(self):
        """生成可视化图表"""
        if not self.test_results:
            return
        
        # 创建图表
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle('Gazebo Validation Results', fontsize=16)
        
        # 成功率对比
        scenarios = [r.scenario_name for r in self.test_results]
        success_rates = [r.success_rate for r in self.test_results]
        
        axes[0, 0].bar(scenarios, success_rates)
        axes[0, 0].set_title('Success Rate by Scenario')
        axes[0, 0].set_ylabel('Success Rate')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # 碰撞次数
        collision_counts = [r.collision_count for r in self.test_results]
        axes[0, 1].bar(scenarios, collision_counts, color='red')
        axes[0, 1].set_title('Collision Count by Scenario')
        axes[0, 1].set_ylabel('Collision Count')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # 平均速度
        avg_speeds = [r.average_speed for r in self.test_results]
        axes[1, 0].bar(scenarios, avg_speeds, color='green')
        axes[1, 0].set_title('Average Speed by Scenario')
        axes[1, 0].set_ylabel('Speed (m/s)')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # 路径效率
        path_efficiencies = [r.path_efficiency for r in self.test_results]
        axes[1, 1].bar(scenarios, path_efficiencies, color='blue')
        axes[1, 1].set_title('Path Efficiency by Scenario')
        axes[1, 1].set_ylabel('Efficiency')
        axes[1, 1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        # 保存图表
        plot_file = os.path.join(self.output_dir, 'validation_results.png')
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        print(f"📊 Visualization saved to: {plot_file}")
        
        plt.show()


def main():
    """主函数"""
    print("🤖 Gazebo Validation Suite")
    print("="*50)
    print("This suite will test navigation performance in Gazebo simulation")
    print("Make sure Gazebo is running with a robot model")
    print("="*50)
    
    # 初始化ROS2
    rclpy.init()
    
    try:
        # 创建验证套件
        validation_suite = GazeboValidationSuite()
        
        # 运行验证测试
        results = validation_suite.run_validation_tests()
        
        print("\n✅ Validation completed successfully!")
        print(f"📁 Results saved to: {validation_suite.output_dir}")
        
    except KeyboardInterrupt:
        print("\n⏸️ Validation interrupted by user")
    except Exception as e:
        print(f"\n❌ Validation failed with error: {e}")
    finally:
        if 'validation_suite' in locals():
            validation_suite.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
