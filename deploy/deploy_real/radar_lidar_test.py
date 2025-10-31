#!/usr/bin/env python3
"""
雷达扫描图激光雷达测试工具

专门用于测试Go2激光雷达传感器，使用雷达扫描图可视化点云信息
新增功能：
- 实时雷达扫描图显示
- 点云数据可视化
- 360度环境扫描图
- 距离和角度信息展示

使用方法：
python radar_lidar_test.py <网络接口> [--duration 秒数]

示例：
python radar_lidar_test.py enp4s0 --duration 30
"""

import numpy as np
import time
import struct
import sys
import os
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Circle
import threading
import queue

# 添加SDK路径
sdk_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'unitree_sdk2_python')
if sdk_path not in sys.path:
    sys.path.insert(0, sdk_path)

try:
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.idl.sensor_msgs.msg.dds_ import PointCloud2_
    SDK_AVAILABLE = True
except ImportError as e:
    print(f"❌ SDK导入失败: {e}")
    SDK_AVAILABLE = False
    sys.exit(1)


class RadarLidarTest:
    def __init__(self, network_interface: str = "enp4s0"):
        self.network_interface = network_interface
        self.lidar_data_count = 0
        self.valid_points_count = 0
        self.max_distance_count = 0
        
        # 数据队列用于线程间通信
        self.data_queue = queue.Queue(maxsize=10)
        
        # 雷达图相关属性
        self.fig = None
        self.ax = None
        self.radar_points = None
        self.radar_lines = None
        self.radar_circles = None
        self.animation = None
        
        # 数据存储
        self.current_ranges = np.array([])
        self.current_angles = np.array([])
        self.max_range = 10.0
        
        if not SDK_AVAILABLE:
            return
        
        # 初始化SDK
        print(f"🔧 初始化SDK，网络接口: {self.network_interface}")
        ChannelFactoryInitialize(0, self.network_interface)
        
        # 订阅激光雷达数据
        self.lidar_sub = ChannelSubscriber("rt/utlidar/cloud", PointCloud2_)
        self.lidar_sub.Init(self._lidar_handler, 10)
        print("✅ 激光雷达订阅器初始化完成")
    
    def _lidar_handler(self, msg: PointCloud2_):
        """激光雷达数据处理"""
        self.lidar_data_count += 1
        
        if len(msg.data) == 0:
            return
        
        try:
            # 基于fields的解包
            data_bytes = bytes(msg.data) if isinstance(msg.data, list) else msg.data
            point_step = msg.point_step
            num_points = len(data_bytes) // point_step
            
            if num_points == 0:
                return
            
            # 使用numpy结构化数组进行快速解析
            dtype = np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('intensity', '<f4')])
            
            # 确保数据长度匹配
            expected_size = num_points * point_step
            if len(data_bytes) >= expected_size:
                points = np.frombuffer(data_bytes[:expected_size], dtype=dtype, count=num_points)
                
                # 向量化计算距离和角度
                x_coords = points['x']
                y_coords = points['y']
                
                # 过滤有限值
                finite_mask = np.isfinite(x_coords) & np.isfinite(y_coords)
                
                if np.any(finite_mask):
                    x_filtered = x_coords[finite_mask]
                    y_filtered = y_coords[finite_mask]
                    
                    # 向量化计算距离和角度
                    ranges = np.sqrt(x_filtered**2 + y_filtered**2)
                    angles = np.arctan2(y_filtered, x_filtered)
                    
                    # 过滤有效距离范围
                    valid_mask = (ranges >= 0.1) & (ranges <= 10.0)
                    
                    if np.any(valid_mask):
                        ranges = ranges[valid_mask]
                        angles = angles[valid_mask]
                        
                        # 将数据放入队列用于可视化
                        if not self.data_queue.full():
                            self.data_queue.put((ranges, angles))
                        
                        self.valid_points_count += len(ranges)
                        
                        # 统计最大距离点数量
                        max_dist_points = np.sum(ranges >= 29.9)
                        self.max_distance_count += max_dist_points
                        
                        # 每1秒输出一次统计信息
                        current_time = time.time()
                        if not hasattr(self, '_last_output_time'):
                            self._last_output_time = 0
                        
                        if current_time - self._last_output_time >= 1.0:
                            print(f"📡 激光雷达数据 #{self.lidar_data_count}:")
                            print(f"   📊 有效点数: {len(ranges)}")
                            print(f"   📏 距离范围: {np.min(ranges):.2f}m - {np.max(ranges):.2f}m")
                            print(f"   📊 平均距离: {np.mean(ranges):.2f}m")
                            print(f"   🔍 最大距离点: {max_dist_points}/{len(ranges)} ({max_dist_points/len(ranges)*100:.1f}%)")
                            print("-" * 50)
                            
                            self._last_output_time = current_time
            
        except Exception as e:
            print(f"❌ 激光雷达数据处理错误: {e}")
    
    def _setup_radar_plot(self):
        """设置雷达图"""
        self.fig, self.ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
        
        # 设置雷达图参数
        self.ax.set_ylim(0, self.max_range)
        self.ax.set_theta_zero_location('N')  # 0度指向北方（机器人正前方）
        self.ax.set_theta_direction(1)  # 逆时针方向
        self.ax.set_title('Go2 激光雷达扫描图 (0°=正前方, 逆时针)', fontsize=16, pad=20)
        
        # 绘制距离圆环
        for r in [2, 4, 6, 8, 10]:
            circle = Circle((0, 0), r, fill=False, color='gray', alpha=0.3, linewidth=0.5)
            self.ax.add_patch(circle)
        
        # 绘制角度线
        for angle in np.linspace(0, 2*np.pi, 8, endpoint=False):
            self.ax.plot([angle, angle], [0, self.max_range], 'gray', alpha=0.3, linewidth=0.5)
        
        # 初始化点云显示
        self.radar_points, = self.ax.plot([], [], 'ro', markersize=2, alpha=0.7, label='障碍物')
        self.radar_lines, = self.ax.plot([], [], 'b-', linewidth=1, alpha=0.5, label='扫描线')
        
        # 添加图例
        self.ax.legend(loc='upper right', bbox_to_anchor=(1.2, 1.0))
        
        # 设置网格
        self.ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
    
    def _update_radar_plot(self, frame):
        """更新雷达图"""
        try:
            # 从队列获取最新数据
            if not self.data_queue.empty():
                ranges, angles = self.data_queue.get_nowait()
                
                # 更新当前数据
                self.current_ranges = ranges
                self.current_angles = angles
                
                # 转换角度为度数（matplotlib使用弧度）
                angles_deg = np.degrees(angles)
                
                # 绘制点云
                if len(ranges) > 0:
                    # 绘制障碍物点
                    self.radar_points.set_data(angles, ranges)
                    
                    # 绘制从中心到每个点的扫描线
                    if len(ranges) > 0:
                        line_angles = np.repeat(angles, 2)
                        line_ranges = np.column_stack([np.zeros_like(ranges), ranges]).flatten()
                        self.radar_lines.set_data(line_angles, line_ranges)
                    else:
                        self.radar_lines.set_data([], [])
                else:
                    self.radar_points.set_data([], [])
                    self.radar_lines.set_data([], [])
                
                # 更新标题显示统计信息
                if len(ranges) > 0:
                    avg_dist = np.mean(ranges)
                    max_dist = np.max(ranges)
                    min_dist = np.min(ranges)
                    self.ax.set_title(f'Go2 激光雷达扫描图\n点数: {len(ranges)} | 平均距离: {avg_dist:.1f}m | 范围: {min_dist:.1f}-{max_dist:.1f}m', 
                                    fontsize=14, pad=20)
        
        except queue.Empty:
            pass
        except Exception as e:
            print(f"❌ 雷达图更新错误: {e}")
        
        return self.radar_points, self.radar_lines
    
    def _start_radar_visualization(self):
        """启动雷达可视化"""
        print("🎯 启动雷达扫描图可视化...")
        self._setup_radar_plot()
        
        # 创建动画
        self.animation = animation.FuncAnimation(
            self.fig, 
            self._update_radar_plot, 
            interval=50,  # 20 FPS
            blit=False,
            cache_frame_data=False
        )
        
        # 显示图形
        plt.show(block=False)
    
    def run_test(self, duration: int = 20):
        """运行测试"""
        print(f"🔍 开始{duration}秒激光雷达测试...")
        print("📝 请在机器人周围放置障碍物测试检测效果")
        print("📝 按Ctrl+C提前停止\n")
        
        # 启动雷达可视化
        self._start_radar_visualization()
        
        start_time = time.time()
        
        try:
            while time.time() - start_time < duration:
                time.sleep(0.1)
        except KeyboardInterrupt:
            print("\n⏸️  测试被用户中断")
        
        # 输出统计结果
        print("\n" + "="*60)
        print("📊 测试统计结果")
        print("="*60)
        print(f"📡 激光雷达数据包数量: {self.lidar_data_count}")
        print(f"📊 有效点总数: {self.valid_points_count}")
        print(f"🔍 最大距离点总数: {self.max_distance_count}")
        
        if self.valid_points_count > 0:
            max_distance_ratio = self.max_distance_count / self.valid_points_count
            print(f"📈 最大距离点比例: {max_distance_ratio*100:.1f}%")
            
            if max_distance_ratio > 0.8:
                print("⚠️  警告: 超过80%的点都是最大距离!")
                print("🔍 可能的问题:")
                print("   1. 激光雷达传感器故障")
                print("   2. 传感器未正确安装")
                print("   3. 传感器配置问题")
                print("   4. 环境中确实没有障碍物")
            else:
                print("✅ 激光雷达工作正常")
        else:
            print("❌ 没有收到有效的激光雷达数据")
            print("🔍 可能的问题:")
            print("   1. 激光雷达传感器未连接")
            print("   2. 传感器数据格式错误")
            print("   3. 网络连接问题")
        
        print("="*60)
        
        # 保持图形显示
        if self.fig is not None:
            print("📊 雷达扫描图将保持显示，关闭窗口退出")
            plt.show()


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="雷达扫描图激光雷达测试")
    parser.add_argument("network_interface", type=str, help="网络接口名称")
    parser.add_argument("--duration", type=int, default=20, help="测试持续时间(秒)")
    
    args = parser.parse_args()
    
    print("="*60)
    print("🎯 Go2激光雷达雷达扫描图测试工具")
    print("="*60)
    
    # 创建测试工具
    test = RadarLidarTest(args.network_interface)
    
    if not SDK_AVAILABLE:
        print("❌ SDK不可用，无法运行测试")
        return
    
    try:
        # 运行测试
        test.run_test(args.duration)
    except Exception as e:
        print(f"❌ 测试过程中发生错误: {e}")
    finally:
        print("👋 测试完成")


if __name__ == "__main__":
    main()
