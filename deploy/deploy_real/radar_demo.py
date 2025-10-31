#!/usr/bin/env python3
"""
雷达扫描图演示脚本

用于演示雷达扫描图的可视化效果，使用模拟数据
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Circle
import time

class RadarDemo:
    def __init__(self):
        self.fig = None
        self.ax = None
        self.radar_points = None
        self.radar_lines = None
        self.animation = None
        self.max_range = 10.0
        
    def _setup_radar_plot(self):
        """设置雷达图"""
        self.fig, self.ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
        
        # 设置雷达图参数
        self.ax.set_ylim(0, self.max_range)
        self.ax.set_theta_zero_location('N')  # 0度指向北方（机器人正前方）
        self.ax.set_theta_direction(1)  # 逆时针方向
        self.ax.set_title('Go2 激光雷达扫描图演示 (0°=正前方, 逆时针)', fontsize=16, pad=20)
        
        # 绘制距离圆环
        for r in [2, 4, 6, 8, 10]:
            circle = Circle((0, 0), r, fill=False, color='gray', alpha=0.3, linewidth=0.5)
            self.ax.add_patch(circle)
        
        # 绘制角度线
        for angle in np.linspace(0, 2*np.pi, 8, endpoint=False):
            self.ax.plot([angle, angle], [0, self.max_range], 'gray', alpha=0.3, linewidth=0.5)
        
        # 初始化点云显示
        self.radar_points, = self.ax.plot([], [], 'ro', markersize=3, alpha=0.8, label='障碍物')
        self.radar_lines, = self.ax.plot([], [], 'b-', linewidth=1, alpha=0.6, label='扫描线')
        
        # 添加图例
        self.ax.legend(loc='upper right', bbox_to_anchor=(1.2, 1.0))
        
        # 设置网格
        self.ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
    
    def _generate_demo_data(self, frame):
        """生成演示数据"""
        # 模拟一些障碍物
        num_points = 50 + int(20 * np.sin(frame * 0.1))
        
        # 生成随机角度和距离
        angles = np.random.uniform(0, 2*np.pi, num_points)
        ranges = np.random.uniform(0.5, 9.5, num_points)
        
        # 添加一些固定的障碍物模式
        if frame % 100 < 50:
            # 前方障碍物
            front_angles = np.random.uniform(-0.3, 0.3, 5)
            front_ranges = np.random.uniform(2, 4, 5)
            angles = np.concatenate([angles, front_angles])
            ranges = np.concatenate([ranges, front_ranges])
        
        if frame % 80 < 40:
            # 左侧障碍物
            left_angles = np.random.uniform(np.pi/2 - 0.3, np.pi/2 + 0.3, 3)
            left_ranges = np.random.uniform(1.5, 3, 3)
            angles = np.concatenate([angles, left_angles])
            ranges = np.concatenate([ranges, left_ranges])
        
        if frame % 120 < 60:
            # 右侧障碍物
            right_angles = np.random.uniform(3*np.pi/2 - 0.3, 3*np.pi/2 + 0.3, 3)
            right_ranges = np.random.uniform(2.5, 4.5, 3)
            angles = np.concatenate([angles, right_angles])
            ranges = np.concatenate([ranges, right_ranges])
        
        return ranges, angles
    
    def _update_radar_plot(self, frame):
        """更新雷达图"""
        # 生成演示数据
        ranges, angles = self._generate_demo_data(frame)
        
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
            self.ax.set_title(f'Go2 激光雷达扫描图演示 (0°=正前方, 逆时针)\n点数: {len(ranges)} | 平均距离: {avg_dist:.1f}m | 范围: {min_dist:.1f}-{max_dist:.1f}m', 
                            fontsize=14, pad=20)
        
        return self.radar_points, self.radar_lines
    
    def run_demo(self, duration=30):
        """运行演示"""
        print("🎯 启动雷达扫描图演示...")
        print("📝 演示将显示模拟的激光雷达数据")
        print("📝 按Ctrl+C提前停止\n")
        
        self._setup_radar_plot()
        
        # 创建动画
        self.animation = animation.FuncAnimation(
            self.fig, 
            self._update_radar_plot, 
            interval=100,  # 10 FPS
            blit=False,
            cache_frame_data=False
        )
        
        # 显示图形
        plt.show()

def main():
    print("="*60)
    print("🎯 Go2激光雷达扫描图演示工具")
    print("="*60)
    
    demo = RadarDemo()
    
    try:
        demo.run_demo()
    except KeyboardInterrupt:
        print("\n⏸️  演示被用户中断")
    except Exception as e:
        print(f"❌ 演示过程中发生错误: {e}")
    finally:
        print("👋 演示完成")

if __name__ == "__main__":
    main()
