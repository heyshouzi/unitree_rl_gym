#!/usr/bin/env python3
"""
改进的雷达数据处理模块 - Gazebo版本

专门用于Gazebo仿真环境中的雷达数据处理：
1. 模拟真实环境的雷达噪声
2. 改进的角度分箱算法
3. 数据质量监控
4. 与真实环境对比
"""

import rclpy
from rclpy.node import Node
import numpy as np
from sensor_msgs.msg import LaserScan
from typing import Optional, Tuple, Dict
from dataclasses import dataclass
import time


@dataclass
class LidarQualityMetrics:
    """雷达数据质量指标"""
    valid_points: int
    coverage_ratio: float
    noise_level: float
    data_freshness: float
    angle_resolution: float


class ImprovedLidarProcessor:
    """
    改进的雷达处理器 - Gazebo版本
    
    主要改进：
    1. 模拟真实环境噪声
    2. 改进的角度分箱
    3. 数据质量监控
    4. 与真实环境对比
    """
    
    def __init__(self, num_rays: int = 359, max_distance: float = 30.0):
        self.num_rays = num_rays
        self.max_distance = max_distance
        
        # 预计算目标角度
        self.target_angles = np.deg2rad(np.arange(num_rays))
        
        # 噪声参数（模拟真实环境）
        self.noise_params = {
            'range_noise_std': 0.05,      # 距离噪声标准差
            'angle_noise_std': 0.01,      # 角度噪声标准差
            'dropout_rate': 0.05,         # 数据丢失率
            'outlier_rate': 0.02          # 异常值率
        }
        
        # 质量阈值
        self.quality_thresholds = {
            'min_valid_points': 50,
            'max_noise_ratio': 0.3,
            'min_coverage': 0.6
        }
        
        # 数据历史
        self.range_history = []
        self.max_history_size = 20
        
        print(f"📡 ImprovedLidarProcessor initialized: {num_rays} rays, max_distance={max_distance}m")
    
    def process_laser_scan(self, laser_msg: LaserScan, add_noise: bool = True) -> Tuple[np.ndarray, LidarQualityMetrics]:
        """
        处理激光雷达数据
        
        Args:
            laser_msg: ROS LaserScan消息
            add_noise: 是否添加噪声模拟真实环境
        
        Returns:
            processed_ranges: 处理后的距离数组
            quality_metrics: 数据质量指标
        """
        # 1. 提取原始数据
        ranges = np.array(laser_msg.ranges)
        angles = np.linspace(laser_msg.angle_min, laser_msg.angle_max, len(ranges))
        
        # 2. 添加噪声（模拟真实环境）
        if add_noise:
            ranges, angles = self._add_realistic_noise(ranges, angles)
        
        # 3. 数据清理
        clean_ranges, clean_angles = self._clean_data(ranges, angles)
        
        # 4. 角度分箱
        processed_ranges = self._improved_angle_binning(clean_ranges, clean_angles)
        
        # 5. 数据平滑
        processed_ranges = self._smooth_data(processed_ranges)
        
        # 6. 计算质量指标
        quality_metrics = self._compute_quality_metrics(clean_ranges, clean_angles)
        
        # 7. 记录历史
        self._update_history(processed_ranges)
        
        return processed_ranges, quality_metrics
    
    def _add_realistic_noise(self, ranges: np.ndarray, angles: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """添加真实环境噪声"""
        noisy_ranges = ranges.copy()
        noisy_angles = angles.copy()
        
        # 1. 距离噪声
        range_noise = np.random.normal(0, self.noise_params['range_noise_std'], len(ranges))
        noisy_ranges += range_noise
        noisy_ranges = np.clip(noisy_ranges, 0.1, self.max_distance)
        
        # 2. 角度噪声
        angle_noise = np.random.normal(0, self.noise_params['angle_noise_std'], len(angles))
        noisy_angles += angle_noise
        
        # 3. 数据丢失
        dropout_mask = np.random.random(len(ranges)) < self.noise_params['dropout_rate']
        noisy_ranges[dropout_mask] = np.nan
        
        # 4. 异常值
        outlier_mask = np.random.random(len(ranges)) < self.noise_params['outlier_rate']
        noisy_ranges[outlier_mask] = np.random.uniform(0.05, 0.2, np.sum(outlier_mask))
        
        return noisy_ranges, noisy_angles
    
    def _clean_data(self, ranges: np.ndarray, angles: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """清理数据"""
        # 基本有效性检查
        valid_mask = np.isfinite(ranges) & np.isfinite(angles)
        ranges = ranges[valid_mask]
        angles = angles[valid_mask]
        
        # 距离范围过滤
        range_mask = (ranges >= 0.05) & (ranges <= self.max_distance)
        ranges = ranges[range_mask]
        angles = angles[range_mask]
        
        # 角度归一化
        angles = angles % (2 * np.pi)
        
        return ranges, angles
    
    def _improved_angle_binning(self, ranges: np.ndarray, angles: np.ndarray) -> np.ndarray:
        """改进的角度分箱算法"""
        output_ranges = np.full(self.num_rays, self.max_distance, dtype=np.float32)
        
        # 使用更大的角度容差（1.5度而不是0.5度）
        angle_tolerance = np.deg2rad(1.5)
        
        for i, target_angle in enumerate(self.target_angles):
            # 计算角度差异（处理环绕）
            angle_diff = np.abs(angles - target_angle)
            angle_diff = np.minimum(angle_diff, 2*np.pi - angle_diff)
            
            # 使用更大的角度容差
            mask = angle_diff < angle_tolerance
            
            if np.any(mask):
                valid_ranges = ranges[mask]
                if len(valid_ranges) > 0:
                    # 使用中位数而不是最小值（更抗噪声）
                    if len(valid_ranges) >= 3:
                        output_ranges[i] = np.median(valid_ranges)
                    else:
                        output_ranges[i] = np.min(valid_ranges)
        
        return output_ranges
    
    def _smooth_data(self, ranges: np.ndarray) -> np.ndarray:
        """数据平滑处理"""
        if len(ranges) < 3:
            return ranges
        
        # 使用3点移动平均
        smoothed = np.copy(ranges)
        for i in range(1, len(ranges) - 1):
            smoothed[i] = np.mean(ranges[i-1:i+2])
        
        return smoothed
    
    def _compute_quality_metrics(self, ranges: np.ndarray, angles: np.ndarray) -> LidarQualityMetrics:
        """计算数据质量指标"""
        valid_points = len(ranges)
        
        # 计算角度覆盖
        coverage_ratio = self._compute_angle_coverage(angles)
        
        # 计算噪声水平
        noise_level = self._estimate_noise_level(ranges)
        
        # 计算角度分辨率
        if len(angles) > 1:
            angle_resolution = np.mean(np.diff(np.sort(angles)))
        else:
            angle_resolution = 0.0
        
        return LidarQualityMetrics(
            valid_points=valid_points,
            coverage_ratio=coverage_ratio,
            noise_level=noise_level,
            data_freshness=time.time(),
            angle_resolution=angle_resolution
        )
    
    def _compute_angle_coverage(self, angles: np.ndarray) -> float:
        """计算角度覆盖比例"""
        if len(angles) == 0:
            return 0.0
        
        # 将360度分成36个扇形（每10度一个）
        num_sectors = 36
        sector_size = 2 * np.pi / num_sectors
        
        covered_sectors = set()
        for angle in angles:
            sector = int(angle / sector_size) % num_sectors
            covered_sectors.add(sector)
        
        return len(covered_sectors) / num_sectors
    
    def _estimate_noise_level(self, ranges: np.ndarray) -> float:
        """估计噪声水平"""
        if len(ranges) < 3:
            return 0.0
        
        # 计算相邻点的距离差异
        sorted_indices = np.argsort(ranges)
        sorted_ranges = ranges[sorted_indices]
        
        # 计算一阶差分
        diffs = np.abs(np.diff(sorted_ranges))
        
        # 噪声水平 = 大差异的比例
        noise_threshold = np.percentile(diffs, 90)
        noise_ratio = np.sum(diffs > noise_threshold) / len(diffs)
        
        return min(noise_ratio, 1.0)
    
    def _update_history(self, ranges: np.ndarray):
        """更新数据历史"""
        self.range_history.append(ranges.copy())
        if len(self.range_history) > self.max_history_size:
            self.range_history.pop(0)
    
    def get_quality_trend(self) -> Dict[str, float]:
        """获取质量趋势"""
        if len(self.range_history) < 5:
            return {}
        
        recent_ranges = self.range_history[-5:]
        older_ranges = self.range_history[-10:-5] if len(self.range_history) >= 10 else recent_ranges
        
        recent_mean = np.mean([np.mean(r) for r in recent_ranges])
        older_mean = np.mean([np.mean(r) for r in older_ranges])
        
        recent_std = np.mean([np.std(r) for r in recent_ranges])
        older_std = np.mean([np.std(r) for r in older_ranges])
        
        return {
            'mean_trend': recent_mean - older_mean,
            'std_trend': recent_std - older_std,
            'stability': 1.0 - abs(recent_std - older_std) / max(older_std, 1e-6)
        }
    
    def print_quality_report(self, metrics: LidarQualityMetrics):
        """打印质量报告"""
        print(f"📊 Lidar Quality Report:")
        print(f"   Valid points: {metrics.valid_points}")
        print(f"   Coverage: {metrics.coverage_ratio*100:.1f}%")
        print(f"   Noise level: {metrics.noise_level*100:.1f}%")
        print(f"   Angle resolution: {np.degrees(metrics.angle_resolution):.2f}°")
        
        # 质量评估
        if metrics.coverage_ratio > 0.8 and metrics.noise_level < 0.2:
            print("   Status: 🟢 Excellent")
        elif metrics.coverage_ratio > 0.6 and metrics.noise_level < 0.4:
            print("   Status: 🟡 Good")
        else:
            print("   Status: 🔴 Poor")
    
    def compare_with_real_world(self, real_world_metrics: LidarQualityMetrics) -> Dict[str, float]:
        """与真实环境对比"""
        comparison = {
            'coverage_ratio_diff': self.quality_metrics.coverage_ratio - real_world_metrics.coverage_ratio,
            'noise_level_diff': self.quality_metrics.noise_level - real_world_metrics.noise_level,
            'valid_points_ratio': self.quality_metrics.valid_points / max(real_world_metrics.valid_points, 1)
        }
        
        return comparison


class GazeboLidarSimulator(Node):
    """
    Gazebo雷达模拟器
    
    模拟真实环境的雷达数据特征
    """
    
    def __init__(self):
        super().__init__('gazebo_lidar_simulator')
        
        self.lidar_processor = ImprovedLidarProcessor()
        self.quality_metrics = None
        
        # 订阅激光雷达数据
        self.laser_sub = self.create_subscription(LaserScan, '/scan', self._laser_callback, 10)
        
        print("🎯 Gazebo Lidar Simulator initialized")
    
    def _laser_callback(self, msg: LaserScan):
        """激光雷达数据回调"""
        # 处理激光雷达数据
        processed_ranges, quality_metrics = self.lidar_processor.process_laser_scan(msg, add_noise=True)
        
        # 更新质量指标
        self.quality_metrics = quality_metrics
        
        # 打印质量报告
        if time.time() % 2.0 < 0.1:  # 每2秒打印一次
            self.lidar_processor.print_quality_report(quality_metrics)
    
    def get_processed_lidar_data(self) -> Optional[np.ndarray]:
        """获取处理后的雷达数据"""
        if hasattr(self.lidar_processor, 'range_history') and self.lidar_processor.range_history:
            return self.lidar_processor.range_history[-1]
        return None
    
    def get_quality_metrics(self) -> Optional[LidarQualityMetrics]:
        """获取质量指标"""
        return self.quality_metrics


def test_improved_lidar_processing():
    """测试改进的雷达处理"""
    print("🧪 Testing Improved Lidar Processing in Gazebo")
    
    # 初始化ROS2节点
    rclpy.init()
    
    # 创建雷达模拟器
    lidar_simulator = GazeboLidarSimulator()
    
    print("⏳ Waiting for laser scan data...")
    print("   Make sure Gazebo is running with a robot that has a laser scanner")
    print("   Press Ctrl+C to stop")
    
    try:
        rclpy.spin(lidar_simulator)
    except KeyboardInterrupt:
        print("\n⏸️ Test interrupted by user")
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
    finally:
        lidar_simulator.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    test_improved_lidar_processing()
