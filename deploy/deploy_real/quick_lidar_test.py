#!/usr/bin/env python3
"""
快速激光雷达测试工具 - 增强版（仅使用Livox LiDAR）

专门用于测试Go2激光雷达传感器是否正常工作
新增功能：
- 智能噪声处理和滤波
- 自适应角度映射算法
- 实时噪声水平监控
- 时间序列数据平滑
- 异常值检测和移除
- 可视化在子线程中运行

使用方法：
python quick_lidar_test.py [--duration 秒数] [--livox-topic 话题名]

示例：
python quick_lidar_test.py --duration 30
python quick_lidar_test.py --livox-topic /livox/lidar --duration 60
"""

import numpy as np
import time
import struct
import sys
import os
# 在导入pyplot之前设置matplotlib后端，支持多线程
import matplotlib
matplotlib.use('TkAgg')  # 使用TkAgg后端，支持多线程
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Circle
import threading
import queue

# 可选ROS支持（用于订阅 Livox LiDAR: /livox/lidar）
try:
    import rospy
    from sensor_msgs.msg import PointCloud2 as RosPointCloud2
    ROS_AVAILABLE = True
except Exception:
    ROS_AVAILABLE = False
    # 不打印警告，ROS是可选的，如果用户需要使用Livox会自动尝试

# 添加SDK路径
sdk_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'unitree_sdk2_python')
if sdk_path not in sys.path:
    sys.path.insert(0, sdk_path)

try:
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.idl.sensor_msgs.msg.dds_ import PointCloud2_
    SDK_AVAILABLE = True
except ImportError as e:
    print(f"⚠️  SDK导入失败: {e}")
    SDK_AVAILABLE = False


class QuickLidarTest:
    def __init__(self, network_interface: str = "enp4s0", use_livox: bool = True, livox_topic: str = "/livox/lidar"):
        self.network_interface = network_interface
        self.use_livox = use_livox
        self.livox_topic = livox_topic
        self.lidar_data_count = 0
        self.valid_points_count = 0
        self.max_distance_count = 0
        
        # 噪声处理相关属性
        self.noise_history = []
        self.temporal_filters = {}  # 存储每个角度的历史数据
        self.noise_threshold = 0.3  # 噪声阈值
        self.filter_window_size = 5  # 时间滤波窗口大小
        self.alpha = 0.3  # 指数平滑参数
        
        # 雷达图相关属性
        self.fig = None
        self.ax = None
        self.radar_points = None
        self.radar_lines = None
        self.animation = None
        self.data_queue = queue.Queue(maxsize=10)
        self.current_ranges = np.array([])
        self.current_angles = np.array([])
        self.max_range = 5.0  # 从 10.0 改为 5.0
        self.raw_points_total = 0
        self.vis_thread = None
        self.vis_running = False
        
        # 初始化数据源：只使用 Livox LiDAR
        if self.use_livox:
            if not ROS_AVAILABLE:
                raise RuntimeError(f"错误: use_livox=True，但 ROS 不可用（未安装 rospy）。请安装ROS和rospy以使用Livox雷达。")
            try:
                if not rospy.core.is_initialized():
                    rospy.init_node("quick_lidar_test", anonymous=True, disable_signals=True)
                self.ros_lidar_sub = rospy.Subscriber(self.livox_topic, RosPointCloud2, self._ros_lidar_handler, queue_size=1)
                print(f"✅ 已订阅 Livox LiDAR 话题: {self.livox_topic}")
                self._ros_spin_thread = threading.Thread(target=rospy.spin, daemon=True)
                self._ros_spin_thread.start()
                return
            except Exception as e:
                raise RuntimeError(f"错误: 订阅 Livox LiDAR 失败: {e}。请检查ROS节点是否运行，话题 {self.livox_topic} 是否存在。")
        else:
            raise RuntimeError("错误: 必须使用 Livox LiDAR。请使用 --use-livox 参数启动。")
    
    def _unitree_lidar_handler(self, msg: 'PointCloud2_'):
        """激光雷达数据处理 - 优化版本"""
        self.lidar_data_count += 1
        
        if len(msg.data) == 0:
            print("⚠️  收到空激光雷达数据")
            return
        
        try:
            # 基于fields的解包 - 更快的numpy解析
            data_bytes = bytes(msg.data) if isinstance(msg.data, list) else msg.data
            point_step = msg.point_step
            num_points = len(data_bytes) // point_step
            # 记录原始点数（未过滤）
            self.raw_points_total += num_points
            
            if num_points == 0:
                return
            
            # 使用numpy按偏移快速解析x,y（常见布局x,y,z,intensity）
            expected_size = num_points * point_step
            if len(data_bytes) >= expected_size and point_step >= 12:
                x_coords = np.frombuffer(data_bytes, dtype='<f4', count=num_points, offset=0)
                y_coords = np.frombuffer(data_bytes, dtype='<f4', count=num_points, offset=4)
                z_coords = np.frombuffer(data_bytes, dtype='<f4', count=num_points, offset=8)

                # 过滤有限值并过滤z轴>2m
                finite_mask = np.isfinite(x_coords) & np.isfinite(y_coords) & np.isfinite(z_coords)
                z_mask = z_coords <= 2.0
                finite_mask = finite_mask & z_mask

                if np.any(finite_mask):
                    x_f = x_coords[finite_mask]
                    y_f = y_coords[finite_mask]
                    z_f = z_coords[finite_mask]

                    # 体素下采样 0.1m（xy平面），每格保留最近点
                    x_ds, y_ds, z_ds = self._voxel_downsample_xy(x_f, y_f, z_f, voxel_size=0.1)

                    # 计算距离与角度
                    ranges = np.sqrt(x_ds * x_ds + y_ds * y_ds)
                    angles = np.arctan2(y_ds, x_ds)

                    # 过滤有效距离范围（只过滤太近的无效点，保留所有>=0.1的点）
                    valid_mask = ranges >= 0.1

                    if np.any(valid_mask):
                        ranges = ranges[valid_mask]
                        angles = angles[valid_mask]
                        
                        # 保存原始距离用于统计
                        ranges_original = ranges.copy()
                        
                        # 将超过最大可视化范围的点限制为最大范围（用于可视化显示）
                        ranges_visual = np.clip(ranges, 0, self.max_range)

                        # 将数据放入队列用于雷达图显示（使用限制后的距离）
                        if not self.data_queue.full():
                            self.data_queue.put((ranges_visual, angles))
                        
                        # 使用原始距离进行统计
                        ranges = ranges_original
                    else:
                        ranges = np.array([])
                        angles = np.array([])
                else:
                    ranges = np.array([])
                    angles = np.array([])
            else:
                # 回退到原始方法：先收集点，再体素下采样
                xs = []
                ys = []
                zs = []

                for i in range(num_points):
                    offset = i * point_step
                    if offset + 12 <= len(data_bytes):
                        x = struct.unpack('<f', data_bytes[offset:offset+4])[0]
                        y = struct.unpack('<f', data_bytes[offset+4:offset+8])[0]
                        z = struct.unpack('<f', data_bytes[offset+8:offset+12])[0]

                        if np.isfinite(x) and np.isfinite(y) and np.isfinite(z) and z <= 2.0:
                            xs.append(x)
                            ys.append(y)
                            zs.append(z)

                if xs:
                    x_ds, y_ds, z_ds = self._voxel_downsample_xy(np.array(xs), np.array(ys), np.array(zs), voxel_size=0.05)
                    ranges = np.sqrt(x_ds * x_ds + y_ds * y_ds)
                    angles = np.arctan2(y_ds, x_ds)
                    # 只过滤太近的无效点，保留所有>=0.1的点
                    valid_mask = ranges >= 0.1
                    ranges = ranges[valid_mask]
                    angles = angles[valid_mask]
                    
                    # 保存原始距离用于统计
                    if len(ranges) > 0:
                        ranges_original = ranges.copy()
                        # 将超过最大可视化范围的点限制为最大范围（用于可视化显示）
                        ranges_visual = np.clip(ranges, 0, self.max_range)
                        # 将数据放入队列用于雷达图显示
                        if not self.data_queue.full():
                            self.data_queue.put((ranges_visual, angles))
                        # 使用原始距离进行统计
                        ranges = ranges_original
                else:
                    ranges = np.array([])
                    angles = np.array([])
            
            if len(ranges) > 0 and len(angles) > 0:
                self.valid_points_count += len(ranges)
                ranges_array = np.array(ranges)
                
                # 统计最大距离点数量
                max_dist_points = np.sum(ranges_array >= self.max_range - 0.1)
                self.max_distance_count += max_dist_points
                
                # 每1秒输出一次8方向摘要
                current_time = time.time()
                if not hasattr(self, '_last_output_time'):
                    self._last_output_time = 0
                
                if current_time - self._last_output_time >= 1.0:
                    # 噪声诊断
                    noise_info = self._diagnose_noise_level(ranges, angles)
                    
                    print(f"📡 激光雷达数据 #{self.lidar_data_count}:")
                    print(f"   🧱 原始点数: {num_points}")
                    print(f"   📊 有效点数: {len(ranges)}")
                    print(f"   📏 距离范围: {np.min(ranges):.2f}m - {np.max(ranges):.2f}m")
                    print(f"   📊 平均距离: {np.mean(ranges):.2f}m")
                    print(f"   🔍 最大距离点: {max_dist_points}/{len(ranges)} ({max_dist_points/len(ranges)*100:.1f}%)")
                    
                    # 噪声水平显示
                    noise_emoji = "🔴" if noise_info['noise_level'] == 'high' else "🟡" if noise_info['noise_level'] == 'medium' else "🟢"
                    print(f"   {noise_emoji} 噪声水平: {noise_info['noise_level']} (异常值比例: {noise_info['outlier_ratio']*100:.1f}%)")
                    
                    # 雷达图显示（替代8方向摘要）
                    print("🎯 雷达扫描图已更新")
                    print("-" * 50)
                    
                    self._last_output_time = current_time
            
        except Exception as e:
            print(f"❌ 激光雷达数据处理错误: {e}")
    
    def _ros_lidar_handler(self, msg):
        """ROS PointCloud2 数据处理（Livox）。"""
        self.lidar_data_count += 1
        try:
            if msg is None or msg.data is None or len(msg.data) == 0:
                return
            # 确定x,y偏移
            x_offset = None
            y_offset = None
            z_offset = None
            for f in msg.fields:
                if f.name == 'x':
                    x_offset = f.offset
                elif f.name == 'y':
                    y_offset = f.offset
                elif f.name == 'z':
                    z_offset = f.offset
            if x_offset is None or y_offset is None:
                x_offset, y_offset = 0, 4
            if z_offset is None:
                z_offset = 8
            data_bytes = bytes(msg.data) if isinstance(msg.data, (bytes, bytearray)) else bytes(msg.data)
            point_step = msg.point_step
            num_points = len(data_bytes) // point_step
            num_points = len(data_bytes) // point_step
            # 记录原始点数（未过滤）
            self.raw_points_total += num_points
            if num_points == 0:
                return
            fmt = '<f' if not msg.is_bigendian else '>f'
            xs = []
            ys = []
            zs = []
            for i in range(num_points):
                base = i * point_step
                try:
                    x = struct.unpack(fmt, data_bytes[base + x_offset: base + x_offset + 4])[0]
                    y = struct.unpack(fmt, data_bytes[base + y_offset: base + y_offset + 4])[0]
                    z = struct.unpack(fmt, data_bytes[base + z_offset: base + z_offset + 4])[0]
                    if np.isfinite(x) and np.isfinite(y) and np.isfinite(z) and z <= 2.0:
                        xs.append(x)
                        ys.append(y)
                        zs.append(z)
                except Exception:
                    continue
            if xs:
                x_ds, y_ds, _ = self._voxel_downsample_xy(np.array(xs, dtype=np.float32), np.array(ys, dtype=np.float32), np.array(zs, dtype=np.float32), voxel_size=0.05)
                ranges = np.sqrt(x_ds * x_ds + y_ds * y_ds)
                angles = np.arctan2(y_ds, x_ds)
                # 只过滤太近的无效点，保留所有>=0.1的点
                mask = ranges >= 0.1
                ranges = ranges[mask]
                angles = angles[mask]
                if ranges.size and angles.size:
                    # 将超过最大可视化范围的点限制为最大范围（用于可视化显示）
                    ranges_visual = np.clip(ranges, 0, self.max_range)
                    if not self.data_queue.full():
                        self.data_queue.put((ranges_visual.astype(np.float32), angles.astype(np.float32)))
        except Exception as e:
            print(f"❌ ROS激光雷达数据处理错误: {e}")
    
    def _print_8_directions(self, ranges, angles):
        """打印8方向摘要 - 与部署代码格式一致"""
        # 使用改进的359射线转换（带噪声处理）
        ray_distances = self._convert_to_359_rays_improved(ranges, angles)
        
        directions = [
            (0, "Front"),
            (45, "Front-Left"),
            (90, "Left"),
            (135, "Rear-Left"),
            (180, "Rear"),
            (225, "Rear-Right"),
            (270, "Right"),
            (315, "Front-Right"),
        ]
        
        print("8-Direction Summary:")
        for angle, name in directions:
            idx = angle % 359
            distance = ray_distances[idx]
            status = "🟢" if distance > 2.0 else "🟡" if distance > 1.0 else "🔴"
            print(f"      {status} {name:12s} ({angle:3d}°): {distance:.2f}m")
    
    def _convert_to_359_rays(self, ranges, angles):
        """转换原始雷达数据为359射线格式 - 改进版本"""
        ray_angles = np.linspace(0, 2*np.pi, 359, endpoint=False)
        ray_distances = np.full(359, 30.0, dtype=np.float32)
        
        # 确保输入是numpy数组
        ranges = np.array(ranges, dtype=np.float32)
        angles = np.array(angles, dtype=np.float32)
        
        if len(ranges) != len(angles):
            min_len = min(len(ranges), len(angles))
            ranges = ranges[:min_len]
            angles = angles[:min_len]
        
        normalized_angles = np.mod(angles, 2*np.pi)
        
        # 改进的角度映射算法
        for i, ray_angle in enumerate(ray_angles):
            # 计算角度差
            angle_diff = np.abs(normalized_angles - ray_angle)
            angle_diff = np.minimum(angle_diff, 2*np.pi - angle_diff)
            
            # 仅使用±2度匹配范围
            mask = angle_diff < 0.0349  # 2度 ≈ 0.0349 rad
            
            if np.any(mask):
                # 使用最小距离（最近障碍物）
                ray_distances[i] = np.min(ranges[mask])
            else:
                # 未匹配则保持30.0m（最大距离）
                pass
        
        return ray_distances
    
    def _remove_outliers(self, distances, method='iqr'):
        """移除异常值"""
        if len(distances) < 3:
            return distances
        
        if method == 'iqr':
            # 四分位数方法
            q1, q3 = np.percentile(distances, [25, 75])
            iqr = q3 - q1
            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr
            return distances[(distances >= lower_bound) & (distances <= upper_bound)]
        
        elif method == 'zscore':
            # Z-score方法
            if np.std(distances) == 0:
                return distances
            z_scores = np.abs((distances - np.mean(distances)) / np.std(distances))
            return distances[z_scores < 2.0]  # 保留2σ内的数据
        
        elif method == 'modified_zscore':
            # 修正Z-score（使用中位数）
            median = np.median(distances)
            mad = np.median(np.abs(distances - median))
            if mad == 0:
                return distances
            modified_z_scores = 0.6745 * (distances - median) / mad
            return distances[np.abs(modified_z_scores) < 3.5]
        
        return distances
    
    def _statistical_filter(self, ranges, angles):
        """统计滤波处理"""
        if len(ranges) == 0:
            return ranges, angles
        
        # 异常值检测和移除
        filtered_ranges = self._remove_outliers(ranges, method='iqr')
        
        # 如果过滤后数据太少，使用原始数据
        if len(filtered_ranges) < len(ranges) * 0.5:
            filtered_ranges = ranges
        
        # 对应的角度也需要过滤
        if len(filtered_ranges) != len(ranges):
            # 重新匹配角度 - 使用索引而不是值匹配
            # 找到被保留的点的索引
            kept_indices = []
            for i, range_val in enumerate(ranges):
                if range_val in filtered_ranges:
                    kept_indices.append(i)
            
            if kept_indices:
                filtered_angles = np.array(angles)[kept_indices]
            else:
                filtered_angles = np.array([])
        else:
            filtered_angles = angles
        
        return filtered_ranges, filtered_angles
    
    def _temporal_filter(self, angle_idx, distance):
        """时间序列滤波"""
        if angle_idx not in self.temporal_filters:
            self.temporal_filters[angle_idx] = []
        
        # 添加新数据
        self.temporal_filters[angle_idx].append(distance)
        
        # 保持窗口大小
        if len(self.temporal_filters[angle_idx]) > self.filter_window_size:
            self.temporal_filters[angle_idx].pop(0)
        
        # 应用指数移动平均
        if len(self.temporal_filters[angle_idx]) == 1:
            return distance  # 第一个数据点
        else:
            # 指数移动平均
            prev_filtered = self.temporal_filters[angle_idx][-2] if len(self.temporal_filters[angle_idx]) > 1 else distance
            return self.alpha * distance + (1 - self.alpha) * prev_filtered
    
    def _temporal_filter_improved(self, angle_idx, distance):
        """改进的时间序列滤波 - 使用卡尔曼滤波和自适应参数"""
        if angle_idx not in self.temporal_filters:
            self.temporal_filters[angle_idx] = {
                'history': [],
                'variance': 1.0,
                'last_filtered': distance,
                'kalman_gain': 0.1
            }
        
        filter_state = self.temporal_filters[angle_idx]
        
        # 添加新数据到历史
        filter_state['history'].append(distance)
        
        # 保持窗口大小
        if len(filter_state['history']) > self.filter_window_size:
            filter_state['history'].pop(0)
        
        # 自适应滤波参数
        if len(filter_state['history']) >= 3:
            # 计算数据方差
            recent_data = np.array(filter_state['history'][-3:])
            current_variance = np.var(recent_data)
            
            # 自适应调整滤波强度
            if current_variance > 1.0:  # 高方差，增加滤波
                adaptive_alpha = min(0.8, self.alpha * 2)
            elif current_variance < 0.1:  # 低方差，减少滤波
                adaptive_alpha = max(0.1, self.alpha * 0.5)
            else:
                adaptive_alpha = self.alpha
        else:
            adaptive_alpha = self.alpha
        
        # 简化的卡尔曼滤波
        if len(filter_state['history']) == 1:
            filtered_distance = distance
        else:
            # 预测步骤
            predicted = filter_state['last_filtered']
            
            # 更新步骤
            kalman_gain = filter_state['kalman_gain']
            filtered_distance = predicted + kalman_gain * (distance - predicted)
            
            # 更新卡尔曼增益（简化版）
            filter_state['kalman_gain'] = min(0.9, kalman_gain + 0.01)
        
        # 更新状态
        filter_state['last_filtered'] = filtered_distance
        filter_state['variance'] = current_variance if len(filter_state['history']) >= 3 else 1.0
        
        return filtered_distance
    
    def _diagnose_noise_level(self, ranges, angles):
        """诊断噪声水平"""
        if len(ranges) == 0:
            return {'noise_level': 'high', 'outlier_ratio': 1.0}
        
        # 计算异常值比例
        outlier_ratio = 0.0
        if len(ranges) > 3:
            q1, q3 = np.percentile(ranges, [25, 75])
            iqr = q3 - q1
            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr
            outliers = np.sum((ranges < lower_bound) | (ranges > upper_bound))
            outlier_ratio = outliers / len(ranges)
        
        # 计算数据完整性
        data_completeness = len(ranges) / 360
        
        # 计算距离方差
        distance_variance = np.var(ranges) if len(ranges) > 1 else 0
        
        # 噪声水平评估
        if outlier_ratio > 0.3 or data_completeness < 0.1:
            noise_level = 'high'
        elif outlier_ratio > 0.1 or data_completeness < 0.3:
            noise_level = 'medium'
        else:
            noise_level = 'low'
        
        noise_indicators = {
            'noise_level': noise_level,
            'outlier_ratio': outlier_ratio,
            'data_completeness': data_completeness,
            'distance_variance': distance_variance
        }
        
        return noise_indicators
    
    def _voxel_downsample_xy(self, x, y, z=None, voxel_size: float = 0.1):
        """基于xy平面的体素下采样（0.1m），每格保留最近点。
        返回下采样后的 x, y, z（若提供）。
        """
        if x is None or y is None:
            return x, y, z
        x = np.asarray(x)
        y = np.asarray(y)
        if x.size == 0:
            return x, y, z
        if z is not None:
            z = np.asarray(z)

        # 计算每个点的平面距离，用于选择格内最近点
        ranges = np.sqrt(x * x + y * y)
        # 体素索引
        ix = np.floor(x / voxel_size).astype(np.int64)
        iy = np.floor(y / voxel_size).astype(np.int64)
        # 合成键：先按key分组，再在组内按range升序
        keys = (ix << 32) ^ (iy & 0xffffffff)
        order = np.lexsort((ranges, keys))  # 主键: keys, 次键: ranges
        keys_sorted = keys[order]
        # 找到每个唯一键的第一个索引（对应该格最小range）
        unique_mask = np.ones(keys_sorted.shape, dtype=bool)
        unique_mask[1:] = keys_sorted[1:] != keys_sorted[:-1]
        selected = order[unique_mask]

        if z is None:
            return x[selected], y[selected], None
        else:
            return x[selected], y[selected], z[selected]

    def _convert_to_359_rays_improved(self, ranges, angles):
        """改进的359射线转换 - 带噪声处理和时间滤波优化"""
        ray_angles = np.linspace(0, 2*np.pi, 359, endpoint=False)
        ray_distances = np.full(359, 30.0, dtype=np.float32)
        
        # 确保输入是numpy数组
        ranges = np.array(ranges, dtype=np.float32)
        angles = np.array(angles, dtype=np.float32)
        
        if len(ranges) != len(angles) or len(ranges) == 0:
            return ray_distances
        
        # 噪声诊断
        noise_info = self._diagnose_noise_level(ranges, angles)
        self.noise_history.append(noise_info['outlier_ratio'])
        
        # 固定±2度匹配范围；仍保留统计滤波
        ranges, angles = self._statistical_filter(ranges, angles)
        search_range = 0.0349  # 2度
        
        # 正确的角度到索引映射 - 向量化实现
        normalized_angles = np.mod(angles, 2*np.pi)
        
        # 使用向量化操作计算所有角度差
        # 创建角度差矩阵: [num_rays, num_points]
        angle_diff_matrix = np.abs(normalized_angles[None, :] - ray_angles[:, None])
        # 处理角度环绕问题
        angle_diff_matrix = np.minimum(angle_diff_matrix, 2*np.pi - angle_diff_matrix)
        
        # 找到每个射线对应的最近点
        for i in range(359):
            # 找到在搜索范围内的点
            mask = angle_diff_matrix[i] < search_range
            
            if np.any(mask):
                candidate_ranges = ranges[mask]
                candidate_angles = angles[mask]
                angle_diffs = angle_diff_matrix[i][mask]
                
                # 使用加权平均，权重基于角度差
                if len(candidate_ranges) > 0:
                    # 计算权重（角度越近权重越大）
                    weights = 1.0 / (angle_diffs + 1e-6)  # 避免除零
                    weights = weights / np.sum(weights)  # 归一化
                    
                    # 加权平均距离
                    if len(candidate_ranges) >= 3:
                        # 对于多个点，使用加权中位数
                        sorted_indices = np.argsort(candidate_ranges)
                        sorted_weights = weights[sorted_indices]
                        cumsum_weights = np.cumsum(sorted_weights)
                        median_idx = np.searchsorted(cumsum_weights, 0.5)
                        filtered_distance = candidate_ranges[sorted_indices[median_idx]]
                    elif len(candidate_ranges) >= 2:
                        # 对于两个点，使用加权平均
                        filtered_distance = np.sum(candidate_ranges * weights)
                    else:
                        # 单个点
                        filtered_distance = candidate_ranges[0]
                    
                    # 应用改进的时间滤波
                    ray_distances[i] = self._temporal_filter_improved(i, filtered_distance)
                else:
                    ray_distances[i] = self._temporal_filter_improved(i, 30.0)
            else:
                # 没有找到匹配的点，保持30.0m（最大距离）
                ray_distances[i] = self._temporal_filter_improved(i, 30.0)
        
        return ray_distances
    
    def _setup_radar_plot(self):
        """设置雷达图"""
        self.fig, self.ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
        
        # 设置雷达图参数
        self.ax.set_ylim(0, self.max_range)
        self.ax.set_theta_zero_location('N')  # 0度指向北方（机器人正前方）
        self.ax.set_theta_direction(1)  # 逆时针方向
        self.ax.set_title('Go2 激光雷达扫描图 (0°=正前方, 逆时针)', fontsize=16, pad=20)
        
        # 绘制距离圆环
        for r in [1, 2, 3, 4, 5]:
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
    
    def _visualization_thread(self):
        """可视化线程主函数"""
        try:
            print("🎯 启动雷达扫描图可视化（子线程）...")
            self._setup_radar_plot()
            
            # 创建动画
            self.animation = animation.FuncAnimation(
                self.fig, 
                self._update_radar_plot, 
                interval=50,  # 20 FPS
                blit=False,
                cache_frame_data=False
            )
            
            # 显示图形（阻塞直到窗口关闭）
            plt.show(block=True)
            self.vis_running = False
        except Exception as e:
            print(f"❌ 可视化线程错误: {e}")
            import traceback
            traceback.print_exc()
            self.vis_running = False
    
    def _start_radar_visualization(self):
        """启动雷达可视化（在子线程中运行）"""
        if self.vis_thread is not None and self.vis_thread.is_alive():
            print("⚠️  可视化线程已在运行")
            return
        
        self.vis_running = True
        self.vis_thread = threading.Thread(target=self._visualization_thread, daemon=True)
        self.vis_thread.start()
        
        # 等待一下确保线程启动
        time.sleep(0.5)
    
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
        print(f"🧱 原始点总数: {self.raw_points_total}")
        
        # 噪声分析
        if len(self.noise_history) > 0:
            avg_noise = np.mean(self.noise_history)
            max_noise = np.max(self.noise_history)
            print(f"🔊 平均噪声水平: {avg_noise*100:.1f}%")
            print(f"🔊 最大噪声水平: {max_noise*100:.1f}%")
            
            if avg_noise > 0.3:
                print("⚠️  检测到持续高噪声水平!")
                print("🔍 建议检查:")
                print("   1. 传感器安装是否牢固")
                print("   2. 环境是否有强光干扰")
                print("   3. 传感器镜头是否清洁")
                print("   4. 网络连接是否稳定")
            elif avg_noise > 0.1:
                print("🟡 检测到中等噪声水平，建议监控")
            else:
                print("✅ 噪声水平正常")
        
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
        
        # 可视化线程会持续运行，不需要额外操作
        if self.vis_thread is not None and self.vis_thread.is_alive():
            print("📊 雷达扫描图正在子线程中显示，关闭窗口将自动退出")
            # 等待可视化线程结束（用户关闭窗口时）
            self.vis_thread.join(timeout=1.0)


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="快速激光雷达测试（仅使用Livox LiDAR）")
    parser.add_argument("network_interface", type=str, nargs='?', default=None, help="网络接口名称（已不使用，仅保留兼容性）")
    parser.add_argument("--duration", type=int, default=20, help="测试持续时间(秒)")
    parser.add_argument("--livox-topic", type=str, default="/livox/lidar", help="Livox雷达话题名称（默认: /livox/lidar）")
    
    args = parser.parse_args()
    
    print("="*60)
    print("🔍 Go2激光雷达快速测试工具（仅使用Livox LiDAR）")
    print("="*60)
    
    # 创建测试工具（强制使用Livox雷达）
    test = QuickLidarTest(args.network_interface or "enp4s0", use_livox=True, livox_topic=args.livox_topic)
    
    try:
        # 运行测试
        test.run_test(args.duration)
    except Exception as e:
        print(f"❌ 测试过程中发生错误: {e}")
    finally:
        print("👋 测试完成")


if __name__ == "__main__":
    main()
