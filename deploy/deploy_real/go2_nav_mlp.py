#!/usr/bin/env python3
"""
Real-world deployment script for MLP-based navigation policy on Unitree Go2.

🆕 MLP Version Features:
- Uses 360° raw lidar data (359 rays, 0° to 358°)
- Policy network contains integrated MLP encoder (359 → 36 dims)
- Observation: pose(4) + vel(3) + ang_vel(3) + lidar(359) = 369 dims
- Matches training configuration exactly for sim2real transfer
- 🆕 Only uses Livox LiDAR (via ROS topic), does not use built-in Unitree lidar

This script:
1. Loads the trained high-level navigation policy with MLP encoder
2. Reads sensor data from Unitree SDK2 (IMU) + ROS Livox LiDAR
3. Constructs 369-dim observation vector
4. Infers velocity commands (vx, vy, vyaw)
5. Sends commands to low-level controller

Requirements:
- ROS must be installed and running
- Livox LiDAR must be publishing to ROS topic (default: /livox/lidar)

Author: AI Assistant
Date: 2025-10-15
"""

import torch
import numpy as np
import time
import threading
import struct
from dataclasses import dataclass
from typing import Optional, Tuple
import argparse

# ROS imports for external LiDAR (e.g., Livox) - REQUIRED
try:
    import rospy
    from sensor_msgs.msg import PointCloud2 as RosPointCloud2
    ROS_AVAILABLE = True
    print("✅ ROS (rospy) imported successfully")
except Exception as _ros_import_error:
    ROS_AVAILABLE = False
    print(f"❌ Error: ROS not available. Livox LiDAR subscription requires ROS.")
    print(f"   Import error: {_ros_import_error}")

# Unitree SDK2 imports
try:
    # Add the unitree_sdk2_python directory to Python path
    import sys
    import os
    sdk_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'unitree_sdk2_python')
    if sdk_path not in sys.path:
        sys.path.insert(0, sdk_path)
    
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import LidarState_
    from unitree_sdk2py.idl.sensor_msgs.msg.dds_ import PointCloud2_
    from unitree_sdk2py.go2.sport.sport_client import SportClient
    SDK_AVAILABLE = True
    print("✅ Unitree SDK2 imported successfully")
except ImportError as e:
    print(f"⚠️  Warning: unitree_sdk2_python not found. Running in simulation mode.")
    print(f"   Import error: {e}")
    SDK_AVAILABLE = False


@dataclass
class NavigationGoal:
    """Navigation goal in world frame."""
    x: float  # meters
    y: float  # meters
    yaw: float  # radians


@dataclass
class RobotState:
    """Robot state from sensors."""
    # Position (odometry)
    pos_x: float = 0.0
    pos_y: float = 0.0
    pos_z: float = 0.0
    
    # Orientation (quaternion)
    quat_w: float = 1.0
    quat_x: float = 0.0
    quat_y: float = 0.0
    quat_z: float = 0.0
    
    # Linear velocity (base frame)
    vel_x: float = 0.0
    vel_y: float = 0.0
    vel_z: float = 0.0
    
    # Angular velocity (base frame)
    omega_x: float = 0.0
    omega_y: float = 0.0
    omega_z: float = 0.0
    
    # Lidar scan (360-degree, matching Unitree L1)
    lidar_ranges: Optional[np.ndarray] = None  # Distances
    lidar_angles: Optional[np.ndarray] = None  # Angles


class Lidar360Processor:
    """
    Process 360° lidar point cloud to 359-ray array.
    
    🆕 Matches training configuration exactly:
    - 359 rays: [0°, 1°, 2°, ..., 358°]
    - Angular resolution: 1° per ray
    - Range: 0 to max_distance (default 30m)
    """
    
    def __init__(self, max_distance: float = 30.0, num_rays: int = 359):
        """
        Initialize 360° lidar processor.
        
        Args:
            max_distance: Maximum lidar range (meters)
            num_rays: Number of output rays (359 for 360° with no overlap)
        """
        self.max_distance = max_distance
        self.num_rays = num_rays
        
        # Pre-compute expected angles for each ray (in radians)
        # Ray 0: 0°, Ray 1: 1°, ..., Ray 358: 358°
        self.target_angles = np.deg2rad(np.arange(num_rays))
        
        print(f"📡 Lidar360Processor: {num_rays} rays, max_distance={max_distance}m")
    
    def process(self, ranges: np.ndarray, angles: np.ndarray) -> np.ndarray:
        """
        Convert point cloud to 359-ray array.
        
        Args:
            ranges: Array of distances (meters), shape (N,)
            angles: Array of angles (radians), shape (N,)
                   Angle convention: 0 = forward, π/2 = left, -π/2 = right
        
        Returns:
            Array of distances, shape (359,)
            Missing rays filled with max_distance
        """
        if ranges is None or len(ranges) == 0:
            # No lidar data - return max distance for all rays
            return np.full(self.num_rays, self.max_distance, dtype=np.float32)
        
        # Clean invalid data
        valid_mask = np.isfinite(ranges) & np.isfinite(angles)
        ranges = ranges[valid_mask]
        angles = angles[valid_mask]
        
        # Clip ranges to [0, max_distance]
        ranges = np.clip(ranges, 0.0, self.max_distance)
        
        # Normalize angles to [0, 2π)
        angles = angles % (2 * np.pi)
        
        # Initialize output array with max distance
        output_ranges = np.full(self.num_rays, self.max_distance, dtype=np.float32)
        
        # Bin points into rays based on angle
        # Each ray covers 1° = π/180 radians
        angular_resolution = np.deg2rad(1.0)
        
        for i in range(self.num_rays):
            # Target angle for this ray
            target_angle = self.target_angles[i]
            
            # Find points within angular bin [target - 0.5°, target + 0.5°)
            angle_min = target_angle - angular_resolution / 2
            angle_max = target_angle + angular_resolution / 2
            
            # Handle wrap-around at 0°/360°
            if angle_min < 0:
                mask = (angles >= angle_min + 2*np.pi) | (angles < angle_max)
            elif angle_max >= 2*np.pi:
                mask = (angles >= angle_min) | (angles < angle_max - 2*np.pi)
            else:
                mask = (angles >= angle_min) & (angles < angle_max)
            
            # Take minimum distance in this bin (closest obstacle)
            if np.any(mask):
                output_ranges[i] = np.min(ranges[mask])
        
        return output_ranges


class UnitreeGo2Interface:
    """Interface to Unitree Go2 robot via SDK2."""
    
    def __init__(self, use_lidar: bool = True, network_interface: str = "enp4s0", use_livox: bool = True, livox_topic: str = "/livox/lidar"):
        """
        Initialize Unitree Go2 interface.
        
        Args:
            use_lidar: 是否使用LiDAR（必须为True时才能使用导航）
            network_interface: 网络接口名称
            use_livox: 是否使用Livox LiDAR（默认True，强制使用Livox）
            livox_topic: Livox雷达ROS话题名称（默认: /livox/lidar）
        
        注意：当前版本只支持Livox LiDAR，不支持Unitree内置雷达。
        """
        self.use_lidar = use_lidar
        self.use_livox = use_livox
        self.livox_topic = livox_topic
        self.state = RobotState()
        self.running = False
        self.sport_state_msg = None
        self.sport_client = None
        self.lidar_state_msg = None
        self.lidar_pointcloud_msg = None
        
        # Enhanced position tracking
        self.odometry_position = np.array([0.0, 0.0, 0.0])  # [x, y, yaw]
        self.imu_position = np.array([0.0, 0.0, 0.0])
        self.fused_position = np.array([0.0, 0.0, 0.0])
        self.last_imu_time = time.time()
        self.initial_quat = None
        
        if not SDK_AVAILABLE:
            print("⚠️  Running in simulation mode (no SDK)")
            return
        
        # Initialize SDK
        print(f"🔧 Initializing Unitree SDK2 on interface: {network_interface}")
        ChannelFactoryInitialize(0, network_interface)
        
        # Initialize SportClient
        print("🔧 Setting up SportClient...")
        self.sport_client = SportClient()
        self.sport_client.SetTimeout(10.0)
        self.sport_client.Init()
        
        # Initialize sensor data subscribers
        print("🔧 Setting up sensor data subscribers...")
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_
        
        # Low state subscriber
        self.low_state_sub = ChannelSubscriber("rt/lowstate", LowState_)
        ret = self.low_state_sub.Init(self._low_state_handler, 10)
        if ret != 0:
            print(f"⚠️  LowState subscriber failed with code: {ret}")
        else:
            print("✅ LowState subscriber initialized")
        
        # Sport mode state subscriber
        self.sport_state_sub = ChannelSubscriber("rt/sportmodestate", SportModeState_)
        self.sport_state_sub.Init(self._sport_state_handler, 10)
        print("✅ SportModeState subscriber initialized")
        
        # Lidar subscribers - 只使用 Livox LiDAR
        if self.use_lidar:
            if not self.use_livox:
                raise RuntimeError("错误: 必须使用 Livox LiDAR。请设置 use_livox=True。")
            
            if not ROS_AVAILABLE:
                raise RuntimeError("错误: use_livox=True，但 ROS 不可用（未安装 rospy）。请安装ROS和rospy以使用Livox雷达。")
            
            try:
                if not rospy.core.is_initialized():
                    rospy.init_node("go2_nav_mlp", anonymous=True, disable_signals=True)
                self.ros_lidar_sub = rospy.Subscriber(self.livox_topic, RosPointCloud2, self._ros_lidar_pointcloud_handler, queue_size=1)
                print(f"✅ 已订阅 Livox LiDAR 话题: {self.livox_topic}")
                # Start a background spin thread so callbacks are serviced
                self._ros_spin_thread = threading.Thread(target=rospy.spin, daemon=True)
                self._ros_spin_thread.start()
            except Exception as e:
                raise RuntimeError(f"错误: 订阅 Livox LiDAR 失败: {e}。请检查ROS节点是否运行，话题 {self.livox_topic} 是否存在。")
        
        print("✅ SportClient and sensors initialized successfully")

    def _init_unitree_lidar_subscribers(self):
        """
        ⚠️  已弃用：此方法已不再使用。
        当前版本只支持Livox LiDAR（通过ROS话题），不支持Unitree内置雷达。
        保留此方法仅用于兼容性，但不会被调用。
        """
        try:
            self.lidar_state_sub = ChannelSubscriber("rt/utlidar/state", LidarState_)
            self.lidar_state_sub.Init(self._lidar_state_handler, 10)
            print("✅ LidarState subscriber initialized on rt/utlidar/state")
        except Exception as e:
            print(f"⚠️  LidarState subscriber failed: {e}")
        try:
            self.lidar_pointcloud_sub = ChannelSubscriber("rt/utlidar/cloud", PointCloud2_)
            self.lidar_pointcloud_sub.Init(self._lidar_pointcloud_handler, 10)
            print("✅ LidarPointCloud subscriber initialized on rt/utlidar/cloud")
        except Exception as e:
            print(f"⚠️  LidarPointCloud subscriber failed: {e}")
    
    def _low_state_handler(self, msg):
        """Callback for low state messages."""
        self.low_state_msg = msg
        self._read_sensor_data_from_lowstate()
    
    def _sport_state_handler(self, msg: SportModeState_):
        """Callback for sport mode state messages."""
        self.sport_state_msg = msg
        self._read_sensor_data()
    
    def _lidar_state_handler(self, msg: LidarState_):
        """
        ⚠️  已弃用：此方法已不再使用（Unitree内置雷达）。
        当前版本只使用Livox LiDAR（通过ROS话题）。
        """
        self.lidar_state_msg = msg
    
    def _lidar_pointcloud_handler(self, msg: PointCloud2_):
        """
        ⚠️  已弃用：此方法已不再使用（Unitree内置雷达）。
        当前版本只使用Livox LiDAR（通过ROS话题）。
        """
        self.lidar_pointcloud_msg = msg
        self._process_lidar_pointcloud(msg)
    
    def _ros_lidar_pointcloud_handler(self, msg):
        """Callback for ROS sensor_msgs/PointCloud2 (Livox)."""
        self.lidar_pointcloud_msg = msg
        self._process_ros_lidar_pointcloud(msg)

    def _process_lidar_pointcloud(self, msg: PointCloud2_):
        """
        ⚠️  已弃用：此方法已不再使用（Unitree内置雷达）。
        当前版本只使用Livox LiDAR（通过ROS话题）。
        
        Process lidar point cloud data and convert to ranges/angles.
        """
        if len(msg.data) == 0:
            return
        
        try:
            # Convert data to bytes
            if isinstance(msg.data, list):
                data_bytes = bytes(msg.data)
            else:
                data_bytes = msg.data
            
            # Parse point cloud
            point_step = msg.point_step
            num_points = len(data_bytes) // point_step
            
            ranges = []
            angles = []
            
            for i in range(num_points):
                offset = i * point_step
                if offset + 8 < len(data_bytes):
                    # Extract x, y coordinates (float32, little-endian)
                    x = struct.unpack('<f', data_bytes[offset:offset+4])[0]
                    y = struct.unpack('<f', data_bytes[offset+4:offset+8])[0]
                    
                    # Filter valid points
                    if np.isfinite(x) and np.isfinite(y):
                        # Calculate range and angle
                        range_val = np.sqrt(x*x + y*y)
                        angle_val = np.arctan2(y, x)
                        
                        # Filter reasonable ranges
                        if 0.1 <= range_val <= 30.0:
                            ranges.append(range_val)
                            angles.append(angle_val)
            
            # Update robot state
            if ranges and angles:
                self.state.lidar_ranges = np.array(ranges, dtype=np.float32)
                self.state.lidar_angles = np.array(angles, dtype=np.float32)
            
        except Exception:
            pass  # Silent error handling

    def _process_ros_lidar_pointcloud(self, msg):
        """Process ROS PointCloud2 (Livox) into ranges/angles using x,y fields."""
        try:
            if msg is None or msg.data is None or len(msg.data) == 0:
                return
            # Determine offsets for x and y from fields
            x_offset = None
            y_offset = None
            for f in msg.fields:
                if f.name == 'x':
                    x_offset = f.offset
                elif f.name == 'y':
                    y_offset = f.offset
            if x_offset is None or y_offset is None:
                # Fallback to common layout: x at 0, y at 4
                x_offset = 0
                y_offset = 4
            # Extract bytes
            data_bytes = bytes(msg.data) if isinstance(msg.data, (bytes, bytearray)) else bytes(msg.data)
            point_step = msg.point_step
            num_points = len(data_bytes) // point_step
            ranges = []
            angles = []
            # Assume little-endian for common ROS messages; respect is_bigendian if needed
            fmt = '<f' if not msg.is_bigendian else '>f'
            for i in range(num_points):
                base = i * point_step
                try:
                    x = struct.unpack(fmt, data_bytes[base + x_offset: base + x_offset + 4])[0]
                    y = struct.unpack(fmt, data_bytes[base + y_offset: base + y_offset + 4])[0]
                    if np.isfinite(x) and np.isfinite(y):
                        r = np.sqrt(x*x + y*y)
                        a = np.arctan2(y, x)
                        if 0.1 <= r <= 30.0:
                            ranges.append(r)
                            angles.append(a)
                except Exception:
                    continue
            if ranges and angles:
                self.state.lidar_ranges = np.array(ranges, dtype=np.float32)
                self.state.lidar_angles = np.array(angles, dtype=np.float32)
        except Exception:
            pass
    
    def _read_sensor_data(self):
        """Read and process sensor data from SportModeState."""
        if not SDK_AVAILABLE or self.sport_state_msg is None:
            return
        
        try:
            sport_state = self.sport_state_msg
            
            # Update state
            self.state.pos_x = sport_state.position[0]
            self.state.pos_y = sport_state.position[1]
            self.state.pos_z = sport_state.position[2]
            
            self.state.vel_x = sport_state.velocity[0]
            self.state.vel_y = sport_state.velocity[1]
            self.state.vel_z = sport_state.velocity[2]
            
            # IMU data
            self.state.quat_w = sport_state.imu_state.quaternion[0]
            self.state.quat_x = sport_state.imu_state.quaternion[1]
            self.state.quat_y = sport_state.imu_state.quaternion[2]
            self.state.quat_z = sport_state.imu_state.quaternion[3]
            
            self.state.omega_x = sport_state.imu_state.gyroscope[0]
            self.state.omega_y = sport_state.imu_state.gyroscope[1]
            self.state.omega_z = sport_state.imu_state.gyroscope[2]
            
            # Update position estimates
            self._update_position_estimates_from_data()
            
        except Exception as e:
            print(f"⚠️  Sensor read error: {e}")
    
    def _read_sensor_data_from_lowstate(self):
        """Read sensor data from LowState."""
        if not SDK_AVAILABLE or not hasattr(self, 'low_state_msg') or self.low_state_msg is None:
            return
        
        try:
            low_state = self.low_state_msg
            
            # Update IMU data
            self.state.quat_w = low_state.imu_state.quaternion[0]
            self.state.quat_x = low_state.imu_state.quaternion[1]
            self.state.quat_y = low_state.imu_state.quaternion[2]
            self.state.quat_z = low_state.imu_state.quaternion[3]
            
            self.state.omega_x = low_state.imu_state.gyroscope[0]
            self.state.omega_y = low_state.imu_state.gyroscope[1]
            self.state.omega_z = low_state.imu_state.gyroscope[2]
            
        except Exception as e:
            print(f"⚠️  LowState sensor read error: {e}")
    
    def _update_position_estimates_from_data(self):
        """Update position estimates using current sensor data."""
        self.odometry_position[0] = self.state.pos_x
        self.odometry_position[1] = self.state.pos_y
        self.odometry_position[2] = self._get_yaw_from_quat(self.state)
        
        # Use odometry as fused position
        self.fused_position = self.odometry_position.copy()
    
    def _get_yaw_from_quat(self, state: RobotState) -> float:
        """Extract yaw angle from quaternion."""
        w, x, y, z = state.quat_w, state.quat_x, state.quat_y, state.quat_z
        return np.arctan2(2*(w*z + x*y), 1 - 2*(y**2 + z**2))
    
    def _normalize_angle(self, angle: float) -> float:
        """Normalize angle to [-π, π]."""
        while angle > np.pi:
            angle -= 2 * np.pi
        while angle < -np.pi:
            angle += 2 * np.pi
        return angle
    
    def get_fused_position(self):
        """Get the fused position estimate [x, y, yaw]."""
        if not SDK_AVAILABLE:
            return np.array([0.0, 0.0, 0.0])
        
        if hasattr(self, 'sport_state_msg') and self.sport_state_msg is not None:
            sport_state = self.sport_state_msg
            yaw = self._get_yaw_from_quat(self.state)
            return np.array([sport_state.position[0], sport_state.position[1], yaw])
        
        return np.array([self.state.pos_x, self.state.pos_y, self._get_yaw_from_quat(self.state)])
    
    def start(self):
        """Start the interface."""
        if not SDK_AVAILABLE or self.sport_client is None:
            print("⚠️  Running in simulation mode")
            return
        
        print("🔧 Setting robot to balanced stand mode...")
        self.sport_client.BalanceStand()
        print("✅ Robot in balanced stand mode")
        
        print("⏳ Waiting for SportModeState data...")
        timeout = 10.0
        start_time = time.time()
        
        while self.sport_state_msg is None:
            if time.time() - start_time > timeout:
                print("⚠️  No SportModeState data received")
                break
            time.sleep(0.1)
        
        if self.sport_state_msg is not None:
            print("✅ SportModeState data received")
            pos = self.get_fused_position()
            print(f"📍 Initial position: x={pos[0]:.2f}, y={pos[1]:.2f}, yaw={np.degrees(pos[2]):.1f}°")
        
        self.running = True
        print("🚀 Interface started")
    
    def stop(self):
        """Stop the interface."""
        if self.sport_client is not None:
            self.sport_client.StopMove()
            print("🛑 Movement stopped")
        
        self.running = False
        print("🛑 Interface stopped")
    
    def send_velocity_command(self, vx: float, vy: float, vyaw: float):
        """Send velocity command to robot."""
        if not SDK_AVAILABLE or self.sport_client is None:
            print(f"[SIM] Command: vx={vx:.2f}, vy={vy:.2f}, vyaw={vyaw:.2f}")
            return
        
        try:
            # Clip velocities to SDK limits
            vx_clipped = np.clip(vx, -0.6, 0.6)
            vy_clipped = np.clip(vy, -0.4, 0.4)
            vyaw_clipped = np.clip(vyaw, -0.8, 0.8)
            
            self.sport_client.Move(vx_clipped, vy_clipped, vyaw_clipped)
            
            # Reduce output frequency
            if not hasattr(self, '_move_debug_counter'):
                self._move_debug_counter = 0
            self._move_debug_counter += 1
            
            if self._move_debug_counter % 10 == 0:
                print(f"✅ Move: vx={vx_clipped:.2f}, vy={vy_clipped:.2f}, vyaw={vyaw_clipped:.2f}")
                
        except Exception as e:
            print(f"❌ Command send error: {e}")
    
    def get_state(self) -> RobotState:
        """Get current robot state."""
        return self.state


class NavigationController:
    """
    High-level navigation controller with MLP-based obstacle encoder.
    
    🆕 MLP Version:
    - Observation: 370 dims (pose(4) + vel(3) + ang_vel(3) + lidar(359))
    - Policy network contains integrated MLP encoder (359 → 36)
    - Matches training configuration exactly
    """
    
    def __init__(
        self,
        policy_path: str,
        network_interface: str = "eth0",
        device: str = "cpu",
        use_lidar: bool = True,
        max_lidar_distance: float = 30.0,
    ):
        self.device = torch.device(device)
        
        # Load policy
        print(f"📦 Loading MLP navigation policy from: {policy_path}")
        self.policy = torch.jit.load(policy_path, map_location=self.device)
        self.policy.eval()
        print("✅ Policy loaded successfully (includes integrated MLP encoder)")
        
        # Initialize components
        self.lidar_processor = Lidar360Processor(
            max_distance=max_lidar_distance,
            num_rays=359,
        )
        
        self.robot = UnitreeGo2Interface(
            use_lidar=use_lidar,
            network_interface=network_interface
        )
        
        # Navigation state
        self.current_goal: Optional[NavigationGoal] = None
        self.initial_position: Optional[Tuple[float, float, float]] = None
        self.last_position_update = time.time()
        
        print(f"📊 Observation structure: 369 dims")
        print(f"   - pose_command: 4 dims")
        print(f"   - base_lin_vel: 3 dims")
        print(f"   - base_ang_vel: 3 dims")
        print(f"   - obstacle_features (raw lidar): 359 dims")
        print(f"   (Policy will encode lidar: 359 → 36 dims internally)")
    
    def start(self):
        """Start the controller."""
        self.robot.start()
        time.sleep(1.0)
        
        if not SDK_AVAILABLE:
            self.initial_position = (0.0, 0.0, 0.0)
            print(f"📍 Initial position (simulation): x=0.0, y=0.0, yaw=0.0")
        else:
            self.initial_position = (0.0, 0.0, 0.0)
            print(f"📍 Initial position (real robot): x=0.0, y=0.0, yaw=0.0")
    
    def stop(self):
        """Stop the controller."""
        self.robot.send_velocity_command(0.0, 0.0, 0.0)
        self.robot.stop()
    
    def set_goal(self, x: float, y: float, yaw: float):
        """Set navigation goal in world frame."""
        self.current_goal = NavigationGoal(x=x, y=y, yaw=yaw)
        
        state = self.robot.get_state()
        relative_goal = self._compute_relative_goal(state)
        initial_distance = np.linalg.norm(relative_goal[:2])
        
        print(f"🎯 New goal: x={x:.2f}, y={y:.2f}, yaw={np.degrees(yaw):.1f}°")
        print(f"📏 Initial distance to goal: {initial_distance:.2f}m")
    
    def _get_yaw_from_quat(self, state: RobotState) -> float:
        """Extract yaw angle from quaternion."""
        w, x, y, z = state.quat_w, state.quat_x, state.quat_y, state.quat_z
        yaw = np.arctan2(2*(w*z + x*y), 1 - 2*(y**2 + z**2))
        return yaw
    
    def _compute_relative_goal(self, state: RobotState) -> np.ndarray:
        """Compute goal position relative to robot base frame."""
        if self.current_goal is None:
            return np.zeros(3, dtype=np.float32)
        
        # Goal in world frame
        goal_x_w = self.current_goal.x
        goal_y_w = self.current_goal.y
        goal_yaw_w = self.current_goal.yaw
        
        # Robot position in world frame
        fused_pos = self.robot.get_fused_position()
        robot_x_w = fused_pos[0]
        robot_y_w = fused_pos[1]
        robot_yaw_w = fused_pos[2]
        
        # Delta in world frame
        delta_x_w = goal_x_w - robot_x_w
        delta_y_w = goal_y_w - robot_y_w
        
        # Rotate to base frame
        cos_yaw = np.cos(robot_yaw_w)
        sin_yaw = np.sin(robot_yaw_w)
        
        delta_x_b = cos_yaw * delta_x_w + sin_yaw * delta_y_w
        delta_y_b = -sin_yaw * delta_x_w + cos_yaw * delta_y_w
        
        # Delta yaw
        delta_yaw = self._normalize_angle(goal_yaw_w - robot_yaw_w)
        
        return np.array([delta_x_b, delta_y_b, delta_yaw], dtype=np.float32)
    
    def _normalize_angle(self, angle: float) -> float:
        """Normalize angle to [-π, π]."""
        while angle > np.pi:
            angle -= 2 * np.pi
        while angle < -np.pi:
            angle += 2 * np.pi
        return angle
    
    def _construct_observation(self, state: RobotState) -> torch.Tensor:
        """
        Construct 369-dim observation vector for MLP policy.
        
        Observation structure:
        - pose_command (4): [x, y, z, heading] in base frame
        - base_lin_vel (3): [vx, vy, vz]
        - base_ang_vel (3): [wx, wy, wz]
        - obstacle_features (359): Raw 360° lidar distances (359 rays)
        
        Total: 4 + 3 + 3 + 359 = 369 dims
        
        Returns:
            Observation tensor (1, 369)
        """
        obs_list = []
        
        # 1. Pose command (4 dims)
        relative_goal = self._compute_relative_goal(state)
        z_coord = 0.0  # 2D navigation
        pose_command = np.array([relative_goal[0], relative_goal[1], z_coord, relative_goal[2]], dtype=np.float32)
        obs_list.append(pose_command)
        
        # 2. Base linear velocity (3 dims)
        lin_vel = np.array([state.vel_x, state.vel_y, state.vel_z], dtype=np.float32)
        obs_list.append(lin_vel)
        
        # 3. Base angular velocity (3 dims)
        ang_vel = np.array([state.omega_x, state.omega_y, state.omega_z], dtype=np.float32)
        obs_list.append(ang_vel)
        
        # 4. Raw 360° lidar data (359 dims)
        lidar_ranges_359 = self.get_lidar_raw_360(state)
        obs_list.append(lidar_ranges_359)
        
        # Concatenate all observations
        obs = np.concatenate(obs_list)
        
        # Validate observation dimension
        assert obs.shape[0] == 369, f"Expected 369 dims, got {obs.shape[0]}"
        
        # Convert to torch tensor
        obs_tensor = torch.from_numpy(obs).float().unsqueeze(0).to(self.device)
        
        return obs_tensor
    
    def get_lidar_raw_360(self, state: RobotState) -> np.ndarray:
        """
        Get raw 360° lidar data (359 rays).
        
        Returns:
            Array of distances, shape (359,)
        """
        if self.robot.use_lidar and state.lidar_ranges is not None and state.lidar_angles is not None:
            # Convert raw lidar data to 359 rays
            return self._convert_to_359_rays(state.lidar_ranges, state.lidar_angles)
        else:
            # No lidar data - return max distance for all rays
            return np.full(359, self.lidar_processor.max_distance, dtype=np.float32)
    
    def _convert_to_359_rays(self, ranges: np.ndarray, angles: np.ndarray) -> np.ndarray:
        """
        Convert raw lidar data to 359 rays (1° resolution).
        
        Args:
            ranges: Raw distance measurements
            angles: Raw angle measurements in radians
            
        Returns:
            Array of 359 distances, one for each degree from 0° to 358°
        """
        # Create 359 rays from 0° to 358° (1° resolution)
        ray_angles = np.linspace(0, 2*np.pi, 359, endpoint=False)  # 0° to 358°
        ray_distances = np.full(359, self.lidar_processor.max_distance, dtype=np.float32)
        
        # 确保输入是numpy数组
        ranges = np.array(ranges, dtype=np.float32)
        angles = np.array(angles, dtype=np.float32)
        
        # Ensure ranges and angles have the same length
        if len(ranges) != len(angles):
            min_len = min(len(ranges), len(angles))
            ranges = ranges[:min_len]
            angles = angles[:min_len]
        
        # Normalize angles to [0, 2π]
        normalized_angles = np.mod(angles, 2*np.pi)
        
        # 改进的角度映射算法 - 与测试代码同步
        for i, ray_angle in enumerate(ray_angles):
            # 计算角度差
            angle_diff = np.abs(normalized_angles - ray_angle)
            # Handle wrap-around at 0°/360°
            angle_diff = np.minimum(angle_diff, 2*np.pi - angle_diff)
            
            # 扩大搜索范围到2度，提高匹配率
            mask = angle_diff < 0.0349  # 2度 ≈ 0.0349 rad
            
            if np.any(mask):
                # 使用最小距离（最近障碍物）
                ray_distances[i] = np.min(ranges[mask])
            else:
                # 如果没有找到匹配的点，尝试更宽的搜索范围
                wide_mask = angle_diff < 0.0873  # 5度
                if np.any(wide_mask):
                    ray_distances[i] = np.min(ranges[wide_mask])
                # 如果仍然没有找到，保持最大距离
        
        return ray_distances
    
    def print_lidar_8_directions(self, lidar_ranges_359: np.ndarray):
        """Print 8-direction lidar summary."""
        # Show 8 directions (every 45°)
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
            distance = lidar_ranges_359[idx]
            status = "🟢" if distance > 2.0 else "🟡" if distance > 1.0 else "🔴"
            print(f"      {status} {name:12s} ({angle:3d}°): {distance:.2f}m")
    
    def print_lidar_data(self, lidar_ranges_359: np.ndarray):
        """Print 359-dimensional raw lidar data summary."""
        print(f"📡 Lidar Raw 360° (359 rays):")
        
        # Summary statistics
        print(f"   Min: {np.min(lidar_ranges_359):.2f}m, Max: {np.max(lidar_ranges_359):.2f}m, Mean: {np.mean(lidar_ranges_359):.2f}m")
        
        # Show 8 directions (every 45°)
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
        
        print("   8-Direction Summary:")
        for angle, name in directions:
            idx = angle % 359
            distance = lidar_ranges_359[idx]
            status = "🟢" if distance > 2.0 else "🟡" if distance > 1.0 else "🔴"
            print(f"      {status} {name:12s} ({angle:3d}°): {distance:.2f}m")
    
    def step(self) -> Tuple[float, float, float]:
        """
        Execute one control step.
        
        Returns:
            (vx, vy, vyaw) velocity commands
        """
        # Get current state
        state = self.robot.get_state()
        
        # Construct observation (369 dims)
        obs = self._construct_observation(state)
        
        # Inference (policy will encode lidar internally)
        with torch.no_grad():
            action = self.policy(obs)
        
        # Extract velocity commands
        vx = action[0, 0].item()
        vy = action[0, 1].item()
        vyaw = action[0, 2].item()
        
        # Clip to safe ranges
        vx = np.clip(vx, -0.3, 0.3)
        vy = np.clip(vy, -0.15, 0.15)
        vyaw = np.clip(vyaw, -0.1, 0.1)
        
        # Send command
        self.robot.send_velocity_command(vx, vy, vyaw)
        
        return vx, vy, vyaw
    
    def check_goal_reached(self, threshold: float = 0.3) -> bool:
        """Check if goal is reached."""
        if self.current_goal is None:
            return False
        
        state = self.robot.get_state()
        relative_goal = self._compute_relative_goal(state)
        
        distance = np.linalg.norm(relative_goal[:2])
        return bool(distance < threshold)
    
    def print_status(self):
        """Print current status."""
        state = self.robot.get_state()
        
        # Get position estimates
        fused_pos = self.robot.get_fused_position()
        odom_pos = self.robot.odometry_position
        
        print(f"\n{'='*60}")
        print(f"📍 Fused Position: x={fused_pos[0]:.2f}, y={fused_pos[1]:.2f}, yaw={np.degrees(fused_pos[2]):.1f}°")
        print(f"📊 Odometry: x={odom_pos[0]:.2f}, y={odom_pos[1]:.2f}, yaw={np.degrees(odom_pos[2]):.1f}°")
        print(f"🏃 Velocity: vx={state.vel_x:.2f}, vy={state.vel_y:.2f}, vz={state.vel_z:.2f}")
        print(f"🔄 Ang Vel: wx={state.omega_x:.2f}, wy={state.omega_y:.2f}, wz={state.omega_z:.2f}")
        
        if self.current_goal is not None:
            relative_goal = self._compute_relative_goal(state)
            distance = np.linalg.norm(relative_goal[:2])
            print(f"🎯 Goal: x={self.current_goal.x:.2f}, y={self.current_goal.y:.2f}, yaw={np.degrees(self.current_goal.yaw):.1f}°")
            print(f"📏 Distance to goal: {distance:.2f}m")
            print(f"🔺 Relative: dx={relative_goal[0]:.2f}, dy={relative_goal[1]:.2f}, dyaw={np.degrees(relative_goal[2]):.1f}°")
        else:
            print(f"🎯 Goal: None")
        
        print(f"📡 Lidar: {'Enabled (Livox, 360°, 359 rays)' if self.robot.use_lidar else 'Disabled'}")
        print(f"{'='*60}\n")


def main():
    parser = argparse.ArgumentParser(description="Deploy MLP navigation policy on Unitree Go2")
    parser.add_argument(
        "network_interface",
        type=str,
        help="Network interface name (e.g., eth0, enp2s0, wlan0)",
    )
    parser.add_argument(
        "--policy",
        type=str,
        default="/home/wu/IsaacLab/logs/rsl_rl/unitree_go2_navigation_mlp/2025-10-23_10-17-22/exported/policy_with_encoder.pt",
        help="Path to trained MLP policy (.pt file)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "cuda"],
        help="Device to run policy inference",
    )
    parser.add_argument(
        "--rate",
        type=float,
        default=10.0,
        help="Control loop rate (Hz)",
    )
    parser.add_argument(
        "--goal-threshold",
        type=float,
        default=0.3,
        help="Goal reached threshold (meters)",
    )
    parser.add_argument(
        "--no-lidar",
        action="store_true",
        help="Disable lidar sensor",
    )
    parser.add_argument(
        "--max-lidar-distance",
        type=float,
        default=30.0,
        help="Maximum lidar distance (meters)",
    )
    
    args = parser.parse_args()
    
    print("="*60)
    print("🤖 Unitree Go2 Navigation Deployment (MLP Version)")
    print("="*60)
    print(f"🔌 Network Interface: {args.network_interface}")
    print(f"📦 Policy: {args.policy}")
    print(f"💻 Device: {args.device}")
    print(f"⚡ Control Rate: {args.rate} Hz")
    print(f"🎯 Goal Threshold: {args.goal_threshold} m")
    print(f"📡 Lidar: {'Disabled' if args.no_lidar else f'Enabled (Livox only, 360°, max {args.max_lidar_distance}m)'}")
    print("="*60)
    
    # Initialize controller
    controller = NavigationController(
        policy_path=args.policy,
        network_interface=args.network_interface,
        device=args.device,
        use_lidar=not args.no_lidar,
        max_lidar_distance=args.max_lidar_distance,
    )
    
    try:
        # Start controller
        controller.start()
        
        print("\n📝 Manual Goal Input Mode")
        print("Enter goal coordinates in world frame (relative to start position)")
        print("Format: x y yaw")
        print("Example: 5.0 2.0 1.57  (go to x=5m, y=2m, yaw=90°)")
        print("Type 'q' to quit\n")
        
        dt = 1.0 / args.rate
        
        while True:
            # Check for new goal input
            print("\n🎯 Enter goal (x y yaw) or 'status' or 'q': ", end='', flush=True)
            
            goal_set = controller.current_goal is not None
            
            if not goal_set:
                # Wait for goal input
                user_input = input().strip()
                if user_input.lower() == 'q':
                    break
                elif user_input.lower() == 'status':
                    controller.print_status()
                    continue
                
                try:
                    parts = user_input.split()
                    if len(parts) == 3:
                        x, y, yaw = map(float, parts)
                        controller.set_goal(x, y, yaw)
                    else:
                        print("❌ Invalid input. Use: x y yaw")
                        continue
                except ValueError:
                    print("❌ Invalid numbers")
                    continue
            
            # Execute navigation
            print("\n🚀 Navigating to goal...")
            print("Press Ctrl+C to stop and set new goal\n")
            
            try:
                while not controller.check_goal_reached(args.goal_threshold):
                    # Control step
                    vx, vy, vyaw = controller.step()
                    
                    # Get current distance to goal
                    if controller.current_goal is not None:
                        state = controller.robot.get_state()
                        relative_goal = controller._compute_relative_goal(state)
                        distance_to_goal = np.linalg.norm(relative_goal[:2])
                        
                        # Print status every 2 seconds
                        if int(time.time() * args.rate) % (int(args.rate) * 2) == 0:
                            fused_pos = controller.robot.get_fused_position()
                            print(f"⚡ Command: vx={vx:.2f}, vy={vy:.2f}, vyaw={vyaw:.2f}")
                            print(f"📍 Position: x={fused_pos[0]:.2f}, y={fused_pos[1]:.2f}, yaw={np.degrees(fused_pos[2]):.1f}°")
                            print(f"📏 Distance to goal: {distance_to_goal:.2f}m")
                            
                            # Progress bar
                            max_distance = 10.0
                            progress = max(0, min(1.0, 1.0 - distance_to_goal / max_distance))
                            bar_length = 20
                            filled_length = int(bar_length * progress)
                            bar = "█" * filled_length + "░" * (bar_length - filled_length)
                            print(f"📊 Progress: [{bar}] {progress*100:.1f}%")
                            
                            # Print lidar data every 1 second
                            if int(time.time()) % 1 == 0:
                                lidar_data = controller.get_lidar_raw_360(state)
                                controller.print_lidar_8_directions(lidar_data)
                    
                    time.sleep(dt)
                
                # Goal reached
                print("\n✅ Goal reached!")
                controller.robot.send_velocity_command(0.0, 0.0, 0.0)
                controller.current_goal = None
                controller.print_status()
                
            except KeyboardInterrupt:
                print("\n⏸️  Navigation interrupted")
                controller.robot.send_velocity_command(0.0, 0.0, 0.0)
                controller.current_goal = None
                continue
    
    except KeyboardInterrupt:
        print("\n\n🛑 Shutting down...")
    
    finally:
        # Clean shutdown
        controller.stop()
        print("👋 Goodbye!")


if __name__ == "__main__":
    main()

