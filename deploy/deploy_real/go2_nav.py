#!/usr/bin/env python3
"""
Real-world deployment script for navigation policy on Unitree Go2.

This script:
1. Loads the trained high-level navigation policy
2. Reads sensor data from Unitree SDK2
3. Constructs observation vector (23 dims)
4. Infers velocity commands (vx, vy, vyaw)
5. Sends commands to low-level controller

Author: AI Assistant
Date: 2025-10-09
"""

import torch
import numpy as np
import time
import threading
import struct
from dataclasses import dataclass
from typing import Optional, Tuple
import argparse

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
    
    # Lidar scan (distances in meters)
    lidar_ranges: Optional[np.ndarray] = None
    lidar_angles: Optional[np.ndarray] = None


class LidarProcessor:
    """Convert lidar scan to obstacle proximity sectors."""
    
    def __init__(
        self,
        front_sectors: int = 10,
        rear_sectors: int = 4,
        max_distance: float = 4.0,
    ):
        self.front_sectors = front_sectors
        self.rear_sectors = rear_sectors
        self.max_distance = max_distance
        self.total_sectors = front_sectors + rear_sectors
        
    def process(self, ranges: np.ndarray, angles: np.ndarray) -> np.ndarray:
        """Convert lidar scan to sector-based proximity representation."""
        if ranges is None or len(ranges) == 0:
            return np.ones(self.total_sectors, dtype=np.float32)
        
        # Clean data
        ranges = np.where(np.isinf(ranges), self.max_distance, ranges)
        ranges = np.clip(ranges, 0.0, self.max_distance)
        
        # Initialize sector distances
        sector_distances = np.full(self.total_sectors, self.max_distance, dtype=np.float32)
        
        # Process front sectors ([-π/2, π/2])
        front_mask = (angles >= -np.pi/2) & (angles <= np.pi/2)
        if np.any(front_mask):
            front_angles = angles[front_mask]
            front_ranges = ranges[front_mask]
            sector_size = np.pi / self.front_sectors
            sector_indices = ((front_angles + np.pi/2) / sector_size).astype(int)
            sector_indices = np.clip(sector_indices, 0, self.front_sectors - 1)
            
            for i in range(self.front_sectors):
                mask = sector_indices == i
                if np.any(mask):
                    sector_distances[i] = np.min(front_ranges[mask])
        
        # Process rear sectors
        rear_mask = ~front_mask
        if np.any(rear_mask):
            rear_angles = angles[rear_mask]
            rear_ranges = ranges[rear_mask]
            sector_size = np.pi / self.rear_sectors
            
            # Left rear
            left_mask = rear_angles < 0
            if np.any(left_mask):
                left_angles = rear_angles[left_mask]
                left_ranges = rear_ranges[left_mask]
                sector_indices = ((left_angles + np.pi) / sector_size).astype(int)
                sector_indices = np.clip(sector_indices, 0, self.rear_sectors//2 - 1)
                
                for i in range(self.rear_sectors//2):
                    mask = sector_indices == i
                    if np.any(mask):
                        sector_distances[self.front_sectors + i] = np.min(left_ranges[mask])
            
            # Right rear
            right_mask = rear_angles > 0
            if np.any(right_mask):
                right_angles = rear_angles[right_mask]
                right_ranges = rear_ranges[right_mask]
                sector_indices = ((right_angles - np.pi/2) / sector_size).astype(int)
                sector_indices = np.clip(sector_indices, 0, self.rear_sectors - self.rear_sectors//2 - 1)
                
                for i in range(self.rear_sectors - self.rear_sectors//2):
                    mask = sector_indices == i
                    if np.any(mask):
                        sector_distances[self.front_sectors + self.rear_sectors//2 + i] = np.min(right_ranges[mask])
        
        # Normalize to [0, 1]
        return np.clip(sector_distances / self.max_distance, 0.0, 1.0)


class UnitreeGo2Interface:
    """Interface to Unitree Go2 robot via SDK2."""
    
    def __init__(self, use_lidar: bool = True, network_interface: str = "enp4s0"):
        self.use_lidar = use_lidar
        self.state = RobotState()
        self.running = False
        self.sport_state_msg = None
        self.sport_client = None
        self.lidar_state_msg = None
        self.lidar_pointcloud_msg = None
        
        # Enhanced position tracking
        self.odometry_position = np.array([0.0, 0.0, 0.0])  # [x, y, yaw] from odometry
        self.imu_position = np.array([0.0, 0.0, 0.0])      # [x, y, yaw] from IMU integration
        self.fused_position = np.array([0.0, 0.0, 0.0])    # [x, y, yaw] fused estimate
        self.last_imu_time = time.time()
        self.initial_quat = None
        
        if not SDK_AVAILABLE:
            print("⚠️  Running in simulation mode (no SDK)")
            return
        
        # Initialize SDK
        print(f"🔧 Initializing Unitree SDK2 on interface: {network_interface}")
        ChannelFactoryInitialize(0, network_interface)
        
        # Initialize SportClient (following official example pattern)
        print("🔧 Setting up SportClient...")
        self.sport_client = SportClient()
        self.sport_client.SetTimeout(10.0)
        self.sport_client.Init()  # Don't check return value, following official example
        
        # Initialize sensor data subscribers
        print("🔧 Setting up sensor data subscribers...")
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_
        
        # Low state subscriber (more reliable for sensor data)
        self.low_state_sub = ChannelSubscriber("rt/lowstate", LowState_)
        ret = self.low_state_sub.Init(self._low_state_handler, 10)
        if ret != 0:
            print(f"⚠️  LowState subscriber failed with code: {ret}")
        else:
            print("✅ LowState subscriber initialized")
        
        # Sport mode state subscriber (following official example pattern)
        self.sport_state_sub = ChannelSubscriber("rt/sportmodestate", SportModeState_)
        self.sport_state_sub.Init(self._sport_state_handler, 10)  # Don't check return value, following official example
        print("✅ SportModeState subscriber initialized")
        
        # Lidar state subscriber
        if self.use_lidar:
            # Lidar state subscriber
            try:
                self.lidar_state_sub = ChannelSubscriber("rt/utlidar/state", LidarState_)
                self.lidar_state_sub.Init(self._lidar_state_handler, 10)
                print("✅ LidarState subscriber initialized on rt/utlidar/state")
            except Exception as e:
                print(f"⚠️  LidarState subscriber failed: {e}")
            
            # Lidar point cloud subscriber (using correct topic name)
            try:
                self.lidar_pointcloud_sub = ChannelSubscriber("rt/utlidar/cloud", PointCloud2_)
                self.lidar_pointcloud_sub.Init(self._lidar_pointcloud_handler, 10)
                print("✅ LidarPointCloud subscriber initialized on rt/utlidar/cloud")
            except Exception as e:
                print(f"⚠️  LidarPointCloud subscriber failed: {e}")
        
        print("✅ SportClient and sensors initialized successfully")
        
        # Test SportModeState subscription
        print("🧪 Testing SportModeState subscription...")
        test_timeout = 3.0
        test_start = time.time()
        while self.sport_state_msg is None and (time.time() - test_start) < test_timeout:
            time.sleep(0.1)
            if int((time.time() - test_start) * 2) % 2 == 0:  # Print every 0.5 seconds
                print(f"⏳ Waiting for SportModeState... ({time.time() - test_start:.1f}s)")
        
        if self.sport_state_msg is not None:
            print("✅ SportModeState subscription test passed")
        else:
            print("⚠️  SportModeState subscription test failed")
            print("💡 SportModeState subscription will be tested during operation")
    
    def _low_state_handler(self, msg):
        """Callback for low state messages (primary sensor data source)."""
        self.low_state_msg = msg
        # Process sensor data immediately
        self._read_sensor_data_from_lowstate()
    
    def _sport_state_handler(self, msg: SportModeState_):
        """Callback for sport mode state messages."""
        self.sport_state_msg = msg
        
        # Reduce debug output frequency
        if hasattr(self, '_sport_debug_counter'):
            self._sport_debug_counter += 1
        else:
            self._sport_debug_counter = 0
        
        # Debug output removed to avoid spam
        
        # Process sensor data immediately
        self._read_sensor_data()
    
    def _lidar_state_handler(self, msg: LidarState_):
        """Callback for lidar state messages."""
        self.lidar_state_msg = msg
    
    def _lidar_pointcloud_handler(self, msg: PointCloud2_):
        """Callback for lidar point cloud messages."""
        self.lidar_pointcloud_msg = msg
        self._process_lidar_pointcloud(msg)
    
    def _process_lidar_pointcloud(self, msg: PointCloud2_):
        """Process lidar point cloud data and convert to ranges/angles."""
        if len(msg.data) == 0:
            return
        
        try:
            # Convert data to bytes if it's a list
            if isinstance(msg.data, list):
                data_bytes = bytes(msg.data)
            else:
                data_bytes = msg.data
            
            # Convert point cloud data to numpy array
            point_step = msg.point_step
            num_points = len(data_bytes) // point_step
            
            # Extract x, y coordinates and calculate ranges/angles
            ranges = []
            angles = []
            
            for i in range(num_points):
                offset = i * point_step
                if offset + 8 < len(data_bytes):  # Need at least 8 bytes for x, y
                    # Extract x, y coordinates (assuming little-endian float32)
                    x = struct.unpack('<f', data_bytes[offset:offset+4])[0]
                    y = struct.unpack('<f', data_bytes[offset+4:offset+8])[0]
                    
                    # Filter out invalid points (NaN, inf, or too far)
                    if np.isfinite(x) and np.isfinite(y) and abs(x) < 10.0 and abs(y) < 10.0:
                        # Calculate range and angle
                        range_val = np.sqrt(x*x + y*y)
                        angle_val = np.arctan2(y, x)
                        
                        # Filter reasonable ranges (0.1m to 10m)
                        if 0.1 <= range_val <= 10.0:
                            ranges.append(range_val)
                            angles.append(angle_val)
            
            # Update robot state with lidar data
            if ranges and angles:
                self.state.lidar_ranges = np.array(ranges, dtype=np.float32)
                self.state.lidar_angles = np.array(angles, dtype=np.float32)
            
        except Exception as e:
            # Silent error handling - no console output
            pass
    
    def _read_sensor_data(self):
        """Read and process sensor data from SportModeState."""
        if not SDK_AVAILABLE or self.sport_state_msg is None:
            return
        
        try:
            sport_state = self.sport_state_msg
            
            # Update robot state with sensor data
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
            
            # Update position estimates using SportModeState data
            self._update_position_estimates_from_data()
            
            # Debug: Print sensor data occasionally (reduced frequency)
            if hasattr(self, '_debug_counter'):
                self._debug_counter += 1
            else:
                self._debug_counter = 0
            
            # Debug output removed to avoid spam
            
        except Exception as e:
            print(f"⚠️  Sensor read error: {e}")
    
    def _read_sensor_data_from_lowstate(self):
        """Read and process sensor data from LowState (more reliable)."""
        if not SDK_AVAILABLE or not hasattr(self, 'low_state_msg') or self.low_state_msg is None:
            return
        
        try:
            low_state = self.low_state_msg
            
            # Update robot state with sensor data from LowState
            # Note: LowState doesn't have position/velocity directly, but has IMU data
            self.state.quat_w = low_state.imu_state.quaternion[0]
            self.state.quat_x = low_state.imu_state.quaternion[1]
            self.state.quat_y = low_state.imu_state.quaternion[2]
            self.state.quat_z = low_state.imu_state.quaternion[3]
            
            self.state.omega_x = low_state.imu_state.gyroscope[0]
            self.state.omega_y = low_state.imu_state.gyroscope[1]
            self.state.omega_z = low_state.imu_state.gyroscope[2]
            
            # SportModeState data is already processed in _sport_state_handler
            
            # Debug: Print sensor data occasionally
            if hasattr(self, '_debug_counter'):
                self._debug_counter += 1
            else:
                self._debug_counter = 0
            
            # Debug output removed to avoid spam
            
        except Exception as e:
            print(f"⚠️  LowState sensor read error: {e}")
    
    def _get_position_from_sport_client(self):
        """Get position data using SportModeState (SportClient.GetState() removed)."""
        # SportModeState data is already processed in _sport_state_handler
        # No need for SportClient.GetState() calls
        pass
    
    def _update_position_estimates_from_data(self):
        """Update position estimates using current sensor data."""
        # Use current sensor data for position
        self.odometry_position[0] = self.state.pos_x
        self.odometry_position[1] = self.state.pos_y
        self.odometry_position[2] = self._get_yaw_from_quat(self.state)
        
        # For now, use odometry as fused position
        self.fused_position = self.odometry_position.copy()
    
    def _update_position_estimates(self, sport_state):
        """Update position estimates using multiple sensor sources."""
        current_time = time.time()
        dt = current_time - self.last_imu_time
        self.last_imu_time = current_time
        
        if dt > 0.1:  # Limit dt
            dt = 0.1
        
        # 1. Odometry position (from robot's built-in odometry)
        self.odometry_position[0] = sport_state.position[0]
        self.odometry_position[1] = sport_state.position[1]
        self.odometry_position[2] = self._get_yaw_from_quat(self.state)
        
        # 2. IMU-based position integration
        if self.initial_quat is None:
            self.initial_quat = np.array(sport_state.imu_state.quaternion)
        
        # Get current quaternion
        current_quat = np.array(sport_state.imu_state.quaternion)
        
        # Calculate relative rotation from initial orientation
        relative_quat = self._quat_multiply(
            self._quat_conjugate(self.initial_quat), 
            current_quat
        )
        
        # Convert to yaw angle
        yaw = self._quat_to_yaw(relative_quat)
        self.imu_position[2] = yaw
        
        # Integrate velocity for position (in world frame)
        vx_world = sport_state.velocity[0] * np.cos(yaw) - sport_state.velocity[1] * np.sin(yaw)
        vy_world = sport_state.velocity[0] * np.sin(yaw) + sport_state.velocity[1] * np.cos(yaw)
        
        self.imu_position[0] += vx_world * dt
        self.imu_position[1] += vy_world * dt
        
        # 3. Sensor fusion (simple weighted average)
        # Weight odometry more for position, IMU more for orientation
        alpha_pos = 0.7  # Weight for odometry position
        alpha_yaw = 0.3   # Weight for odometry yaw
        
        self.fused_position[0] = alpha_pos * self.odometry_position[0] + (1-alpha_pos) * self.imu_position[0]
        self.fused_position[1] = alpha_pos * self.odometry_position[1] + (1-alpha_pos) * self.imu_position[1]
        self.fused_position[2] = alpha_yaw * self.odometry_position[2] + (1-alpha_yaw) * self.imu_position[2]
        
        # Normalize yaw
        self.fused_position[2] = self._normalize_angle(self.fused_position[2])
    
    def _quat_multiply(self, q1, q2):
        """Multiply two quaternions."""
        w1, x1, y1, z1 = q1
        w2, x2, y2, z2 = q2
        
        w = w1*w2 - x1*x2 - y1*y2 - z1*z2
        x = w1*x2 + x1*w2 + y1*z2 - z1*y2
        y = w1*y2 - x1*z2 + y1*w2 + z1*x2
        z = w1*z2 + x1*y2 - y1*x2 + z1*w2
        
        return np.array([w, x, y, z])
    
    def _quat_conjugate(self, q):
        """Get quaternion conjugate."""
        return np.array([q[0], -q[1], -q[2], -q[3]])
    
    def _quat_to_yaw(self, q):
        """Convert quaternion to yaw angle."""
        w, x, y, z = q
        return np.arctan2(2*(w*z + x*y), 1 - 2*(y**2 + z**2))
    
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
        """Get the fused position estimate."""
        # If we don't have sensor data, fall back to simple integration
        if not SDK_AVAILABLE:
            return np.array([0.0, 0.0, 0.0])
        
        # Try SportModeState data first
        if hasattr(self, 'sport_state_msg') and self.sport_state_msg is not None:
            sport_state = self.sport_state_msg
            yaw = self._get_yaw_from_quat(self.state)
            return np.array([
                sport_state.position[0],
                sport_state.position[1], 
                yaw
            ])
        
        # SportModeState is working, no need for SportClient.GetState() backup
        
        # Fallback to current state data
        return np.array([
            self.state.pos_x,
            self.state.pos_y, 
            self._get_yaw_from_quat(self.state)
        ])
    
    def start(self):
        """Start the interface (SportClient handles state internally)."""
        if not SDK_AVAILABLE or self.sport_client is None:
            print("⚠️  Running in simulation mode")
            return
        
        # Ensure robot is in balanced stand mode (following official example pattern)
        print("🔧 Setting robot to balanced stand mode...")
        self.sport_client.BalanceStand()  # Don't check return value, following official example
        print("✅ Robot in balanced stand mode")
        
        # Wait for SportModeState data
        print("⏳ Waiting for SportModeState data...")
        timeout = 10.0
        start_time = time.time()
        
        while self.sport_state_msg is None:
            if time.time() - start_time > timeout:
                print("⚠️  No SportModeState data received, using simulation mode")
                break
            time.sleep(0.1)
        
        if self.sport_state_msg is not None:
            print("✅ SportModeState data received")
            # Print initial position
            pos = self.get_fused_position()
            print(f"📍 Initial position: x={pos[0]:.2f}, y={pos[1]:.2f}, yaw={np.degrees(pos[2]):.1f}°")
        else:
            print("⚠️  No SportModeState data available, using simulation mode")
        
        self.running = True
        print("🚀 Interface started")
        
    def stop(self):
        """Stop the interface."""
        if self.sport_client is not None:
            # Stop movement (following official example pattern)
            self.sport_client.StopMove()  # Don't check return value, following official example
            print("🛑 Movement stopped")
        
        self.running = False
        print("🛑 Interface stopped")
    
    def send_velocity_command(self, vx: float, vy: float, vyaw: float):
        """
        Send velocity command to robot using SportClient.Move.
        
        Args:
            vx: Forward velocity (m/s) - range [-0.6, 0.6]
            vy: Lateral velocity (m/s) - range [-0.4, 0.4] 
            vyaw: Yaw rate (rad/s) - range [-0.8, 0.8]
        """
        if not SDK_AVAILABLE or self.sport_client is None:
            print(f"[SIM] Command: vx={vx:.2f}, vy={vy:.2f}, vyaw={vyaw:.2f}")
            return
        
        try:
            # Clip velocities to SDK limits
            vx_clipped = np.clip(vx, -0.6, 0.6)
            vy_clipped = np.clip(vy, -0.4, 0.4)
            vyaw_clipped = np.clip(vyaw, -0.8, 0.8)
            
            # Use SportClient.Move function (following official example pattern)
            self.sport_client.Move(vx_clipped, vy_clipped, vyaw_clipped)  # Don't check return value, following official example
            
            # Reduce Move command output frequency
            if hasattr(self, '_move_debug_counter'):
                self._move_debug_counter += 1
            else:
                self._move_debug_counter = 0
            
            # Only print every 10 Move commands (about every 1 second at 10Hz)
            if self._move_debug_counter % 10 == 0:
                print(f"✅ Move: vx={vx_clipped:.2f}, vy={vy_clipped:.2f}, vyaw={vyaw_clipped:.2f}")
                
        except Exception as e:
            print(f"❌ Command send error: {e}")
    
    def get_state(self) -> RobotState:
        """Get current robot state."""
        return self.state


class NavigationController:
    """High-level navigation controller."""
    
    def __init__(
        self,
        policy_path: str,
        network_interface: str = "eth0",
        device: str = "cpu",
        use_lidar: bool = True,
    ):
        self.device = torch.device(device)
        
        # Load policy
        print(f"📦 Loading navigation policy from: {policy_path}")
        self.policy = torch.jit.load(policy_path, map_location=self.device)
        self.policy.eval()
        print("✅ Policy loaded successfully")
        
        # Initialize components
        self.lidar_processor = LidarProcessor(
            front_sectors=10,
            rear_sectors=4,
            max_distance=4.0,
        )
        
        self.robot = UnitreeGo2Interface(
            use_lidar=use_lidar,
            network_interface=network_interface
        )
        
        # Navigation state
        self.current_goal: Optional[NavigationGoal] = None
        self.initial_position: Optional[Tuple[float, float, float]] = None
        
        # Position tracking now handled by sensor fusion in robot interface
        self.last_position_update = time.time()
        
    def start(self):
        """Start the controller."""
        self.robot.start()
        time.sleep(1.0)  # Wait for robot to stabilize
        
        # For simulation mode, use default initial position
        if not SDK_AVAILABLE:
            self.initial_position = (0.0, 0.0, 0.0)
            print(f"📍 Initial position (simulation): x=0.0, y=0.0, yaw=0.0")
        else:
            # In real mode, we would need to get actual robot state
            # For now, assume starting at origin
            self.initial_position = (0.0, 0.0, 0.0)
            print(f"📍 Initial position (real robot): x=0.0, y=0.0, yaw=0.0")
        
    def stop(self):
        """Stop the controller."""
        self.robot.send_velocity_command(0.0, 0.0, 0.0)
        self.robot.stop()
        
    def set_goal(self, x: float, y: float, yaw: float):
        """
        Set navigation goal in world frame.
        
        Args:
            x: Target x position (meters)
            y: Target y position (meters)
            yaw: Target yaw angle (radians)
        """
        self.current_goal = NavigationGoal(x=x, y=y, yaw=yaw)
        
        # Calculate initial distance to goal
        state = self.robot.get_state()
        relative_goal = self._compute_relative_goal(state)
        initial_distance = np.linalg.norm(relative_goal[:2])
        
        print(f"🎯 New goal: x={x:.2f}, y={y:.2f}, yaw={np.degrees(yaw):.1f}°")
        print(f"📏 Initial distance to goal: {initial_distance:.2f}m")
        
    def _get_yaw_from_quat(self, state: RobotState) -> float:
        """Extract yaw angle from quaternion."""
        # Convert quaternion to yaw
        # yaw = atan2(2(w*z + x*y), 1 - 2(y^2 + z^2))
        w, x, y, z = state.quat_w, state.quat_x, state.quat_y, state.quat_z
        yaw = np.arctan2(2*(w*z + x*y), 1 - 2*(y**2 + z**2))
        return yaw
    
    def _compute_relative_goal(self, state: RobotState) -> np.ndarray:
        """
        Compute goal position relative to robot base frame.
        
        Returns:
            [delta_x, delta_y, delta_yaw] in base frame
        """
        if self.current_goal is None:
            return np.zeros(3, dtype=np.float32)
        
        # Goal in world frame
        goal_x_w = self.current_goal.x
        goal_y_w = self.current_goal.y
        goal_yaw_w = self.current_goal.yaw
        
        # Use fused position estimate from sensors
        fused_pos = self.robot.get_fused_position()
        robot_x_w = fused_pos[0]
        robot_y_w = fused_pos[1]
        robot_yaw_w = fused_pos[2]
        
        # Debug: Print position info
        if hasattr(self, '_debug_counter'):
            self._debug_counter += 1
        else:
            self._debug_counter = 0
        
        # Debug output removed to avoid spam
        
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
        Construct observation vector for policy.
        
        Observation structure (24 dims total):
        - pose_command (4): [x, y, z, heading] in base frame
          * x: 目标X坐标 (m), 正值=前方, 负值=后方
          * y: 目标Y坐标 (m), 正值=左侧, 负值=右侧  
          * z: 目标Z坐标 (m), 2D导航中固定为0
          * heading: 目标朝向 (rad), 范围[-π,π], 0=保持当前朝向
        - base_lin_vel (3): [vx, vy, vz]
        - base_ang_vel (3): [wx, wy, wz]
        - obstacle_proximity (14): [front_10_sectors, rear_4_sectors]
        
        Returns:
            Observation tensor (1, 24)
        """
        obs_list = []
        
        # 1. Pose command (4 dims): [x, y, z, heading] in base frame
        relative_goal = self._compute_relative_goal(state)
        # Add z coordinate (height) - typically 0 for 2D navigation
        z_coord = 0.0  # Fixed height for 2D navigation
        pose_command = np.array([relative_goal[0], relative_goal[1], z_coord, relative_goal[2]], dtype=np.float32)
        obs_list.append(pose_command)
        
        # 2. Base linear velocity (3 dims) - use state or default to zero
        lin_vel = np.array([state.vel_x, state.vel_y, state.vel_z], dtype=np.float32)
        obs_list.append(lin_vel)
        
        # 3. Base angular velocity (3 dims) - use state or default to zero
        ang_vel = np.array([state.omega_x, state.omega_y, state.omega_z], dtype=np.float32)
        obs_list.append(ang_vel)
        
        # 4. Obstacle proximity (14 dims) - process lidar data if available
        # Get lidar proximity data
        proximity = self.get_lidar_proximity(state)
        obs_list.append(proximity)
        
        # Concatenate all observations
        obs = np.concatenate(obs_list)
        
        # Convert to torch tensor
        obs_tensor = torch.from_numpy(obs).float().unsqueeze(0).to(self.device)
        
        return obs_tensor
    
    def print_lidar_data(self, proximity: np.ndarray):
        """Print 14-dimensional lidar proximity data."""
        print(f"📡 Lidar Proximity (14 sectors):")
        
        # Front sectors (0-9) - more detailed
        front_sectors = proximity[:10]
        print(f"   Front (0-9):  [{', '.join([f'{x:.2f}' for x in front_sectors])}]")
        
        # Rear sectors (10-13) - less detailed
        rear_sectors = proximity[10:]
        print(f"   Rear (10-13): [{', '.join([f'{x:.2f}' for x in rear_sectors])}]")
        
        # Summary statistics
        print(f"   Min: {np.min(proximity):.3f}, Max: {np.max(proximity):.3f}, Mean: {np.mean(proximity):.3f}")
        
        # Visual representation
        visual = ""
        for i, val in enumerate(proximity):
            if val > 0.8:
                visual += "🟢"  # Safe (far)
            elif val > 0.5:
                visual += "🟡"  # Medium
            elif val > 0.2:
                visual += "🟠"  # Close
            else:
                visual += "🔴"  # Danger (very close)
        print(f"   Visual: {visual}")
    
    def step(self) -> Tuple[float, float, float]:
        """
        Execute one control step.
        
        Returns:
            (vx, vy, vyaw) velocity commands
        """
        # Get current state
        state = self.robot.get_state()
        
        # Construct observation
        obs = self._construct_observation(state)
        
        # Inference
        with torch.no_grad():
            action = self.policy(obs)
        
        # Extract velocity commands
        vx = action[0, 0].item()
        vy = action[0, 1].item()
        vyaw = action[0, 2].item()
        
        # Clip to safe ranges (as defined in training)
        vx = np.clip(vx, -0.5, 0.5)
        vy = np.clip(vy, -0.2, 0.2)
        vyaw = np.clip(vyaw, -0.1, 0.1)
        
        # Send command
        self.robot.send_velocity_command(vx, vy, vyaw)
        
        # SportModeState data is already updating position in _sport_state_handler
        # No need for additional position updates
        
        return vx, vy, vyaw
    
    def get_lidar_proximity(self, state: RobotState) -> np.ndarray:
        """Get lidar proximity data for current state."""
        if self.robot.use_lidar and state.lidar_ranges is not None and state.lidar_angles is not None:
            return self.lidar_processor.process(state.lidar_ranges, state.lidar_angles)
        else:
            # No lidar data, assume all safe
            return np.ones(14, dtype=np.float32)
    
    
    def _update_position_from_sport_client(self):
        """Update position using SportModeState data (SportClient.GetState() has issues)."""
        # SportModeState is already updating position data in _sport_state_handler
        # No need for additional SportClient.GetState() calls
        pass
    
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
        imu_pos = self.robot.imu_position
        
        print(f"\n{'='*60}")
        print(f"📍 Fused Position: x={fused_pos[0]:.2f}, y={fused_pos[1]:.2f}, yaw={np.degrees(fused_pos[2]):.1f}°")
        print(f"📊 Odometry: x={odom_pos[0]:.2f}, y={odom_pos[1]:.2f}, yaw={np.degrees(odom_pos[2]):.1f}°")
        print(f"🧭 IMU: x={imu_pos[0]:.2f}, y={imu_pos[1]:.2f}, yaw={np.degrees(imu_pos[2]):.1f}°")
        print(f"🏃 Velocity: vx={state.vel_x:.2f}, vy={state.vel_y:.2f}, vz={state.vel_z:.2f}")
        print(f"🔄 Ang Vel: wx={state.omega_x:.2f}, wy={state.omega_y:.2f}, wz={state.omega_z:.2f}")
        
        if self.current_goal is not None:
            relative_goal = self._compute_relative_goal(state)
            distance = np.linalg.norm(relative_goal[:2])
            print(f"🎯 Goal: x={self.current_goal.x:.2f}, y={self.current_goal.y:.2f}, yaw={np.degrees(self.current_goal.yaw):.1f}°")
            print(f"📏 Distance to goal: {distance:.2f}m")
            print(f"🔺 Relative: dx={relative_goal[0]:.2f}, dy={relative_goal[1]:.2f}, dyaw={np.degrees(relative_goal[2]):.1f}°")
            
            # Show progress percentage if goal is set
            if distance > 0:
                progress = max(0, min(100, (1.0 - distance / max(distance, 1.0)) * 100))
                print(f"📊 Progress: {progress:.1f}%")
        else:
            print(f"🎯 Goal: None")
        
        print(f"📡 Lidar: {'Enabled' if self.robot.use_lidar else 'Disabled'}")
        print(f"{'='*60}\n")


def main():
    parser = argparse.ArgumentParser(description="Deploy navigation policy on Unitree Go2")
    parser.add_argument(
        "network_interface",
        type=str,
        help="Network interface name (e.g., eth0, enp2s0, wlan0)",
    )
    parser.add_argument(
        "--policy",
        type=str,
        default="/home/wu/IsaacLab/logs/rsl_rl/unitree_go2_navigation/2025-10-05_10-14-43/exported/policy.pt",
        help="Path to trained policy (.pt file)",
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
    
    args = parser.parse_args()
    
    print("="*60)
    print("🤖 Unitree Go2 Navigation Deployment")
    print("="*60)
    print(f"🔌 Network Interface: {args.network_interface}")
    print(f"📦 Policy: {args.policy}")
    print(f"💻 Device: {args.device}")
    print(f"⚡ Control Rate: {args.rate} Hz")
    print(f"🎯 Goal Threshold: {args.goal_threshold} m")
    print(f"📡 Lidar: {'Disabled' if args.no_lidar else 'Enabled'}")
    print("="*60)
    
    # Initialize controller
    controller = NavigationController(
        policy_path=args.policy,
        network_interface=args.network_interface,
        device=args.device,
        use_lidar=not args.no_lidar,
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
            # Check for new goal input (non-blocking)
            print("\n🎯 Enter goal (x y yaw) or 'status' or 'q': ", end='', flush=True)
            
            # Run control loop until goal reached or new input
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
                step_count = 0
                while not controller.check_goal_reached(args.goal_threshold):
                    # Control step
                    vx, vy, vyaw = controller.step()
                    
                    # Get current distance to goal
                    if controller.current_goal is not None:
                        state = controller.robot.get_state()
                        relative_goal = controller._compute_relative_goal(state)
                        distance_to_goal = np.linalg.norm(relative_goal[:2])
                        
                        # Print status every 2 seconds (reduced frequency)
                        if int(time.time() * args.rate) % (int(args.rate) * 2) == 0:
                            fused_pos = controller.robot.get_fused_position()
                            print(f"⚡ Command: vx={vx:.2f}, vy={vy:.2f}, vyaw={vyaw:.2f}")
                            print(f"📍 Fused: x={fused_pos[0]:.2f}, y={fused_pos[1]:.2f}, yaw={np.degrees(fused_pos[2]):.1f}°")
                            print(f"📏 Distance to goal: {distance_to_goal:.2f}m")
                            print(f"🎯 Goal: x={controller.current_goal.x:.2f}, y={controller.current_goal.y:.2f}")
                            
                            # Show progress bar
                            max_distance = 10.0  # Assume max reasonable distance
                            progress = max(0, min(1.0, 1.0 - distance_to_goal / max_distance))
                            bar_length = 20
                            filled_length = int(bar_length * progress)
                            bar = "█" * filled_length + "░" * (bar_length - filled_length)
                            print(f"📊 Progress: [{bar}] {progress*100:.1f}%")
                            
                            # Print lidar data every 1 second
                            if int(time.time()) % 1 == 0:
                                lidar_proximity = controller.get_lidar_proximity(state)
                                controller.print_lidar_data(lidar_proximity)
                    
                    step_count += 1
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

