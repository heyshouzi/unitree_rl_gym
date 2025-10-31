#!/usr/bin/env python3
"""
Test script for Go2 sensor data acquisition via "rt/sportmodestate" topic.

This script tests:
1. SportModeState subscription
2. Position, velocity, and IMU data retrieval
3. Real-time data display

Author: AI Assistant
Date: 2025-01-09
"""

import time
import sys
import numpy as np
from dataclasses import dataclass
from typing import Optional

# Unitree SDK2 imports
try:
    # Add the unitree_sdk2_python directory to Python path
    import os
    sdk_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'unitree_sdk2_python')
    if sdk_path not in sys.path:
        sys.path.insert(0, sdk_path)
    
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_
    from unitree_sdk2py.go2.sport.sport_client import SportClient
    SDK_AVAILABLE = True
    print("✅ Unitree SDK2 imported successfully")
except ImportError as e:
    print(f"⚠️  Warning: unitree_sdk2_python not found.")
    print(f"   Import error: {e}")
    SDK_AVAILABLE = False


@dataclass
class SensorData:
    """Container for sensor data."""
    # Position (world frame)
    position: np.ndarray = np.array([0.0, 0.0, 0.0])
    
    # Velocity (body frame)
    velocity: np.ndarray = np.array([0.0, 0.0, 0.0])
    
    # IMU data
    quaternion: np.ndarray = np.array([1.0, 0.0, 0.0, 0.0])  # [w, x, y, z]
    gyroscope: np.ndarray = np.array([0.0, 0.0, 0.0])  # [wx, wy, wz]
    accelerometer: np.ndarray = np.array([0.0, 0.0, 0.0])  # [ax, ay, az]
    
    # Additional data
    yaw_speed: float = 0.0
    mode: int = 0
    gait_type: int = 0
    foot_force: np.ndarray = np.array([0, 0, 0, 0])
    
    # Timestamp
    timestamp: float = 0.0


class Go2SensorTester:
    """Test Go2 sensor data acquisition."""
    
    def __init__(self, network_interface: str = "eth0"):
        self.network_interface = network_interface
        self.sensor_data = SensorData()
        self.sport_state_msg = None
        self.sport_client = None
        self.data_received = False
        self.message_count = 0
        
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
        ret = self.sport_client.Init()
        if ret != 0:
            print(f"❌ SportClient initialization failed with code: {ret}")
            return
        
        # Initialize SportModeState subscriber
        print("🔧 Setting up SportModeState subscriber...")
        self.sport_state_sub = ChannelSubscriber("rt/sportmodestate", SportModeState_)
        ret = self.sport_state_sub.Init(self._sport_state_handler, 10)
        if ret != 0:
            print(f"❌ SportModeState subscriber failed with code: {ret}")
            return
        
        print("✅ Initialization completed")
    
    def _sport_state_handler(self, msg: SportModeState_):
        """Callback for SportModeState messages."""
        self.sport_state_msg = msg
        self.data_received = True
        self.message_count += 1
        
        # Update sensor data
        self.sensor_data.timestamp = time.time()
        
        # Position data
        self.sensor_data.position = np.array([
            msg.position[0],
            msg.position[1], 
            msg.position[2]
        ])
        
        # Velocity data
        self.sensor_data.velocity = np.array([
            msg.velocity[0],
            msg.velocity[1],
            msg.velocity[2]
        ])
        
        # IMU data
        self.sensor_data.quaternion = np.array([
            msg.imu_state.quaternion[0],  # w
            msg.imu_state.quaternion[1],  # x
            msg.imu_state.quaternion[2],  # y
            msg.imu_state.quaternion[3]   # z
        ])
        
        self.sensor_data.gyroscope = np.array([
            msg.imu_state.gyroscope[0],
            msg.imu_state.gyroscope[1],
            msg.imu_state.gyroscope[2]
        ])
        
        self.sensor_data.accelerometer = np.array([
            msg.imu_state.accelerometer[0],
            msg.imu_state.accelerometer[1],
            msg.imu_state.accelerometer[2]
        ])
        
        # Additional data
        self.sensor_data.yaw_speed = msg.yaw_speed
        self.sensor_data.mode = msg.mode
        self.sensor_data.gait_type = msg.gait_type
        self.sensor_data.foot_force = np.array([
            msg.foot_force[0],
            msg.foot_force[1],
            msg.foot_force[2],
            msg.foot_force[3]
        ])
    
    def _quat_to_yaw(self, quat: np.ndarray) -> float:
        """Convert quaternion to yaw angle."""
        w, x, y, z = quat
        return np.arctan2(2*(w*z + x*y), 1 - 2*(y**2 + z**2))
    
    def _quat_to_euler(self, quat: np.ndarray) -> np.ndarray:
        """Convert quaternion to Euler angles (roll, pitch, yaw)."""
        w, x, y, z = quat
        
        # Roll (x-axis rotation)
        sinr_cosp = 2 * (w * x + y * z)
        cosr_cosp = 1 - 2 * (x * x + y * y)
        roll = np.arctan2(sinr_cosp, cosr_cosp)
        
        # Pitch (y-axis rotation)
        sinp = 2 * (w * y - z * x)
        if abs(sinp) >= 1:
            pitch = np.copysign(np.pi / 2, sinp)
        else:
            pitch = np.arcsin(sinp)
        
        # Yaw (z-axis rotation)
        siny_cosp = 2 * (w * z + x * y)
        cosy_cosp = 1 - 2 * (y * y + z * z)
        yaw = np.arctan2(siny_cosp, cosy_cosp)
        
        return np.array([roll, pitch, yaw])
    
    def print_sensor_data(self):
        """Print current sensor data."""
        print(f"\n{'='*80}")
        print(f"📊 Sensor Data (Message #{self.message_count})")
        print(f"{'='*80}")
        
        # Position
        print(f"📍 Position: x={self.sensor_data.position[0]:.3f}, y={self.sensor_data.position[1]:.3f}, z={self.sensor_data.position[2]:.3f}")
        
        # Velocity
        print(f"🏃 Velocity: vx={self.sensor_data.velocity[0]:.3f}, vy={self.sensor_data.velocity[1]:.3f}, vz={self.sensor_data.velocity[2]:.3f}")
        
        # IMU - Quaternion
        print(f"🧭 Quaternion: w={self.sensor_data.quaternion[0]:.3f}, x={self.sensor_data.quaternion[1]:.3f}, y={self.sensor_data.quaternion[2]:.3f}, z={self.sensor_data.quaternion[3]:.3f}")
        
        # IMU - Euler angles
        euler = self._quat_to_euler(self.sensor_data.quaternion)
        print(f"🔄 Euler: roll={np.degrees(euler[0]):.1f}°, pitch={np.degrees(euler[1]):.1f}°, yaw={np.degrees(euler[2]):.1f}°")
        
        # IMU - Gyroscope
        print(f"🔄 Gyroscope: wx={self.sensor_data.gyroscope[0]:.3f}, wy={self.sensor_data.gyroscope[1]:.3f}, wz={self.sensor_data.gyroscope[2]:.3f}")
        
        # IMU - Accelerometer
        print(f"📈 Accelerometer: ax={self.sensor_data.accelerometer[0]:.3f}, ay={self.sensor_data.accelerometer[1]:.3f}, az={self.sensor_data.accelerometer[2]:.3f}")
        
        # Additional data
        print(f"🔄 Yaw Speed: {self.sensor_data.yaw_speed:.3f} rad/s")
        print(f"🤖 Mode: {self.sensor_data.mode}, Gait: {self.sensor_data.gait_type}")
        print(f"🦶 Foot Force: {self.sensor_data.foot_force}")
        print(f"⏰ Timestamp: {self.sensor_data.timestamp:.3f}")
        print(f"{'='*80}\n")
    
    def test_sensor_data(self, duration: float = 10.0):
        """Test sensor data acquisition for specified duration."""
        if not SDK_AVAILABLE:
            print("⚠️  Cannot test in simulation mode")
            return
        
        print(f"🧪 Testing sensor data acquisition for {duration} seconds...")
        print("Press Ctrl+C to stop early\n")
        
        start_time = time.time()
        last_print_time = 0
        
        try:
            while time.time() - start_time < duration:
                current_time = time.time()
                
                # Print data every 2 seconds
                if current_time - last_print_time >= 2.0:
                    if self.data_received:
                        self.print_sensor_data()
                    else:
                        print("⏳ Waiting for sensor data...")
                    last_print_time = current_time
                
                time.sleep(0.1)
                
        except KeyboardInterrupt:
            print("\n⏸️  Test interrupted by user")
        
        # Final summary
        print(f"\n📊 Test Summary:")
        print(f"   Messages received: {self.message_count}")
        print(f"   Data received: {'✅ Yes' if self.data_received else '❌ No'}")
        print(f"   Test duration: {time.time() - start_time:.1f}s")
    
    def test_sport_client_getstate(self):
        """Test SportClient.GetState() method."""
        if not SDK_AVAILABLE or self.sport_client is None:
            print("⚠️  Cannot test SportClient in simulation mode")
            return
        
        print("🧪 Testing SportClient.GetState()...")
        
        try:
            # Test different keys
            test_keys = [
                ["position"],
                ["velocity"], 
                ["imu_state"],
                ["position", "velocity"],
                ["position", "velocity", "imu_state"]
            ]
            
            for keys in test_keys:
                print(f"🔍 Testing keys: {keys}")
                code, data = self.sport_client.GetState(keys)
                
                if code == 0 and data is not None:
                    print(f"✅ Success: {data}")
                else:
                    print(f"❌ Failed with code: {code}")
                print()
                
        except Exception as e:
            print(f"❌ SportClient.GetState() error: {e}")


def main():
    """Main function."""
    if len(sys.argv) < 2:
        print("Usage: python3 test_go2_sensors.py <network_interface>")
        print("Example: python3 test_go2_sensors.py eth0")
        sys.exit(1)
    
    network_interface = sys.argv[1]
    
    print("="*80)
    print("🤖 Go2 Sensor Data Test")
    print("="*80)
    print(f"🔌 Network Interface: {network_interface}")
    print("="*80)
    
    # Create tester
    tester = Go2SensorTester(network_interface)
    
    if not SDK_AVAILABLE:
        print("⚠️  Running in simulation mode")
        return
    
    # Test SportClient.GetState() first
    print("\n1️⃣ Testing SportClient.GetState()...")
    tester.test_sport_client_getstate()
    
    # Wait for user input
    input("\nPress Enter to start sensor data test...")
    
    # Test sensor data acquisition
    print("\n2️⃣ Testing SportModeState subscription...")
    tester.test_sensor_data(duration=30.0)
    
    print("\n✅ Test completed!")


if __name__ == "__main__":
    main()
