#!/usr/bin/env python3
"""
Simple test for Go2 SportModeState subscription.

This is a minimal test to verify if we can receive data from "rt/sportmodestate" topic.
"""

import time
import sys
import os

# Add unitree_sdk2_python to path
sdk_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'unitree_sdk2_python')
if sdk_path not in sys.path:
    sys.path.insert(0, sdk_path)

try:
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_
    from unitree_sdk2py.go2.sport.sport_client import SportClient
    print("✅ SDK imported successfully")
except ImportError as e:
    print(f"❌ Import failed: {e}")
    sys.exit(1)

# Global variables
message_count = 0
last_message_time = 0

def sport_state_handler(msg: SportModeState_):
    """Handle SportModeState messages."""
    global message_count, last_message_time
    
    message_count += 1
    last_message_time = time.time()
    
    print(f"\n📨 Message #{message_count} received!")
    print(f"📍 Position: x={msg.position[0]:.3f}, y={msg.position[1]:.3f}, z={msg.position[2]:.3f}")
    print(f"🏃 Velocity: vx={msg.velocity[0]:.3f}, vy={msg.velocity[1]:.3f}, vz={msg.velocity[2]:.3f}")
    print(f"🧭 Quaternion: w={msg.imu_state.quaternion[0]:.3f}, x={msg.imu_state.quaternion[1]:.3f}, y={msg.imu_state.quaternion[2]:.3f}, z={msg.imu_state.quaternion[3]:.3f}")
    print(f"🔄 Gyroscope: wx={msg.imu_state.gyroscope[0]:.3f}, wy={msg.imu_state.gyroscope[1]:.3f}, wz={msg.imu_state.gyroscope[2]:.3f}")
    print(f"📈 Accelerometer: ax={msg.imu_state.accelerometer[0]:.3f}, ay={msg.imu_state.accelerometer[1]:.3f}, az={msg.imu_state.accelerometer[2]:.3f}")
    print(f"🔄 Yaw Speed: {msg.yaw_speed:.3f}")
    print(f"🤖 Mode: {msg.mode}, Gait: {msg.gait_type}")
    print("-" * 60)

def main():
    if len(sys.argv) < 2:
        print("Usage: python3 simple_sensor_test.py <network_interface>")
        print("Example: python3 simple_sensor_test.py eth0")
        sys.exit(1)
    
    network_interface = sys.argv[1]
    
    print("="*60)
    print("🤖 Simple Go2 Sensor Test")
    print("="*60)
    print(f"🔌 Network Interface: {network_interface}")
    print("="*60)
    
    # Initialize SDK
    print("🔧 Initializing SDK...")
    ChannelFactoryInitialize(0, network_interface)
    
    # Initialize SportClient (following official example pattern)
    print("🔧 Initializing SportClient...")
    sport_client = SportClient()
    sport_client.SetTimeout(10.0)
    sport_client.Init()  # Don't check return value, following official example
    print("✅ SportClient initialized")
    
    # Set robot to balanced stand (following official example pattern)
    print("🔧 Setting robot to balanced stand...")
    sport_client.BalanceStand()  # Don't check return value, following official example
    print("✅ Robot in balanced stand")
    
    # Initialize subscriber (following official example pattern)
    print("🔧 Setting up SportModeState subscriber...")
    subscriber = ChannelSubscriber("rt/sportmodestate", SportModeState_)
    subscriber.Init(sport_state_handler, 10)  # Don't check return value, following official example
    print("✅ Subscriber initialized")
    
    # Wait for messages
    print("\n⏳ Waiting for SportModeState messages...")
    print("Press Ctrl+C to stop")
    print("="*60)
    
    try:
        while True:
            time.sleep(1.0)
            
            # Check if we're receiving messages
            if message_count == 0:
                print("⏳ No messages received yet...")
            elif time.time() - last_message_time > 5.0:
                print("⚠️  No messages for 5 seconds...")
            
    except KeyboardInterrupt:
        print(f"\n⏸️  Test stopped by user")
        print(f"📊 Total messages received: {message_count}")
        print("👋 Goodbye!")

if __name__ == "__main__":
    main()
