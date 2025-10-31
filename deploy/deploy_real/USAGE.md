# Go2 Sensor Data Test Usage Guide

## Quick Start

### 1. Test SportModeState Subscription (Recommended)
```bash
cd /home/wu/unitree_rl_gym/deploy/deploy_real
python3 quick_sensor_test.py eth0
```

This is the simplest test to verify if you can receive data from "rt/sportmodestate" topic.

### 2. Test SportClient.GetState() Method
```bash
python3 test_sport_client.py eth0
```

This tests the SportClient.GetState() API method.

### 3. Comprehensive Test
```bash
python3 comprehensive_sensor_test.py eth0
```

This tests all possible methods to get sensor data.

## What to Expect

### ✅ Success - SportModeState Working
```
📨 Message #1 (t=2.1s)
📍 Position: x=0.000, y=0.000, z=0.000
🏃 Velocity: vx=0.000, vy=0.000, vz=0.000
🧭 Quaternion: w=1.000, x=0.000, y=0.000, z=0.000
🔄 Gyroscope: wx=0.000, wy=0.000, wz=0.000
📈 Accelerometer: ax=0.000, ay=0.000, az=9.810
🔄 Yaw Speed: 0.000
🤖 Mode: 0, Gait: 0
🦶 Foot Force: [0, 0, 0, 0]
```

### ❌ Failure - No Data Received
```
⏳ No messages received yet...
⚠️  No messages for 5 seconds...
💡 Try moving the robot or check connection
```

## Troubleshooting

### Problem: No SportModeState Messages
**Symptoms**: "No messages received yet..." or "No messages for 5 seconds..."

**Solutions**:
1. **Check robot connection**: Ensure robot is connected and powered on
2. **Check network interface**: Use correct interface (eth0, enp2s0, etc.)
3. **Check robot mode**: Robot should be in sport mode
4. **Check robot state**: Try calling `BalanceStand()` first
5. **Move the robot**: Sometimes data only comes when robot is moving

### Problem: SportClient.GetState() Fails
**Symptoms**: "SportClient.GetState() failed with code: X"

**Solutions**:
1. **Check robot initialization**: Ensure SportClient.Init() succeeds
2. **Check robot mode**: Robot should be in sport mode
3. **Check robot state**: Try calling `BalanceStand()` first
4. **Check keys**: Some keys might not be available

### Problem: Import Errors
**Symptoms**: "Import failed: ..."

**Solutions**:
1. **Check SDK path**: Ensure unitree_sdk2_python is in the correct location
2. **Check Python path**: The script should automatically add the SDK path
3. **Check SDK installation**: Ensure unitree_sdk2_python is properly installed

## Network Interface Examples

- **Ethernet**: `eth0`, `enp2s0`, `enp3s0`
- **WiFi**: `wlan0`, `wlp2s0`
- **USB**: `usb0`, `enp0s20f0u2`

## Robot Requirements

1. **Robot must be powered on**
2. **Robot must be connected to network**
3. **Robot should be in sport mode** (not locked)
4. **Robot should be standing** (call BalanceStand())

## Expected Data

### Position Data
- **x, y, z**: Robot position in world frame (meters)
- **Range**: Typically -10.0 to 10.0 meters

### Velocity Data
- **vx, vy, vz**: Robot velocity in body frame (m/s)
- **Range**: Typically -2.0 to 2.0 m/s

### IMU Data
- **Quaternion**: Robot orientation [w, x, y, z]
- **Gyroscope**: Angular velocity [wx, wy, wz] (rad/s)
- **Accelerometer**: Linear acceleration [ax, ay, az] (m/s²)

### Additional Data
- **Yaw Speed**: Yaw angular velocity (rad/s)
- **Mode**: Robot mode (0=idle, 1=walk, etc.)
- **Gait Type**: Gait pattern (0=trot, 1=walk, etc.)
- **Foot Force**: Force on each foot [N]

## Performance Notes

- **SportModeState**: High frequency (~100Hz), most reliable
- **LowState**: High frequency (~100Hz), more detailed IMU data
- **SportClient.GetState()**: Lower frequency (~10Hz), API-based

## Next Steps

If all tests pass, you can use the sensor data in your navigation script:

1. **Use SportModeState** for real-time position/velocity
2. **Use SportClient.GetState()** as backup
3. **Use LowState** for detailed IMU data
4. **Combine data sources** for robust navigation

## Common Issues

### Issue: Robot Not Responding
- Check if robot is in sport mode
- Try calling `BalanceStand()` first
- Check network connection

### Issue: No Data Updates
- Move the robot slightly
- Check if robot is in correct mode
- Verify network interface

### Issue: Import Errors
- Check if unitree_sdk2_python is installed
- Verify Python path
- Check SDK version compatibility

## Support

If you encounter issues:

1. **Check robot status**: Ensure robot is powered and connected
2. **Check network**: Verify network interface and connection
3. **Check robot mode**: Ensure robot is in sport mode
4. **Try different methods**: Use SportClient.GetState() as backup
5. **Check logs**: Look for error messages in output

## Example Output

### Successful Test
```
✅ SDK imported successfully
🔧 Initializing SDK...
🔧 Initializing SportClient...
✅ SportClient initialized
🔧 Setting robot to balanced stand...
✅ Robot in balanced stand
🔧 Setting up SportModeState subscriber...
✅ Subscriber initialized

⏳ Waiting for SportModeState messages...
Press Ctrl+C to stop
============================================================
✅ Receiving data! (1 messages)
✅ Receiving data! (2 messages)
✅ Receiving data! (3 messages)
```

### Failed Test
```
✅ SDK imported successfully
🔧 Initializing SDK...
🔧 Initializing SportClient...
✅ SportClient initialized
🔧 Setting robot to balanced stand...
✅ Robot in balanced stand
🔧 Setting up SportModeState subscriber...
✅ Subscriber initialized

⏳ Waiting for SportModeState messages...
Press Ctrl+C to stop
============================================================
⏳ No messages received yet...
⏳ No messages received yet...
⚠️  No messages for 5 seconds...
💡 Try moving the robot or check connection
```

This indicates that SportModeState subscription is not working, but SportClient.GetState() might still work as a backup.
