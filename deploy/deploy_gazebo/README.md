# Gazebo仿真验证套件 (ROS2 Humble版本)

这个套件用于在Gazebo仿真环境中验证导航避障性能，解决sim2real差距问题。

## 🎯 主要功能

1. **改进的雷达数据处理** - 模拟真实环境噪声
2. **传感器数据同步** - 优化IMU和雷达数据同步
3. **观测向量调试** - 验证369维观测向量正确性
4. **性能对比测试** - 对比仿真与真实环境性能

## 📋 环境要求

- ROS2 Humble
- Gazebo Classic 或 Gazebo Garden
- Python 3.8+
- 依赖包：`rclpy`, `numpy`, `matplotlib`

## 🚀 快速开始

### 1. 安装依赖

```bash
# 安装ROS2依赖
sudo apt install ros-humble-gazebo-ros-pkgs ros-humble-tf2-ros ros-humble-tf2-geometry-msgs

# 安装Python依赖
pip3 install numpy matplotlib
```

### 2. 启动Gazebo仿真

```bash
# 启动Gazebo
gazebo --verbose

# 或者使用启动脚本
./run_gazebo_validation.sh
```

### 3. 运行验证测试

```bash
# 运行完整的验证套件
python3 gazebo_validation_suite.py

# 或者只测试雷达处理
python3 improved_lidar_processor.py
```

## 📊 测试场景

### 1. 理想环境
- 无噪声，完美传感器
- 预期成功率：95%

### 2. 真实环境
- 中等噪声，真实传感器
- 预期成功率：80%

### 3. 噪声环境
- 高噪声，传感器故障
- 预期成功率：60%

### 4. 复杂障碍物
- 真实环境障碍物
- 预期成功率：70%

## 🔧 配置参数

### 雷达处理参数

```python
# 噪声参数
noise_params = {
    'range_noise_std': 0.05,      # 距离噪声标准差
    'angle_noise_std': 0.01,      # 角度噪声标准差
    'dropout_rate': 0.05,         # 数据丢失率
    'outlier_rate': 0.02          # 异常值率
}

# 质量阈值
quality_thresholds = {
    'min_valid_points': 50,
    'max_noise_ratio': 0.3,
    'min_coverage': 0.6
}
```

### 测试参数

```python
# 测试场景配置
TestScenario(
    name="realistic_environment",
    noise_level=0.1,
    duration=30.0,
    expected_success_rate=0.8
)
```

## 📈 结果分析

### 性能指标

1. **成功率** - 导航任务完成比例
2. **碰撞次数** - 避障失败次数
3. **平均速度** - 导航效率
4. **路径效率** - 成功率和碰撞次数的比值

### 雷达质量指标

1. **有效点数** - 有效雷达数据点数量
2. **覆盖比例** - 角度覆盖范围
3. **噪声水平** - 数据噪声程度
4. **角度分辨率** - 雷达角度精度

## 🛠️ 故障排除

### 常见问题

1. **Gazebo启动失败**
   ```bash
   # 检查Gazebo安装
   gazebo --version
   
   # 检查ROS2环境
   ros2 topic list
   ```

2. **雷达数据接收失败**
   ```bash
   # 检查雷达话题
   ros2 topic list | grep scan
   
   # 检查雷达数据
   ros2 topic echo /scan
   ```

3. **Python包导入错误**
   ```bash
   # 安装缺失的包
   pip3 install rclpy numpy matplotlib
   ```

### 调试模式

```bash
# 启用详细日志
export RCUTILS_LOGGING_SEVERITY_THRESHOLD=DEBUG

# 运行测试
python3 gazebo_validation_suite.py
```

## 📁 输出文件

测试完成后，结果保存在 `/tmp/gazebo_validation/` 目录：

- `validation_report.json` - 详细测试报告
- `validation_results.png` - 可视化图表
- `lidar_quality_metrics.json` - 雷达质量指标

## 🔄 与真实环境对比

### 关键差异

1. **雷达数据质量**
   - 仿真：完美数据
   - 真实：噪声、丢失、异常值

2. **传感器同步**
   - 仿真：理想同步
   - 真实：时间戳不一致

3. **环境复杂性**
   - 仿真：简化环境
   - 真实：复杂动态环境

### 改进建议

1. **增加噪声模拟** - 更真实的传感器数据
2. **优化角度分箱** - 提高雷达数据处理精度
3. **改进数据同步** - 解决传感器时间戳问题
4. **增强环境复杂度** - 更接近真实环境

## 📞 技术支持

如果遇到问题，请检查：

1. ROS2环境是否正确配置
2. Gazebo是否正常运行
3. 机器人模型是否正确加载
4. 雷达传感器是否工作正常

## 🎯 下一步

1. 在Gazebo中验证改进的算法
2. 对比不同噪声水平下的性能
3. 优化参数设置
4. 准备真实环境测试
