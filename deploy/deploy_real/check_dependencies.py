#!/usr/bin/env python3
"""
依赖检查脚本 - 检查go2_nav_mlp.py运行所需的所有依赖

用法: python check_dependencies.py
"""

import sys
import importlib

# 必需的依赖列表
REQUIRED_DEPS = {
    'torch': 'PyTorch - 用于模型推理',
    'numpy': 'NumPy - 数值计算',
    'rospy': 'ROS Python - 用于Livox LiDAR订阅',
}

OPTIONAL_DEPS = {
    'sensor_msgs': 'ROS sensor_msgs - 用于点云消息类型',
}

SDK_DEPS = {
    'unitree_sdk2py': 'Unitree SDK2 - 用于机器人控制',
}

def check_import(module_name, required=True):
    """检查模块是否可以导入"""
    try:
        importlib.import_module(module_name)
        return True, None
    except ImportError as e:
        return False, str(e)
    except Exception as e:
        return False, f"Unexpected error: {str(e)}"

def main():
    print("="*60)
    print("🔍 依赖检查 - go2_nav_mlp.py")
    print("="*60)
    
    all_ok = True
    
    # 检查必需的依赖
    print("\n📦 必需依赖:")
    for module, description in REQUIRED_DEPS.items():
        ok, error = check_import(module)
        if ok:
            # 尝试获取版本信息
            try:
                mod = importlib.import_module(module)
                version = getattr(mod, '__version__', 'unknown')
                print(f"  ✅ {module:20s} - {description} (version: {version})")
            except:
                print(f"  ✅ {module:20s} - {description}")
        else:
            print(f"  ❌ {module:20s} - {description}")
            print(f"     错误: {error}")
            all_ok = False
    
    # 检查ROS相关依赖
    print("\n🤖 ROS依赖 (必需):")
    for module, description in OPTIONAL_DEPS.items():
        ok, error = check_import(module)
        if ok:
            print(f"  ✅ {module:20s} - {description}")
        else:
            print(f"  ❌ {module:20s} - {description}")
            print(f"     错误: {error}")
            # sensor_msgs通常随rospy一起安装
            if module == 'sensor_msgs':
                print(f"     提示: 尝试运行: sudo apt-get install ros-noetic-sensor-msgs (或对应ROS版本)")
    
    # 检查Unitree SDK2依赖
    print("\n🤖 Unitree SDK2依赖 (必需):")
    # 先尝试直接导入
    ok, error = check_import('unitree_sdk2py')
    if not ok:
        # 尝试从本地路径导入
        try:
            import os
            import sys
            sdk_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'unitree_sdk2_python')
            if sdk_path not in sys.path:
                sys.path.insert(0, sdk_path)
            importlib.import_module('unitree_sdk2py')
            ok = True
            error = None
        except:
            pass
    
    if ok:
        print(f"  ✅ unitree_sdk2py - Unitree SDK2 Python包")
    else:
        print(f"  ❌ unitree_sdk2py - Unitree SDK2 Python包")
        print(f"     错误: {error}")
        print(f"     提示: 确保unitree_sdk2_python目录存在于项目根目录")
        all_ok = False
    
    # 总结
    print("\n" + "="*60)
    if all_ok:
        print("✅ 所有必需依赖已安装！")
        print("\n📝 运行示例:")
        print("   python go2_nav_mlp.py enp4s0 --policy <path_to_policy.pt>")
    else:
        print("❌ 部分依赖缺失，请安装缺失的依赖后重试。")
        print("\n📝 安装提示:")
        print("   1. PyTorch: pip install torch")
        print("   2. NumPy: pip install numpy")
        print("   3. ROS: 按照ROS官方文档安装 (http://wiki.ros.org/)")
        print("   4. Unitree SDK2: 确保unitree_sdk2_python目录存在")
    print("="*60)
    
    return 0 if all_ok else 1

if __name__ == "__main__":
    sys.exit(main())
