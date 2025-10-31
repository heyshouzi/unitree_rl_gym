#!/bin/bash
"""
简化的Gazebo测试脚本 - 解决Ctrl+C问题

使用方法：
1. 启动Gazebo
2. 运行Python测试
3. 支持Ctrl+C退出
"""

set -e

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

print_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# 全局变量
GAZEBO_PID=""
PYTHON_PID=""

# 清理函数
cleanup() {
    print_info "Cleaning up processes..."
    
    # 杀死Python进程
    if [ ! -z "$PYTHON_PID" ] && kill -0 $PYTHON_PID 2>/dev/null; then
        print_info "Stopping Python process (PID: $PYTHON_PID)..."
        kill -TERM $PYTHON_PID 2>/dev/null || true
        sleep 2
        kill -KILL $PYTHON_PID 2>/dev/null || true
    fi
    
    # 杀死Gazebo进程
    if [ ! -z "$GAZEBO_PID" ] && kill -0 $GAZEBO_PID 2>/dev/null; then
        print_info "Stopping Gazebo (PID: $GAZEBO_PID)..."
        kill -TERM $GAZEBO_PID 2>/dev/null || true
        sleep 3
        kill -KILL $GAZEBO_PID 2>/dev/null || true
    fi
    
    # 强制清理所有相关进程
    pkill -f "gazebo" 2>/dev/null || true
    pkill -f "python3.*gazebo" 2>/dev/null || true
    pkill -f "python3.*validation" 2>/dev/null || true
    
    print_success "Cleanup completed"
}

# 信号处理函数
signal_handler() {
    print_info "Received interrupt signal (Ctrl+C)..."
    cleanup
    exit 0
}

# 设置信号处理
trap signal_handler INT TERM
trap cleanup EXIT

# 检查环境
check_environment() {
    print_info "Checking environment..."
    
    # 检查ROS2
    if ! command -v ros2 &> /dev/null; then
        print_error "ROS2 not found. Please install ROS2 Humble."
        exit 1
    fi
    
    # 检查Gazebo
    if ! command -v gazebo &> /dev/null; then
        print_error "Gazebo not found. Please install Gazebo."
        exit 1
    fi
    
    # 检查Python包
    python3 -c "import rclpy, numpy" 2>/dev/null || {
        print_error "Required Python packages not found."
        print_info "Please install: pip3 install rclpy numpy matplotlib"
        exit 1
    }
    
    print_success "Environment check passed"
}

# 启动Gazebo
start_gazebo() {
    print_info "Starting Gazebo simulation..."
    
    # 启动Gazebo
    gazebo --verbose &
    GAZEBO_PID=$!
    
    # 等待Gazebo启动
    print_info "Waiting for Gazebo to start..."
    sleep 5
    
    # 检查Gazebo是否运行
    if ! kill -0 $GAZEBO_PID 2>/dev/null; then
        print_error "Gazebo failed to start"
        exit 1
    fi
    
    print_success "Gazebo simulation started (PID: $GAZEBO_PID)"
}

# 运行测试
run_test() {
    print_info "Starting simple lidar test..."
    print_info "Press Ctrl+C to stop the test"
    
    # 切换到脚本目录
    cd "$(dirname "$0")"
    
    # 运行简化的Python测试
    python3 simple_test.py &
    PYTHON_PID=$!
    
    # 等待Python进程
    wait $PYTHON_PID
    PYTHON_PID=""
}

# 主函数
main() {
    echo "🤖 Simple Gazebo Navigation Test"
    echo "================================"
    echo "ROS2 Humble + Gazebo Simulation"
    echo "================================"
    echo ""
    echo "This script will:"
    echo "1. Start Gazebo simulation"
    echo "2. Run navigation test"
    echo "3. Support Ctrl+C to stop"
    echo ""
    echo "Press Enter to continue or Ctrl+C to exit..."
    read
    
    # 检查环境
    check_environment
    
    # 启动Gazebo
    start_gazebo
    
    # 等待用户确认
    print_info "Gazebo is running. Press Enter to start navigation test..."
    read
    
    # 运行测试
    run_test
    
    print_success "Test completed!"
}

# 运行主函数
main "$@"
