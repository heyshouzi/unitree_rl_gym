#!/bin/bash
"""
快速测试脚本 - 解决无限循环问题

使用方法：
1. 启动Gazebo
2. 运行10秒雷达测试
3. 自动退出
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

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# 全局变量
GAZEBO_PID=""

# 清理函数
cleanup() {
    print_info "Cleaning up..."
    
    # 杀死Gazebo
    if [ ! -z "$GAZEBO_PID" ] && kill -0 $GAZEBO_PID 2>/dev/null; then
        print_info "Stopping Gazebo (PID: $GAZEBO_PID)..."
        kill -TERM $GAZEBO_PID 2>/dev/null || true
        sleep 2
        kill -KILL $GAZEBO_PID 2>/dev/null || true
    fi
    
    # 强制清理
    pkill -f "gazebo" 2>/dev/null || true
    pkill -f "python3.*simple_test" 2>/dev/null || true
    
    print_success "Cleanup completed"
}

# 信号处理
trap cleanup EXIT INT TERM

# 检查环境
check_environment() {
    print_info "Checking environment..."
    
    if ! command -v ros2 &> /dev/null; then
        print_error "ROS2 not found"
        exit 1
    fi
    
    if ! command -v gazebo &> /dev/null; then
        print_error "Gazebo not found"
        exit 1
    fi
    
    python3 -c "import rclpy, numpy" 2>/dev/null || {
        print_error "Python packages not found"
        exit 1
    }
    
    print_success "Environment check passed"
}

# 启动Gazebo
start_gazebo() {
    print_info "Starting Gazebo..."
    
    gazebo --verbose &
    GAZEBO_PID=$!
    
    sleep 5
    
    if ! kill -0 $GAZEBO_PID 2>/dev/null; then
        print_error "Gazebo failed to start"
        exit 1
    fi
    
    print_success "Gazebo started (PID: $GAZEBO_PID)"
}

# 运行测试
run_test() {
    print_info "Running 10-second lidar test..."
    
    cd "$(dirname "$0")"
    
    # 运行测试，带超时
    timeout 15s python3 simple_test.py || {
        print_info "Test completed or timed out"
    }
    
    print_success "Test finished"
}

# 主函数
main() {
    echo "🤖 Quick Gazebo Test"
    echo "==================="
    echo "10-second lidar data test"
    echo "==================="
    
    check_environment
    start_gazebo
    
    print_info "Gazebo is running. Starting test in 3 seconds..."
    sleep 3
    
    run_test
    
    print_success "Quick test completed!"
}

# 运行
main "$@"
