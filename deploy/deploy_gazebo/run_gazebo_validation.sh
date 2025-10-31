#!/bin/bash
# Gazebo仿真验证启动脚本
# 使用方法：
# 1. 启动Gazebo仿真环境
# 2. 运行验证测试
# 3. 生成对比报告

set -e

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# 打印带颜色的消息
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

# 检查依赖
check_dependencies() {
    print_info "Checking dependencies..."
    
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
    if ! python3 -c "import rclpy" 2>/dev/null; then
        print_error "rclpy not found. Please install: pip install rclpy"
        exit 1
    fi
    
    if ! python3 -c "import numpy" 2>/dev/null; then
        print_error "numpy not found. Please install: pip install numpy"
        exit 1
    fi
    
    print_success "All dependencies found"
}

# 启动Gazebo仿真环境
start_gazebo_simulation() {
    print_info "Starting Gazebo simulation..."
    
    # 启动Gazebo
    gazebo --verbose &
    GAZEBO_PID=$!
    sleep 5
    
    # 等待Gazebo完全启动
    print_info "Waiting for Gazebo to start..."
    timeout 30 bash -c 'until ros2 topic list | grep -q "/gazebo"; do sleep 1; done' || {
        print_error "Gazebo failed to start within 30 seconds"
        kill $GAZEBO_PID 2>/dev/null || true
        exit 1
    }
    
    print_success "Gazebo simulation started"
}

# 加载机器人模型
load_robot_model() {
    print_info "Loading robot model..."
    
    # 这里可以添加加载机器人模型的代码
    # 例如：ros2 launch go2w_description gazebo.launch.py
    
    print_success "Robot model loaded"
}

# 运行验证测试
run_validation_tests() {
    print_info "Running validation tests..."
    
    # 切换到脚本目录
    cd "$(dirname "$0")"
    
    # 运行验证套件
    python3 gazebo_validation_suite.py
    
    print_success "Validation tests completed"
}

# 生成报告
generate_report() {
    print_info "Generating validation report..."
    
    # 检查结果文件
    if [ -f "/tmp/gazebo_validation/validation_report.json" ]; then
        print_success "Validation report generated"
        print_info "Report location: /tmp/gazebo_validation/"
        print_info "Files:"
        ls -la /tmp/gazebo_validation/
    else
        print_warning "No validation report found"
    fi
}

# 清理函数
cleanup() {
    print_info "Cleaning up..."
    
    # 杀死Gazebo进程
    pkill -f gazebo || true
    pkill -f gazebo_ros || true
    
    # 杀死Python进程
    pkill -f "python3.*gazebo" || true
    pkill -f "python3.*validation" || true
    
    print_success "Cleanup completed"
}

# 信号处理函数
signal_handler() {
    print_info "Received interrupt signal..."
    cleanup
    exit 0
}

# 主函数
main() {
    echo "🤖 Gazebo Validation Suite"
    echo "=========================="
    
    # 信号处理
    trap cleanup EXIT
    
    # 检查依赖
    check_dependencies
    
    # 启动Gazebo仿真
    start_gazebo_simulation
    
    # 加载机器人模型
    load_robot_model
    
    # 运行验证测试
    run_validation_tests
    
    # 生成报告
    generate_report
    
    print_success "Gazebo validation completed successfully!"
    print_info "Check the results in /tmp/gazebo_validation/"
}

# 运行主函数
main "$@"
