#!/usr/bin/env python3
"""
G1机器人MuJoCo仿真部署脚本

该脚本用于在MuJoCo仿真环境中部署G1双足机器人的强化学习策略。
主要功能包括：
1. 加载MuJoCo模型和强化学习策略
2. 结合预录制动作数据和策略输出进行控制
3. 实时可视化仿真过程
4. 支持ONNX格式的策略模型

"""

import time
import logging
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import contextlib

import numpy as np
import mujoco
import mujoco.viewer
import torch
import yaml
import onnx
import onnxruntime

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('g1_deploy.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class MathUtils:
    """数学工具类，包含四元数和坐标变换相关函数"""
    
    @staticmethod
    def quat_rotate_inverse_np(q: np.ndarray, v: np.ndarray) -> np.ndarray:
        """
        使用四元数的逆旋转向量（NumPy版本）
        
        Args:
            q: 四元数，格式为(w, x, y, z)，形状为(..., 4)
            v: 要旋转的向量，形状为(..., 3)
            
        Returns:
            旋转后的向量，形状为(..., 3)
        """
        q_w = q[..., 0]
        q_vec = q[..., 1:]
        
        # 计算旋转向量的三个分量
        # 分量a: v * (2.0 * q_w^2 - 1.0)
        a = v * np.expand_dims(2.0 * q_w**2 - 1.0, axis=-1)
        
        # 分量b: cross(q_vec, v) * q_w * 2.0
        b = np.cross(q_vec, v, axis=-1) * np.expand_dims(q_w, axis=-1) * 2.0
        
        # 分量c: q_vec * dot(q_vec, v) * 2.0
        if q_vec.ndim == 2:
            # 2D情况：使用矩阵乘法提高性能
            dot_product = np.sum(q_vec * v, axis=-1, keepdims=True)
            c = q_vec * dot_product * 2.0
        else:
            # 一般情况：使用爱因斯坦求和
            dot_product = np.expand_dims(np.einsum('...i,...i->...', q_vec, v), axis=-1)
            c = q_vec * dot_product * 2.0
        
        return a - b + c
    
    @staticmethod
    def quaternion_conjugate(q: np.ndarray) -> np.ndarray:
        """
        计算四元数的共轭: [w, x, y, z] -> [w, -x, -y, -z]
        
        Args:
            q: 输入四元数 [w, x, y, z]
            
        Returns:
            四元数的共轭
        """
        return np.array([q[0], -q[1], -q[2], -q[3]])
    
    @staticmethod
    def quaternion_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
        """
        四元数乘法: q1 ⊗ q2
        
        Args:
            q1: 第一个四元数 [w, x, y, z]
            q2: 第二个四元数 [w, x, y, z]
            
        Returns:
            四元数乘积
        """
        w1, x1, y1, z1 = q1
        w2, x2, y2, z2 = q2
        
        w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
        x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
        y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
        z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
        
        return np.array([w, x, y, z])
    
    @staticmethod
    def subtract_frame_transforms_mujoco(pos_a: np.ndarray, quat_a: np.ndarray, 
                                       pos_b: np.ndarray, quat_b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        计算从坐标系A到坐标系B的相对变换（与IsaacLab中subtract_frame_transforms相同的实现）
        
        Args:
            pos_a: 坐标系A的位置 (3,)
            quat_a: 坐标系A的四元数 (4,) [w, x, y, z]格式
            pos_b: 坐标系B的位置 (3,)
            quat_b: 坐标系B的四元数 (4,) [w, x, y, z]格式
            
        Returns:
            rel_pos: B相对于A的位置 (3,)
            rel_quat: B相对于A的旋转四元数 (4,) [w, x, y, z]格式
        """
        # 计算相对位置: pos_B_to_A = R_A^T * (pos_B - pos_A)
        rotm_a = np.zeros(9)
        mujoco.mju_quat2Mat(rotm_a, quat_a)
        rotm_a = rotm_a.reshape(3, 3)
        
        rel_pos = rotm_a.T @ (pos_b - pos_a)
        
        # 计算相对旋转: quat_B_to_A = quat_A^* ⊗ quat_B
        rel_quat = MathUtils.quaternion_multiply(
            MathUtils.quaternion_conjugate(quat_a), quat_b
        )
        
        # 确保四元数归一化（与IsaacLab保持一致）
        rel_quat = rel_quat / np.linalg.norm(rel_quat)
        
        return rel_pos, rel_quat
    
    @staticmethod
    def get_gravity_orientation(quaternion: np.ndarray) -> np.ndarray:
        """
        从四元数计算重力方向
        
        Args:
            quaternion: 四元数 [w, x, y, z]
            
        Returns:
            重力方向向量 (3,)
        """
        qw, qx, qy, qz = quaternion
        
        gravity_orientation = np.zeros(3)
        gravity_orientation[0] = 2 * (-qz * qx + qw * qy)
        gravity_orientation[1] = -2 * (qz * qy + qw * qx)
        gravity_orientation[2] = 1 - 2 * (qw * qw + qz * qz)
        
        return gravity_orientation


class G1Deployment:
    """G1机器人部署类，负责管理仿真环境和策略执行"""
    
    def __init__(self, config_path: str):
        """
        初始化G1部署系统
        
        Args:
            config_path: 配置文件路径
        """
        self.config = self._load_config(config_path)
        self.model: Optional[mujoco.MjModel] = None
        self.data: Optional[mujoco.MjData] = None
        self.policy: Optional[onnxruntime.InferenceSession] = None
        self.viewer: Optional[mujoco.viewer.Viewer] = None
        
        # 动作和观测相关
        self.action_buffer = np.zeros((self.config['robot']['num_actions'],), dtype=np.float32)
        self.obs = np.zeros(self.config['robot']['num_obs'], dtype=np.float32)
        self.target_dof_pos: Optional[np.ndarray] = None
        
        # 动作数据
        self.motion_data: Optional[Dict[str, np.ndarray]] = None
        self.timestep = 0
        
        # 策略参数
        self.joint_pos_array: Optional[np.ndarray] = None
        self.stiffness_array: Optional[np.ndarray] = None
        self.damping_array: Optional[np.ndarray] = None
        self.action_scale: Optional[np.ndarray] = None
        self.joint_seq: Optional[List[str]] = None
        
        logger.info("G1Deployment initialized successfully")
    
    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """
        加载配置文件
        
        Args:
            config_path: 配置文件路径
            
        Returns:
            配置字典
        """
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
            logger.info(f"Configuration loaded from {config_path}")
            return config
        except Exception as e:
            logger.error(f"Failed to load config from {config_path}: {e}")
            raise
    
    def _validate_config(self) -> bool:
        """
        验证配置参数的有效性
        
        Returns:
            配置是否有效
        """
        required_sections = ['simulation', 'model', 'robot']
        for section in required_sections:
            if section not in self.config:
                raise ValueError(f"Missing required config section: {section}")
        
        # 验证文件路径
        model_path = Path(self.config['model']['xml_path'])
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        policy_path = Path(self.config['model']['policy_path'])
        if not policy_path.exists():
            raise FileNotFoundError(f"Policy file not found: {policy_path}")
        
        motion_path = Path(self.config['model']['motion_file'])
        if not motion_path.exists():
            raise FileNotFoundError(f"Motion file not found: {motion_path}")
        
        logger.info("Configuration validation passed")
        return True
    
    def _load_motion_data(self) -> None:
        """
        加载预录制的动作数据
        """
        try:
            motion_file = self.config['model']['motion_file']
            self.motion_data = np.load(motion_file)
            logger.info(f"Motion data loaded from {motion_file}")
            logger.info(f"Motion data keys: {list(self.motion_data.keys())}")
        except Exception as e:
            logger.error(f"Failed to load motion data: {e}")
            raise
    
    def _load_policy(self) -> None:
        """
        加载ONNX策略模型并提取元数据
        """
        try:
            policy_path = self.config['model']['policy_path']
            
            # 加载ONNX模型以提取元数据
            onnx_model = onnx.load(policy_path)
            
            # 提取策略元数据
            run_path = None
            for prop in onnx_model.metadata_props:
                if prop.key == "run_path":
                    run_path = prop.value
                    logger.info(f"Found run_path in policy metadata: {run_path}")
                elif prop.key == "joint_names":
                    self.joint_seq = prop.value.split(",")
                elif prop.key == "default_joint_pos":
                    joint_pos_array_seq = np.array([float(x) for x in prop.value.split(",")])
                    self.joint_pos_array = np.array([
                        joint_pos_array_seq[self.joint_seq.index(joint)] 
                        for joint in self.config['robot']['joint_names']
                    ])
                elif prop.key == "joint_stiffness":
                    stiffness_array_seq = np.array([float(x) for x in prop.value.split(",")])
                    self.stiffness_array = np.array([
                        stiffness_array_seq[self.joint_seq.index(joint)] 
                        for joint in self.config['robot']['joint_names']
                    ])
                elif prop.key == "joint_damping":
                    damping_array_seq = np.array([float(x) for x in prop.value.split(",")])
                    self.damping_array = np.array([
                        damping_array_seq[self.joint_seq.index(joint)] 
                        for joint in self.config['robot']['joint_names']
                    ])
                elif prop.key == "action_scale":
                    self.action_scale = np.array([float(x) for x in prop.value.split(",")])
                
                logger.info(f"Policy metadata - {prop.key}: {prop.value}")
            
            # 如果找到run_path，更新motion_file路径
            if run_path:
                self._update_motion_file_path(run_path)
            
            # 加载ONNX Runtime会话
            self.policy = onnxruntime.InferenceSession(policy_path)
            logger.info(f"Policy loaded successfully from {policy_path}")
            
        except Exception as e:
            logger.error(f"Failed to load policy: {e}")
            raise
    
    def _update_motion_file_path(self, run_path: str) -> None:
        """
        根据run_path更新motion_file路径
        
        Args:
            run_path: 从ONNX元数据中提取的run_path
        """
        try:
            # 构建新的motion_file路径
            # 使用配置文件中的artifacts_base_path
            artifacts_base_path = self.config['model'].get('artifacts_base_path', '/home/wu/whole_body_tracking/artifacts')
            new_motion_file = f"{artifacts_base_path}/{run_path}:v0/motion.npz"
            
            # 检查文件是否存在
            if Path(new_motion_file).exists():
                self.config['model']['motion_file'] = new_motion_file
                logger.info(f"Updated motion_file path to: {new_motion_file}")
            else:
                # 尝试其他可能的路径格式
                alternative_paths = [
                    f"{artifacts_base_path}/{run_path}:v1/motion.npz",
                    f"{artifacts_base_path}/{run_path}/motion.npz",
                    f"{artifacts_base_path}/{run_path}_motion.npz"
                ]
                
                for alt_path in alternative_paths:
                    if Path(alt_path).exists():
                        self.config['model']['motion_file'] = alt_path
                        logger.info(f"Found alternative motion_file path: {alt_path}")
                        return
                
                logger.warning(f"Could not find motion file for run_path: {run_path}")
                logger.warning(f"Tried paths: {[new_motion_file] + alternative_paths}")
                logger.warning("Using original motion_file path from config")
                
        except Exception as e:
            logger.error(f"Failed to update motion_file path: {e}")
            logger.warning("Using original motion_file path from config")
    
    def _initialize_simulation(self) -> None:
        """
        初始化MuJoCo仿真环境
        """
        try:
            xml_path = self.config['model']['xml_path']
            self.model = mujoco.MjModel.from_xml_path(xml_path)
            self.data = mujoco.MjData(self.model)
            
            # 设置仿真时间步长
            self.model.opt.timestep = self.config['simulation']['dt']
            
            # 初始化关节位置
            if self.joint_pos_array is not None:
                self.data.qpos[7:] = self.joint_pos_array
                self.target_dof_pos = self.joint_pos_array.copy()
            
            logger.info(f"Simulation initialized with model from {xml_path}")
            
        except Exception as e:
            logger.error(f"Failed to initialize simulation: {e}")
            raise
    
    def _pd_control(self, target_q: np.ndarray, q: np.ndarray, kp: np.ndarray,
                   target_dq: np.ndarray, dq: np.ndarray, kd: np.ndarray) -> np.ndarray:
        """
        PD控制器计算关节力矩
        
        Args:
            target_q: 目标关节位置
            q: 当前关节位置
            kp: 位置增益
            target_dq: 目标关节速度
            dq: 当前关节速度
            kd: 速度增益
            
        Returns:
            计算得到的关节力矩
        """
        return (target_q - q) * kp + (target_dq - dq) * kd
    
    def _build_observation(self) -> np.ndarray:
        """
        构建策略观测向量
        
        Returns:
            观测向量
        """

# |     0     | command                           |   (58,)   |
# |     1     | motion_anchor_pos_b               |    (3,)   |
# |     2     | motion_anchor_ori_b               |    (6,)   |
# |     3     | base_lin_vel                      |    (3,)   |
# |     4     | base_ang_vel                      |    (3,)   |
# |     5     | joint_pos                         |   (29,)   |
# |     6     | joint_vel                         |   (29,)   |
# |     7     | actions                           |   (29,)   |
        if self.data is None or self.motion_data is None:
            raise RuntimeError("Simulation or motion data not initialized")
        
        # 获取当前时间步的动作数据
        motion_input_pos = self.motion_data["joint_pos"][self.timestep, :]
        motion_input_vel = self.motion_data["joint_vel"][self.timestep, :]
        motion_input = np.concatenate((motion_input_pos, motion_input_vel), axis=0)
        
        # 获取当前时间步的身体位置和姿态
        motion_pos_current = self.motion_data["body_pos_w"][self.timestep, 9, :]
        motion_quat_current = self.motion_data["body_quat_w"][self.timestep, 9, :]
        
        # 获取机器人身体位置和姿态
        body_name = self.config['robot']['body_name']
        body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if body_id == -1:
            raise ValueError(f"Body {body_name} not found in model")
        
        position = self.data.xpos[body_id]
        quaternion = self.data.xquat[body_id]
        
        # 计算锚点位置和方向
        anchor_pos, anchor_quat = MathUtils.subtract_frame_transforms_mujoco(
            position, quaternion, motion_pos_current, motion_quat_current
        )
        
        # 计算锚点方向矩阵的前两列 (6维)
        anchor_ori = np.zeros(9)
        mujoco.mju_quat2Mat(anchor_ori, anchor_quat)
        anchor_ori = anchor_ori.reshape(3, 3)[:, :2].reshape(-1)
        
        # 计算基座线速度 (世界坐标系下的线速度)
        base_lin_vel = self.data.qvel[0:3]  # 基座线速度
        
        # 构建观测向量
        obs = np.zeros(self.config['robot']['num_obs'], dtype=np.float32)
        offset = 0
        
        # 动作输入 (58维)
        obs[offset:offset + 58] = motion_input
        offset += 58
        
        # 锚点位置 (3维) - 使用计算得到的anchor_pos
        obs[offset:offset + 3] = anchor_pos
        offset += 3
        
        # 锚点方向 (6维)
        obs[offset:offset + 6] = anchor_ori
        offset += 6
        
        # 基座线速度 (3维) - 使用计算得到的base_lin_vel
        obs[offset:offset + 3] = base_lin_vel
        offset += 3

        
        # 角速度 (3维)
        angvel = MathUtils.quat_rotate_inverse_np(self.data.qpos[3:7], self.data.qvel[3:6])
        obs[offset:offset + 3] = self.data.qvel[3:6]
        offset += 3
        
        # 关节位置 (29维)
        qpos_xml = self.data.qpos[7:7 + self.config['robot']['num_actions']]
        qpos_seq = np.array([qpos_xml[self.config['robot']['joint_names'].index(joint)] 
                           for joint in self.joint_seq])
        obs[offset:offset + self.config['robot']['num_actions']] = qpos_seq - self.joint_pos_array
        offset += self.config['robot']['num_actions']
        
        # 关节速度 (29维)
        qvel_xml = self.data.qvel[6:6 + self.config['robot']['num_actions']]
        qvel_seq = np.array([qvel_xml[self.config['robot']['joint_names'].index(joint)] 
                           for joint in self.joint_seq])
        obs[offset:offset + self.config['robot']['num_actions']] = qvel_seq
        offset += self.config['robot']['num_actions']
        
        # 动作缓冲区 (29维)
        obs[offset:offset + self.config['robot']['num_actions']] = self.action_buffer
        
        # 验证观测维度
        if offset + self.config['robot']['num_actions'] != self.config['robot']['num_obs']:
            logger.warning(f"Observation dimension mismatch: expected {self.config['robot']['num_obs']}, got {offset + self.config['robot']['num_actions']}")
        
        # 记录观测信息（仅在DEBUG模式下）
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(f"Observation built: dim={len(obs)}, "
                        f"command={obs[0:58].shape}, "
                        f"anchor_pos={obs[58:61].shape}, "
                        f"anchor_ori={obs[61:67].shape}, "
                        f"base_lin_vel={obs[67:70].shape}, "
                        f"base_ang_vel={obs[70:73].shape}, "
                        f"joint_pos={obs[73:102].shape}, "
                        f"joint_vel={obs[102:131].shape}, "
                        f"actions={obs[131:160].shape}")
            logger.debug(f"anchor_pos values: {obs[58:61]}")
            logger.debug(f"base_lin_vel values: {obs[67:70]}")
        
        return obs
    
    def _run_policy(self, obs: np.ndarray) -> np.ndarray:
        """
        运行策略模型进行推理
        
        Args:
            obs: 观测向量
            
        Returns:
            动作向量
        """
        if self.policy is None:
            raise RuntimeError("Policy not loaded")
        
        try:
            # 准备输入数据
            obs_tensor = torch.from_numpy(obs).unsqueeze(0)
            time_step = np.array([self.timestep], dtype=np.float32).reshape(1, 1)
            
            # 运行策略推理
            action = self.policy.run(
                ['actions'], 
                {'obs': obs_tensor.numpy(), 'time_step': time_step}
            )[0]
            
            return np.asarray(action).reshape(-1)
            
        except Exception as e:
            logger.error(f"Policy inference failed: {e}")
            raise
    
    def _update_control(self, action: np.ndarray) -> None:
        """
        更新控制目标
        
        Args:
            action: 策略输出的动作
        """
        # 更新动作缓冲区
        self.action_buffer = action.copy()
        
        # 计算目标关节位置
        target_dof_pos = action * self.action_scale + self.joint_pos_array
        target_dof_pos = target_dof_pos.reshape(-1)
        
        # 重新排列关节顺序以匹配XML模型
        self.target_dof_pos = np.array([
            target_dof_pos[self.joint_seq.index(joint)] 
            for joint in self.config['robot']['joint_names']
        ])
    
    def _apply_control(self) -> None:
        """
        应用PD控制
        """
        if self.target_dof_pos is None:
            return
        
        # 计算PD控制力矩
        tau = self._pd_control(
            self.target_dof_pos, 
            self.data.qpos[7:], 
            self.stiffness_array,
            np.zeros_like(self.damping_array), 
            self.data.qvel[6:], 
            self.damping_array
        )
        
        # 应用控制力矩
        self.data.ctrl[:] = tau
    
    def run_simulation(self) -> None:
        """
        运行仿真主循环
        """
        try:
            # 验证配置
            self._validate_config()
            
            # 加载数据
            self._load_motion_data()
            self._load_policy()
            
            # 初始化仿真
            self._initialize_simulation()
            
            # 启动可视化
            with mujoco.viewer.launch_passive(self.model, self.data) as viewer:
                self.viewer = viewer
                logger.info("Starting simulation...")
                
                start_time = time.time()
                default_pose_duration = 5.0  # 前5秒保持默认姿态
                policy_start_time = start_time + default_pose_duration
                last_status_time = start_time
                
                logger.info(f"仿真开始，前{default_pose_duration}秒将保持默认姿态...")
                
                counter = 0
                control_decimation = self.config['simulation']['control_decimation']
                simulation_duration = self.config['simulation']['duration']
                
                while (viewer.is_running() and 
                       time.time() - start_time < simulation_duration):
                    
                    step_start = time.time()
                    current_time = time.time()
                    
                    # 前5秒保持默认姿态，不执行策略控制
                    if current_time < policy_start_time:
                        # 保持默认关节位置
                        if self.joint_pos_array is not None:
                            self.target_dof_pos = self.joint_pos_array.copy()
                        
                        # 每秒打印一次状态，避免过多输出
                        if current_time - last_status_time >= 1.0:
                            remaining_time = policy_start_time - current_time
                            logger.info(f"保持默认姿态中... 剩余时间: {remaining_time:.1f}秒")
                            last_status_time = current_time
                    else:
                        # 5秒后开始执行策略控制
                        if current_time >= policy_start_time and counter == 0:
                            logger.info("开始执行策略控制...")
                    
                    # 执行仿真步骤
                    mujoco.mj_step(self.model, self.data)
                    
                    # 应用控制
                    self._apply_control()
                    
                    counter += 1
                    
                    # 控制频率降采样
                    if counter % control_decimation == 0 and current_time >= policy_start_time:
                        try:
                            # 构建观测
                            obs = self._build_observation()
                            
                            # 运行策略
                            action = self._run_policy(obs)
                            
                            # 更新控制目标
                            self._update_control(action)
                            
                            # 更新时间步
                            self.timestep += 1
                            
                            # 检查是否超出动作数据范围
                            if self.timestep >= len(self.motion_data["joint_pos"]):
                                logger.warning("Motion data exhausted, resetting timestep")
                                self.timestep = 0
                            
                        except Exception as e:
                            logger.error(f"Control step failed: {e}")
                            break
                    
                    # 同步可视化
                    viewer.sync()
                    
                    # 时间控制
                    time_until_next_step = self.model.opt.timestep - (time.time() - step_start)
                    if time_until_next_step > 0:
                        time.sleep(time_until_next_step)
                
                logger.info("Simulation completed")
                
        except Exception as e:
            logger.error(f"Simulation failed: {e}")
            raise
        finally:
            # 清理资源
            self._cleanup()
    
    def _cleanup(self) -> None:
        """
        清理资源
        """
        if self.viewer:
            self.viewer.close()
        if self.policy:
            del self.policy
        logger.info("Resources cleaned up")


def main():
    """
    主函数
    """
    parser = argparse.ArgumentParser(description="G1机器人MuJoCo仿真部署")
    parser.add_argument(
        "--config", 
        type=str, 
        default="configs/g1_deploy.yaml",
        help="配置文件路径"
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="日志级别"
    )
    
    args = parser.parse_args()
    
    # 设置日志级别
    logging.getLogger().setLevel(getattr(logging, args.log_level))
    
    try:
        # 创建部署实例
        deployment = G1Deployment(args.config)
        
        # 运行仿真
        deployment.run_simulation()
        
    except KeyboardInterrupt:
        logger.info("Simulation interrupted by user")
    except Exception as e:
        logger.error(f"Deployment failed: {e}")
        raise


if __name__ == "__main__":
    main()
