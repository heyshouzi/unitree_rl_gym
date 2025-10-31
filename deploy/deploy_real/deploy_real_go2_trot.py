from legged_gym import LEGGED_GYM_ROOT_DIR
import numpy as np
import time
import torch

from unitree_sdk2py.core.channel import ChannelPublisher,ChannelSubscriber,ChannelFactoryInitialize
from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowCmd_,unitree_go_msg_dds__LowState_
from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowCmd_ as LowCmdGo
from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_ as LowStateGo

from unitree_sdk2py.utils.crc import CRC

from common.command_helper import create_zero_cmd,create_damping_cmd
from common.rotation_helper import get_gravity_orientation
from common.remote_controller import RemoteController, KeyMap
from deploy.deploy_real.config_go2 import Config
from collections import deque
HIGHLEVEL = 0xEE
LOWLEVEL = 0xFF
TRIGERLEVEL = 0xF0
PosStopF = 2.146e9
VelStopF = 16000.0


def init_cmd_go2(cmd:LowCmdGo):
    cmd.head[0] = 0xFE
    cmd.head[1] = 0xEF
    cmd.level_flag = 0xFF
    cmd.gpio = 0
    for i in range(12):
        cmd.motor_cmd[i].mode = 0x0A  # 0x01
        cmd.motor_cmd[i].q = PosStopF
        cmd.motor_cmd[i].dq = VelStopF  # or qd
        cmd.motor_cmd[i].kp = 0.0
        cmd.motor_cmd[i].kd = 0.0
        cmd.motor_cmd[i].tau = 0.0


class Controller:
    def __init__(self,config:Config) -> None:
        self.config = config
        self.remote_controller = RemoteController()
        self.use_remote_controller = True   
        self.policy = torch.jit.load(config.policy_path)
        self._warm_up()
        self.history_obs = deque(maxlen=3)

        self.qj = np.zeros(config.num_actions,dtype=np.float32)
        self.dqj = np.zeros(config.num_actions,dtype=np.float32)
        self.action = np.zeros(config.num_actions,dtype=np.float32)
        self.target_dof_pos = config.default_angles.copy()
        self.obs = np.zeros(config.num_obs,dtype=np.float32)
        self.frame_stack = config.frame_stack
        self.cmd = np.array([0.0, 0.0, 0.0],dtype=np.float32)
        self.counter = 0

        self.low_cmd = unitree_go_msg_dds__LowCmd_()
        self.low_state = unitree_go_msg_dds__LowState_()
        self.lowcmd_publisher = ChannelPublisher(config.lowcmd_topic,LowCmdGo)
        self.lowcmd_publisher.Init()
        self.lowstate_subscriber = ChannelSubscriber(config.lowstate_topic,LowStateGo)
        self.lowstate_subscriber.Init(self.LowStateHandler,10)
        # self.replay_buffer = ReplayBuffer(max_replay_buffer_size=200,flag='real_new')

        self.wait_for_low_state()
        init_cmd_go2(self.low_cmd)

    def _warm_up(self):
        # 使用 config.num_obs 保证与部署时 obs 长度一致
        obs = torch.ones((1, self.config.num_obs * self.config.frame_stack), dtype=torch.float32)
        for _ in range(10):
            _ = self.policy(obs)
        print('Network has been warmed up.')

    def wait_for_low_state(self):
        while self.low_state.tick == 0:
            time.sleep(self.config.control_dt)
        print("Successfully connected to the robot.")

    def LowStateHandler(self,msg:LowStateGo):
        self.low_state = msg
        self.remote_controller.set(self.low_state.wireless_remote)

    def send_cmd(self,cmd:LowCmdGo):
        cmd.crc = CRC().Crc(cmd)
        self.lowcmd_publisher.Write(cmd)

    def zero_torque_state(self):
        print("Enter zero torque state.")
        print("Waiting for the start signal...")
        while self.remote_controller.button[KeyMap.start] != 1:
            create_zero_cmd(self.low_cmd)
            self.send_cmd(self.low_cmd)
            time.sleep(self.config.control_dt)


    def move_to_default_pos(self):
        print('Moving to default pos.')
        total_time = 2
        num_step = int(total_time / self.config.control_dt)

        dof_idx = self.config.joint2motor_idx
        default_pos = self.config.default_angles
        

        init_dof_pos = np.zeros(12,dtype=np.float32)
        for i in range(12):
            init_dof_pos[i] = self.low_state.motor_state[dof_idx[i]].q

        for i in range(num_step):
            alpha = i / num_step
            for j in range(12):
                motor_idx = dof_idx[j]
                target_pos = default_pos[j]
                self.low_cmd.motor_cmd[motor_idx].q = init_dof_pos[j] * (1 - alpha) + target_pos * alpha
                self.low_cmd.motor_cmd[motor_idx].dq = 0.0  # qd
                self.low_cmd.motor_cmd[motor_idx].kp = self.config.kps[j]
                self.low_cmd.motor_cmd[motor_idx].kd = self.config.kds[j]
                self.low_cmd.motor_cmd[motor_idx].tau = 0.0
            self.send_cmd(self.low_cmd)
            time.sleep(self.config.control_dt)


    def default_pos_state(self):
        print("Enter default pos state.")
        print("Waiting for the Button A signal...")
        while self.remote_controller.button[KeyMap.A] != 1:
            for i in range(12):
                motor_idx = self.config.joint2motor_idx[i]
                self.low_cmd.motor_cmd[motor_idx].q = self.config.default_angles[i]
                self.low_cmd.motor_cmd[motor_idx].dq = 0.0  # qd
                self.low_cmd.motor_cmd[motor_idx].kp = self.config.kps[i]
                self.low_cmd.motor_cmd[motor_idx].kd = self.config.kds[i]
                self.low_cmd.motor_cmd[motor_idx].tau = 0
            self.send_cmd(self.low_cmd)
            time.sleep(self.config.control_dt)


    def run(self):
        self.counter += 1
        for i in range(12):
            self.qj[i] = self.low_state.motor_state[self.config.joint2motor_idx[i]].q
            self.dqj[i] = self.low_state.motor_state[self.config.joint2motor_idx[i]].dq

        # imu: 期望得到长度为3的一维向量
        ang_vel = np.array(self.low_state.imu_state.gyroscope, dtype=np.float32).ravel() * self.config.obs_scales_ang_vel
        quat = self.low_state.imu_state.quaternion
        gravity_orientation = np.array(get_gravity_orientation(quat), dtype=np.float32).ravel()

        # remote controller 命令
        self.cmd[0] = self.remote_controller.ly
        self.cmd[1] = self.remote_controller.lx * -1
        self.cmd[2] = self.remote_controller.rx * -1

        qj_obs = (self.qj.copy() - self.config.default_angles) * self.config.obs_scales_dof_pos
        dqj_obs = self.dqj.copy() * self.config.obs_scales_dof_vel
        

        period = 0.5
        count = self.counter * self.config.control_dt
        phase = (count % period) / period
        sin_phase = np.sin(2 * np.pi * phase)
        cos_phase = np.cos(2 * np.pi * phase)

        # 填充 obs（按连续索引，确保总长度为 config.num_obs）
        self.obs[:] = 0.0  # 先清零
        self.obs[0] = float(sin_phase)
        self.obs[1] = float(cos_phase)
        # 注意切片赋值需要形状一致
        self.obs[2:5] = self.cmd * self.config.command_scale
        self.obs[5:8] = ang_vel.reshape(-1)[:3]
        self.obs[8:11] = gravity_orientation.reshape(-1)[:3]

        self.obs[11:23] = qj_obs.reshape(-1)[:12]
        self.obs[23:35] = dqj_obs.reshape(-1)[:12]

        # action 保持上一步策略的输出；第一次循环 action 可能为 0
        self.obs[35:47] = self.action.reshape(-1)[:12]


        # 更新历史观测
        self.history_obs.append(self.obs.copy())

        # 保证 obs_tensor 维度 = num_obs * frame_stack
        stacked_obs = list(self.history_obs)[-self.frame_stack:]  # 只取最新 frame_stack 帧
        # 如果不足 frame_stack，则前面补零
        if len(stacked_obs) < self.frame_stack:
            pad_obs = [np.zeros(self.config.single_obs, dtype=np.float32) for _ in range(self.frame_stack - len(stacked_obs))]
            stacked_obs = pad_obs + stacked_obs

        obs_arr = np.stack(stacked_obs)
        obs_flat = obs_arr.reshape(-1).astype(np.float32)
        obs_tensor = torch.from_numpy(obs_flat).unsqueeze(0)
        # # 更新历史观测
        # self.history_obs.append(self.obs.copy())
        # # 如果历史观测不足，填充零
        # if len(self.history_obs) < self.frame_stack:
        #     pad_obs = [np.zeros(self.config.single_obs, dtype=np.float32) for _ in range(self.frame_stack - len(self.history_obs))]
        #     stacked_obs = list(pad_obs) + list(self.history_obs)
        # else:
        #     stacked_obs = list(self.history_obs)
        # # 转为 tensor 并前向
        # obs_arr = np.stack(stacked_obs)  

        # # 2) flatten -> (frame_stack * single_obs,)
        # obs_flat = obs_arr.reshape(-1).astype(np.float32)
        # obs_tensor = torch.from_numpy(obs_flat).unsqueeze(0)

        # 计算推理时间
        start_time = time.time()
        self.action = self.policy(obs_tensor).detach().cpu().numpy().squeeze()
        

        target_dof_pos = self.config.default_angles + self.action * self.config.action_scale

        for i in range(12):
            motor_idx = self.config.joint2motor_idx[i]
            self.low_cmd.motor_cmd[motor_idx].q = float(target_dof_pos[i])
            # 修正这里：不要把 config 赋给 dq，应赋标量（期望速度或 0）
            self.low_cmd.motor_cmd[motor_idx].dq = 0.0
            self.low_cmd.motor_cmd[motor_idx].kp = float(self.config.kps[i])
            self.low_cmd.motor_cmd[motor_idx].kd = float(self.config.kds[i])
            self.low_cmd.motor_cmd[motor_idx].tau = 0.0

        self.send_cmd(self.low_cmd)
        inference_time = time.time() - start_time
        time.sleep(self.config.control_dt)

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("net", type=str, help="network interface")
    args = parser.parse_args()

    config_path = f"{LEGGED_GYM_ROOT_DIR}/deploy/deploy_real/configs/go2_trot.yaml"
    config = Config(config_path)

    ChannelFactoryInitialize(0, args.net)

    controller = Controller(config)

    controller.zero_torque_state()
    controller.move_to_default_pos()
    controller.default_pos_state()

    while True:
        try:
            controller.run()
            if controller.remote_controller.button[KeyMap.select] == 1:
                controller.move_to_default_pos()
                break
        except KeyboardInterrupt:
            break


    create_damping_cmd(controller.low_cmd)
    controller.send_cmd(controller.low_cmd)
    print('Exit')