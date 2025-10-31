import mujoco
import mujoco.viewer
import numpy as np
from legged_gym import LEGGED_GYM_ROOT_DIR
import torch  
import yaml
import time
from pynput import keyboard

# --------------------- 辅助函数 ---------------------
def get_gravity_orientation(quaternion):
    qw, qx, qy, qz = quaternion
    gravity_orientation = np.zeros(3)
    gravity_orientation[0] = 2 * (-qz * qx + qw * qy)
    gravity_orientation[1] = -2 * (qz * qy + qw * qx)
    gravity_orientation[2] = 1 - 2 * (qw * qw + qz * qz)
    return gravity_orientation

def pd_control(target_q, q, kp, target_dq, dq, kd):
    """Calculates torques from position commands with clipping"""
    return np.clip((target_q - q) * kp + (target_dq - dq) * kd, -25, 25)

# --------------------- 键盘控制 ---------------------
cmd = np.zeros(3, dtype=np.float32)  # 初始化 cmd
key_state = {'2': False, '8': False, '4': False, '6': False, '7': False, '9': False}

def on_press(key):
    try:
        if key.char in key_state:
            key_state[key.char] = True
        elif key.char == '1':
            cmd[:] = 0
    except AttributeError:
        pass

def on_release(key):
    try:
        if key.char in key_state:
            key_state[key.char] = False
    except AttributeError:
        pass

listener = keyboard.Listener(on_press=on_press, on_release=on_release)
listener.start()

# --------------------- 主函数 ---------------------
if __name__ == "__main__":
    # 读取配置文件
    import argparse
    parser = argparse.ArgumentParser()
    # parser.add_argument("config_file", type=str, help="config file name in the config folder")
    args = parser.parse_args()
    config_file = "go2_standhand.yaml"

    with open(f"{LEGGED_GYM_ROOT_DIR}/deploy/deploy_mujoco/configs/{config_file}", "r") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
        policy_path = config["policy_path"].replace("{LEGGED_GYM_ROOT_DIR}", LEGGED_GYM_ROOT_DIR)
        xml_path = config["xml_path"].replace("{LEGGED_GYM_ROOT_DIR}", LEGGED_GYM_ROOT_DIR)

        simulation_dt = config["simulation_dt"]
        control_decimation = config["control_decimation"]

        kps = np.array(config["kps"], dtype=np.float32)
        kds = np.array(config["kds"], dtype=np.float32)
        default_angles = np.array(config["default_angles"], dtype=np.float32)

        ang_vel_scale = config["ang_vel_scale"]
        dof_pos_scale = config["dof_pos_scale"]
        dof_vel_scale = config["dof_vel_scale"]
        action_scale = config["action_scale"]
        cmd_scale = np.array(config["cmd_scale"], dtype=np.float32)

        num_actions = config["num_actions"]
        num_obs = config["num_obs"]

        cmd[:] = np.array(config["cmd_init"], dtype=np.float32)

    # 上下文变量
    action = np.zeros(num_actions, dtype=np.float32)
    target_dof_pos = default_angles.copy()
    obs = np.zeros(num_obs, dtype=np.float32)
    counter = 0

    # 加载模型与数据
    m = mujoco.MjModel.from_xml_path(xml_path)
    d = mujoco.MjData(m)
    m.opt.timestep = simulation_dt

    # 加载策略
    policy = torch.jit.load(policy_path)

    # 启动仿真
    with mujoco.viewer.launch_passive(m, d) as viewer:
        start_time = time.time()
        while viewer.is_running():
            step_start = time.time()

            # ----------- 键盘控制更新 cmd -----------
            if key_state['8']: cmd[0] += 0.1
            if key_state['2']: cmd[0] -= 0.1
            if key_state['4']: cmd[1] += 0.1
            if key_state['6']: cmd[1] -= 0.1
            if key_state['7']: cmd[2] += 0.1
            if key_state['9']: cmd[2] -= 0.1

            # ----------- PD 控制 -----------
            if time.time() - start_time < 3.0:
                tau = pd_control(default_angles, d.qpos[7:], kps, np.zeros_like(kds), d.qvel[6:], kds)
            else:
                tau = pd_control(target_dof_pos, d.qpos[7:], kps, np.zeros_like(kds), d.qvel[6:], kds)
            d.ctrl[:] = tau

            mujoco.mj_step(m, d)
            counter += 1

            # ----------- 策略控制与观测 ----------- 
            if counter % control_decimation == 0:
                qj = (d.qpos[7:] - default_angles) * dof_pos_scale
                dqj = d.qvel[6:] * dof_vel_scale
                quat = d.qpos[3:7]
                omega = d.qvel[3:6] * ang_vel_scale
                gravity_orientation = get_gravity_orientation(quat)

                # 步态周期
                period = 2.0
                phase = (counter * simulation_dt) % period / period
                sin_phase = np.sin(2 * np.pi * phase)
                cos_phase = np.cos(2 * np.pi * phase)

                # 构造 obs
                obs[:2] = np.array([sin_phase, cos_phase])
                obs[2:5] = omega
                obs[5:8] = gravity_orientation
                obs[8:11] = cmd * cmd_scale
                obs[11:11+num_actions] = qj
                obs[11+num_actions:11+2*num_actions] = dqj
                obs[11+2*num_actions:11+3*num_actions] = action

                obs_tensor = torch.from_numpy(obs).unsqueeze(0)
                action = policy(obs_tensor).detach().numpy().squeeze()
                target_dof_pos = action * action_scale + default_angles

            viewer.sync()

            # ----------- 时间控制 -----------
            time_until_next_step = m.opt.timestep - (time.time() - step_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)
