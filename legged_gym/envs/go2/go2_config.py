from legged_gym.envs.base.legged_robot_config import LeggedRobotCfg, LeggedRobotCfgPPO

class GO2RoughCfg( LeggedRobotCfg ):
    class init_state( LeggedRobotCfg.init_state ):
        pos = [0.0, 0.0, 0.34] # x,y,z [m]   # 0.42
        default_joint_angles = { # = target angles [rad] when action = 0.0
            'FL_hip_joint': 0.1,   # [rad]
            'FR_hip_joint': -0.1,  # [rad]
            'RL_hip_joint': 0.1,   # [rad]
            'RR_hip_joint': -0.1,   # [rad]

            'FL_thigh_joint': 0.8,  # [rad]
            'FR_thigh_joint': 0.8,  # [rad]
            'RL_thigh_joint': 1.,   # [rad]
            'RR_thigh_joint': 1.,   # [rad]

            'FL_calf_joint': -1.5,   # [rad]
            'FR_calf_joint': -1.5,   # [rad]
            'RL_calf_joint': -1.5,    # [rad]
            'RR_calf_joint': -1.5,    # [rad]
        }

    class env(LeggedRobotCfg.env):
        num_observations = 45
        num_privileged_obs = 48

    class domain_rand(LeggedRobotCfg.domain_rand):
        randomize_friction = True
        friction_range = [0.2, 1.25]
        randomize_base_mass = True
        added_mass_range = [-1., 3.]
        push_robots = True
        push_interval_s = 5
        max_push_vel_xy = 1.5

    class control( LeggedRobotCfg.control ):
        # PD Drive parameters:
        control_type = 'P'
        stiffness = {'joint': 20.0}  # [N*m/rad]    # 20
        damping = {'joint': 0.5}     # [N*m*s/rad] # 0.5
        # action scale: target angle = actionScale * action + defaultAngle
        action_scale = 0.25
        # decimation: Number of control action updates @ sim DT per policy DT
        decimation = 4

    class asset( LeggedRobotCfg.asset ):
        file = '{LEGGED_GYM_ROOT_DIR}/resources/robots/go2/urdf/go2.urdf'
        name = "go2"
        foot_name = "foot"
        penalize_contacts_on = ["thigh", "calf"]
        terminate_after_contacts_on = ["base"]
        self_collisions = 1 # 1 to disable, 0 to enable...bitwise filter
  
    class rewards( LeggedRobotCfg.rewards ):
        soft_dof_pos_limit = 0.9
        base_height_target = 0.34
        class scales( LeggedRobotCfg.rewards.scales ):
            # 命令跟踪奖励
            tracking_lin_vel = 0.02      # xy velocity tracking
            tracking_ang_vel = 0.01      # yaw velocity tracking
            feet_air_time = -0.08        # swing phase tracking (force)
            feet_contact_forces = -0.08  # stance phase tracking (velocity)
            base_height = -0.2           # body height tracking
            orientation = -0.1           # body pitch tracking
            foot_clearance = -0.2        # raibert heuristic footswing tracking
            foot_height = -0.6           # footswing height tracking
            
            # 其他惩罚项
            lin_vel_z = -0.0004          # z velocity
            ang_vel_xy = -0.00002        # roll-pitch velocity
            foot_slip = -0.0008          # foot slip
            collision = -0.02            # thigh/calf collision
            dof_pos_limits = -0.2        # joint limit violation
            torques = -0.00002           # joint torques
            dof_vel = -0.00002           # joint velocities
            dof_acc = -0.000000005       # joint accelerations
            action_rate = -0.002         # action smoothing
            action_smoothness = -0.002   # action smoothing, 2nd order
        foot_clearance_target = 0.05


class GO2RoughCfgPPO( LeggedRobotCfgPPO ):
    class algorithm( LeggedRobotCfgPPO.algorithm ):
        entropy_coef = 0.01
    class runner( LeggedRobotCfgPPO.runner ):
        run_name = ''
        experiment_name = 'rough_go2'
        save_interval = 200
        # checkpoint = None
        max_iterations = 2000
        resume = False
