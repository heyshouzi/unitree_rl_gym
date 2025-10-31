from legged_gym import LEGGED_GYM_ROOT_DIR, LEGGED_GYM_ENVS_DIR

from legged_gym.envs.go2.go2_config import GO2RoughCfg, GO2RoughCfgPPO
from legged_gym.envs.h1.h1_config import H1RoughCfg, H1RoughCfgPPO
from legged_gym.envs.h1.h1_env import H1Robot
from legged_gym.envs.h1_2.h1_2_config import H1_2RoughCfg, H1_2RoughCfgPPO
from legged_gym.envs.h1_2.h1_2_env import H1_2Robot
from legged_gym.envs.g1.g1_config import G1RoughCfg, G1RoughCfgPPO
from legged_gym.envs.g1.g1_env import G1Robot
from .base.legged_robot import LeggedRobot
from legged_gym.envs.go2.go2_env import Go2Robot
from legged_gym.utils.task_registry import task_registry
from legged_gym.envs.go2.go2.go2_handstand.go2_handstand_config import Go2HandstandCfg, Go2HandstandCfgPPO
from legged_gym.envs.go2.go2.go2_handstand.go2_handstand import Go2Handstand
from legged_gym.envs.go2.go2.go2_wtw.go2_wtw_config import GO2WTWCfg, GO2WTWCfgPPO
from legged_gym.envs.go2.go2.go2_wtw.go2_wtw import GO2WTW

from legged_gym.envs.go2.go2.go2_trot.go2_trot_config import Go2TrotCfg, Go2TrotCfgPPO
from legged_gym.envs.go2.go2.go2_trot.go2_trot import Go2Trot
from legged_gym.envs.go2w.go2w_config import GO2WRoughCfg, GO2WRoughCfgPPO
from legged_gym.envs.go2w.go2w import Go2w

task_registry.register("go2",Go2Robot,GO2RoughCfg(),GO2RoughCfgPPO())

task_registry.register( "h1", H1Robot, H1RoughCfg(), H1RoughCfgPPO())
task_registry.register( "h1_2", H1_2Robot, H1_2RoughCfg(), H1_2RoughCfgPPO())
task_registry.register( "g1", G1Robot, G1RoughCfg(), G1RoughCfgPPO())
task_registry.register("go2_handstand",Go2Handstand,Go2HandstandCfg(),Go2HandstandCfgPPO())
task_registry.register("go2_wtw",GO2WTW,GO2WTWCfg(),GO2WTWCfgPPO())
task_registry.register("go2_trot",Go2Trot,Go2TrotCfg(),Go2TrotCfgPPO())
task_registry.register( "go2w", Go2w, GO2WRoughCfg(), GO2WRoughCfgPPO())