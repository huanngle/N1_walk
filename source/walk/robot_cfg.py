from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg
from isaaclab.actuators import ImplicitActuatorCfg

_THIS_DIR = Path(__file__).parent

USD_PATH = _THIS_DIR.parent.parent / "robots" / "N1" / "urdf" / "N1_main_body_raw" / "N1_main_body_raw.usd"

ACTION_JOINTS_13 = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_pitch_joint",
    "left_ankle_roll_joint",
    "left_ankle_pitch_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_pitch_joint",
    "right_ankle_roll_joint",
    "right_ankle_pitch_joint",
    "waist_yaw_joint",
]

HUAN_ROBOT_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",

    spawn=sim_utils.UsdFileCfg(
        usd_path=str(USD_PATH),
        activate_contact_sensors=True,
    ),

    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.7),
        joint_pos={
            "left_hip_pitch_joint": -0.2,
            "left_knee_pitch_joint": 0.4,
            "left_ankle_pitch_joint": -0.2,
            "right_hip_pitch_joint": -0.2,
            "right_knee_pitch_joint": 0.4,
            "right_ankle_pitch_joint": -0.2,
            "left_hip_roll_joint": 0.0,
            "left_hip_yaw_joint": 0.0,
            "left_ankle_roll_joint": 0.0,
            "right_hip_roll_joint": 0.0,
            "right_hip_yaw_joint": 0.0,
            "right_ankle_roll_joint": 0.0,
            "waist_yaw_joint": 0.0,
        },
    ),

    actuators={
        "joints": ImplicitActuatorCfg(
            joint_names_expr=ACTION_JOINTS_13,
            stiffness=200.0,
            damping=15.0,
        )
    },
)