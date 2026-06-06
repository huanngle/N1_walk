import math
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass

from . import mdp
from .robot_cfg import HUAN_ROBOT_CFG


# ============================================================
# Controlled joints (13 DOFs: legs + waist)
# ============================================================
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

LEFT_FOOT_BODY = "left_foot_pitch_link"
RIGHT_FOOT_BODY = "right_foot_pitch_link"
UNDESIRED_CONTACT_BODIES = ["base_link"]


# ============================================================
# Joint limits / default pose for action scaling
# ============================================================
ACTIONS_MAX_13 = {
    "left_hip_pitch_joint": 2.618,
    "left_hip_roll_joint": 1.571,
    "left_hip_yaw_joint": 1.571,
    "left_knee_pitch_joint": 2.356,
    "left_ankle_roll_joint": 0.436,
    "left_ankle_pitch_joint": 0.785,
    "right_hip_pitch_joint": 2.618,
    "right_hip_roll_joint": 0.262,
    "right_hip_yaw_joint": 1.571,
    "right_knee_pitch_joint": 2.356,
    "right_ankle_roll_joint": 0.436,
    "right_ankle_pitch_joint": 0.785,
    "waist_yaw_joint": 2.618,
}

ACTIONS_MIN_13 = {
    "left_hip_pitch_joint": -2.618,
    "left_hip_roll_joint": -0.262,
    "left_hip_yaw_joint": -1.571,
    "left_knee_pitch_joint": -0.087,
    "left_ankle_roll_joint": -0.436,
    "left_ankle_pitch_joint": -0.785,
    "right_hip_pitch_joint": -2.618,
    "right_hip_roll_joint": -1.571,
    "right_hip_yaw_joint": -1.571,
    "right_knee_pitch_joint": -0.087,
    "right_ankle_roll_joint": -0.436,
    "right_ankle_pitch_joint": -0.785,
    "waist_yaw_joint": -2.618,
}

DEFAULT_JOINT_ANGLES_13 = {
    "left_hip_pitch_joint": math.radians(-14.0),
    "left_hip_roll_joint": 0.0,
    "left_hip_yaw_joint": 0.0,
    "left_knee_pitch_joint": math.radians(29.5),
    "left_ankle_roll_joint": 0.0,
    "left_ankle_pitch_joint": math.radians(-13.7),
    "right_hip_pitch_joint": math.radians(-14.0),
    "right_hip_roll_joint": 0.0,
    "right_hip_yaw_joint": 0.0,
    "right_knee_pitch_joint": math.radians(29.5),
    "right_ankle_roll_joint": 0.0,
    "right_ankle_pitch_joint": math.radians(-13.7),
    "waist_yaw_joint": 0.0,
}

# map policy output in [-1, 1] to joint target 
ACTION_OFFSET_BY_JOINT = {}
ACTION_SCALE_BY_JOINT = {}
for joint_name in ACTION_JOINTS_13:
    q0 = float(DEFAULT_JOINT_ANGLES_13[joint_name])
    qmin = float(ACTIONS_MIN_13[joint_name])
    qmax = float(ACTIONS_MAX_13[joint_name])

    pos_room = qmax - q0
    neg_room = q0 - qmin

    scale = max(1.0e-6, min(pos_room, neg_room) * 0.35)

    ACTION_OFFSET_BY_JOINT[joint_name] = q0
    ACTION_SCALE_BY_JOINT[joint_name] = scale

# check to ensure action targets are within joint limits [-1,1]
for joint_name in ACTION_JOINTS_13:
    qmin = ACTIONS_MIN_13[joint_name]
    qmax = ACTIONS_MAX_13[joint_name]
    offset = ACTION_OFFSET_BY_JOINT[joint_name]
    scale = ACTION_SCALE_BY_JOINT[joint_name]

    target_min = offset - scale
    target_max = offset + scale

    if target_min < qmin or target_max > qmax:
        print("WARNING:", joint_name, "out of limit")

# ============================================================
# Local observation helpers
# ============================================================
def obs_base_lin_vel(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    return robot.data.root_lin_vel_b


def obs_base_ang_vel(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    return robot.data.root_ang_vel_b


def obs_projected_gravity(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    return robot.data.projected_gravity_b


def obs_velocity_commands(env, command_name: str = "base_velocity") -> torch.Tensor:
    return env.command_manager.get_command(command_name)


def obs_joint_pos_rel(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    joint_pos = robot.data.joint_pos[:, asset_cfg.joint_ids]
    default_joint_pos = robot.data.default_joint_pos[:, asset_cfg.joint_ids]
    return joint_pos - default_joint_pos


def obs_joint_vel_rel(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    return robot.data.joint_vel[:, asset_cfg.joint_ids]


def obs_last_action(env) -> torch.Tensor:
    if hasattr(env.action_manager, "prev_action"):
        return env.action_manager.prev_action
    if hasattr(env.action_manager, "action"):
        return env.action_manager.action
    return torch.zeros((env.num_envs, len(ACTION_JOINTS_13)), device=env.device, dtype=torch.float32)


# ============================================================
# Local reset helper
# ============================================================
def reset_joints_around_default(env, env_ids, pos_noise_scale: float = 0.03):
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    elif not torch.is_tensor(env_ids):
        env_ids = torch.tensor(env_ids, device=env.device, dtype=torch.long)
    else:
        env_ids = env_ids.to(device=env.device, dtype=torch.long)

    robot = env.scene["robot"]

    if hasattr(robot, "joint_names"):
        all_joint_names = list(robot.joint_names)
    elif hasattr(robot.data, "joint_names"):
        all_joint_names = list(robot.data.joint_names)
    elif hasattr(robot, "dof_names"):
        all_joint_names = list(robot.dof_names)
    elif hasattr(robot.data, "dof_names"):
        all_joint_names = list(robot.data.dof_names)
    else:
        raise AttributeError("Could not find robot joint names.")

    joint_pos = robot.data.default_joint_pos[env_ids].clone()
    joint_vel = robot.data.default_joint_vel[env_ids].clone()

    for joint_index, joint_name in enumerate(all_joint_names):
        if joint_name in ACTION_JOINTS_13:
            local_scale = float(ACTION_SCALE_BY_JOINT[joint_name]) * pos_noise_scale
            noise = (2.0 * torch.rand((env_ids.numel(),), device=env.device) - 1.0) * local_scale
            joint_pos[:, joint_index] = joint_pos[:, joint_index] + noise

    if hasattr(robot, "write_joint_state_to_sim"):
        robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)
    else:
        if hasattr(robot, "write_joint_positions_to_sim"):
            robot.write_joint_positions_to_sim(joint_pos, env_ids=env_ids)
        if hasattr(robot, "write_joint_velocities_to_sim"):
            robot.write_joint_velocities_to_sim(joint_vel, env_ids=env_ids)


# ============================================================
# Local reward helpers
# ============================================================
def rew_upright_l2(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    gravity_b = robot.data.projected_gravity_b
    return torch.sum(torch.square(gravity_b[:, :2]), dim=1)


def rew_joint_acc_l2(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    if hasattr(robot.data, "joint_acc"):
        joint_acc = robot.data.joint_acc[:, asset_cfg.joint_ids]
        return torch.sum(torch.square(joint_acc), dim=1)
    return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)


def rew_action_rate_l2(env) -> torch.Tensor:
    if hasattr(env.action_manager, "action") and hasattr(env.action_manager, "prev_action"):
        return torch.sum(torch.square(env.action_manager.action - env.action_manager.prev_action), dim=1)
    return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)


def rew_joint_torques_l2(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]

    for attr_name in ("applied_torque", "applied_torques", "joint_torques", "computed_torque"):
        if hasattr(robot.data, attr_name):
            joint_torques = getattr(robot.data, attr_name)[:, asset_cfg.joint_ids]
            return torch.sum(torch.square(joint_torques), dim=1)

    return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)


# ============================================================
# Scene
# ============================================================
@configclass
class LocoSceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        debug_vis=False,
    )

    robot: ArticulationCfg = HUAN_ROBOT_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*",
        update_period=0.0,
        history_length=8,
        track_air_time=True,
        debug_vis=False,
    )


# ============================================================
# Commands
# ============================================================
@configclass
class LocoCommandsCfg:
    base_velocity = mdp.UniformVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.3,
        rel_heading_envs=0.0,
        heading_command=False,
        debug_vis=False,
        ranges=mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(0.05, 0.25),
            lin_vel_y=(0.0, 0.0),
            ang_vel_z=(0.0, 0.0),
            heading=(0.0, 0.0),
        ),
    )


# ============================================================
# Actions
# ============================================================
@configclass
class LocoActionsCfg:
    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=ACTION_JOINTS_13,
        scale=ACTION_SCALE_BY_JOINT,
        offset=ACTION_OFFSET_BY_JOINT,
        use_default_offset=False,
    )


# ============================================================
# Observations
# ============================================================
@configclass
class LocoObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        base_lin_vel = ObsTerm(func=obs_base_lin_vel, params={"asset_cfg": SceneEntityCfg("robot")})
        base_ang_vel = ObsTerm(func=obs_base_ang_vel, params={"asset_cfg": SceneEntityCfg("robot")})
        projected_gravity = ObsTerm(func=obs_projected_gravity, params={"asset_cfg": SceneEntityCfg("robot")})
        velocity_commands = ObsTerm(func=obs_velocity_commands, params={"command_name": "base_velocity"})
        joint_pos = ObsTerm(
            func=obs_joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=ACTION_JOINTS_13)},
        )
        joint_vel = ObsTerm(
            func=obs_joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=ACTION_JOINTS_13)},
        )
        actions = ObsTerm(func=obs_last_action)
        height_scan = ObsTerm(func=mdp.height_scan, params={"num_rays": 8})

        def __post_init__(self):
            self.concatenate_terms = True
            self.enable_corruption = True

    @configclass
    class CriticCfg(ObsGroup):
        base_lin_vel = ObsTerm(func=obs_base_lin_vel, params={"asset_cfg": SceneEntityCfg("robot")})
        base_ang_vel = ObsTerm(func=obs_base_ang_vel, params={"asset_cfg": SceneEntityCfg("robot")})
        projected_gravity = ObsTerm(func=obs_projected_gravity, params={"asset_cfg": SceneEntityCfg("robot")})
        velocity_commands = ObsTerm(func=obs_velocity_commands, params={"command_name": "base_velocity"})
        joint_pos = ObsTerm(
            func=obs_joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=ACTION_JOINTS_13)},
        )
        joint_vel = ObsTerm(
            func=obs_joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=ACTION_JOINTS_13)},
        )
        actions = ObsTerm(func=obs_last_action)

        base_height = ObsTerm(
            func=mdp.base_height_obs,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        feet_contact = ObsTerm(
            func=mdp.feet_contact_state,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[LEFT_FOOT_BODY, RIGHT_FOOT_BODY]),
                "force_threshold": 1.0,
            },
        )
        feet_speed_xy = ObsTerm(
            func=mdp.feet_speed_xy_obs,
            params={"asset_cfg": SceneEntityCfg("robot", body_names=[LEFT_FOOT_BODY, RIGHT_FOOT_BODY])},
        )
        surrounding_height_offsets = ObsTerm(
            func=mdp.surrounding_height_offsets,
            params={"num_points": 8},
        )
        height_scan = ObsTerm(func=mdp.height_scan, params={"num_rays": 8})

        def __post_init__(self):
            self.concatenate_terms = True
            self.enable_corruption = False

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


# ============================================================
# Reset events
# ============================================================
@configclass
class LocoEventsCfg:
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {
                "x": (-0.05, 0.05),
                "y": (-0.05, 0.05),
                "roll": (-0.02, 0.02),
                "pitch": (-0.02, 0.02),
                "yaw": (-0.2, 0.2),
            },
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
        },
    )

    reset_joints = EventTerm(
        func=reset_joints_around_default,
        mode="reset",
        params={"pos_noise_scale": 0.03},
    )


# ============================================================
# Rewards
# ============================================================
@configclass
class LocoRewardsCfg:
    terminating = RewTerm(func=mdp.is_terminated, weight=-50.0)

    track_vx = RewTerm(
        func=mdp.track_forward_vel_exp,
        weight=1.5,
        params={
            "command_name": "base_velocity",
            "std": 0.5,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )

    track_yaw = RewTerm(
        func=mdp.track_yaw_rate_exp,
        weight=0.5,
        params={
            "command_name": "base_velocity",
            "std": 0.5,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )

    upright = RewTerm(
        func=rew_upright_l2,
        weight=-0.7,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )

    height = RewTerm(
        func=mdp.base_height_l2,
        weight=-1.0,
        params={
            "target_height": 0.68,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )

    foot_slip = RewTerm(
        func=mdp.feet_slide_penalty,
        weight=-0.5,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[LEFT_FOOT_BODY, RIGHT_FOOT_BODY]),
            "vel_threshold": 0.1,
            "force_threshold": 1.0,
            "asset_cfg": SceneEntityCfg("robot", body_names=[LEFT_FOOT_BODY, RIGHT_FOOT_BODY]),
        },
    )

    feet_air_time = RewTerm(
        func=mdp.feet_air_time_reward,
        weight=0.2,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[LEFT_FOOT_BODY, RIGHT_FOOT_BODY]),
            "threshold": 0.2,
            "min_speed": 0.05,
        },
    )

    pose = RewTerm(
        func=mdp.joint_pos_default_l1,
        weight=-0.05,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=ACTION_JOINTS_13)},
    )

    base_z_vel = RewTerm(
        func=mdp.base_z_lin_vel_l2,
        weight=-0.35,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )

    joint_acc = RewTerm(
        func=rew_joint_acc_l2,
        weight=-5.0e-5,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=ACTION_JOINTS_13)},
    )

    smooth = RewTerm(
        func=rew_action_rate_l2,
        weight=-0.005,
    )

    effort = RewTerm(
        func=rew_joint_torques_l2,
        weight=-1.0e-6,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=ACTION_JOINTS_13)},
    )

    joint_limit = RewTerm(
        func=mdp.joint_pos_limit_l1,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=ACTION_JOINTS_13)},
    )

    undesired_contact = RewTerm(
        func=mdp.undesired_contact_penalty,
        weight=-1.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=UNDESIRED_CONTACT_BODIES),
            "force_threshold": 1.0,
        },
    )


# ============================================================
# Terminations
# ============================================================
@configclass
class LocoTerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)

    fall = DoneTerm(
        func=mdp.fall_by_height,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "min_height": 0.42,
        },
    )

    bad_orientation = DoneTerm(
        func=mdp.bad_orientation,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "limit": 1.0,
        },
    )

    undesired_contact = DoneTerm(
        func=mdp.undesired_contact_termination,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=UNDESIRED_CONTACT_BODIES),
            "force_threshold": 1.0,
        },
    )


# ============================================================
# Env config
# ============================================================
@configclass
class HuanLocomotionEnvCfg(ManagerBasedRLEnvCfg):
    scene: LocoSceneCfg = LocoSceneCfg(num_envs=512, env_spacing=2.0)
    observations: LocoObservationsCfg = LocoObservationsCfg()
    actions: LocoActionsCfg = LocoActionsCfg()
    commands: LocoCommandsCfg = LocoCommandsCfg()
    rewards: LocoRewardsCfg = LocoRewardsCfg()
    events: LocoEventsCfg = LocoEventsCfg()
    terminations: LocoTerminationsCfg = LocoTerminationsCfg()

    def __post_init__(self):
        self.sim.dt = 0.002
        self.decimation = 5
        self.episode_length_s = 20.0
        self.sim.render_interval = self.decimation

        if self.scene.contact_forces is not None:
            self.scene.contact_forces.update_period = 0.0

        self.viewer.eye = (6.0, 0.0, 3.0)
        self.sim.physx.enable_external_forces_every_iteration = True
        self.sim.physx.solver_velocity_iteration_count = 1