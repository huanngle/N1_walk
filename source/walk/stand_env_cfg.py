import math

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


@configclass
class StandSceneCfg(InteractiveSceneCfg):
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
        history_length=3,
        track_air_time=False,
        debug_vis=False,
    )


@configclass
class StandActionsCfg:
    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=ACTION_JOINTS_13,
        scale=0.15,
        use_default_offset=True,
    )


@configclass
class StandObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        velocity_commands = ObsTerm(func=mdp.zero_velocity_command, params={"dim": 3})
        joint_pos = ObsTerm(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=ACTION_JOINTS_13)},
        )
        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=ACTION_JOINTS_13)},
        )
        actions = ObsTerm(func=mdp.last_action)
        height_scan = ObsTerm(func=mdp.height_scan, params={"num_rays": 8})

        def __post_init__(self):
            self.concatenate_terms = True
            self.enable_corruption = False

    @configclass
    class CriticCfg(ObsGroup):
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        velocity_commands = ObsTerm(func=mdp.zero_velocity_command, params={"dim": 3})
        joint_pos = ObsTerm(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=ACTION_JOINTS_13)},
        )
        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=ACTION_JOINTS_13)},
        )
        actions = ObsTerm(func=mdp.last_action)

        base_height = ObsTerm(
            func=mdp.base_height_obs,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        feet_contact = ObsTerm(
            func=mdp.feet_contact_state,
            params={
                "sensor_cfg": SceneEntityCfg(
                    "contact_forces",
                    body_names=[LEFT_FOOT_BODY, RIGHT_FOOT_BODY],
                ),
                "force_threshold": 1.0,
            },
        )
        feet_speed_xy = ObsTerm(
            func=mdp.feet_speed_xy_obs,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    body_names=[LEFT_FOOT_BODY, RIGHT_FOOT_BODY],
                ),
            },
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


@configclass
class StandEventsCfg:
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {
                "x": (-0.01, 0.01),
                "y": (-0.01, 0.01),
                "roll": (-0.005, 0.005),
                "pitch": (-0.005, 0.005),
                "yaw": (-0.1, 0.1),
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
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={
            "position_range": (0.995, 1.005),
            "velocity_range": (0.0, 0.0),
        },
    )


@configclass
class StandRewardsCfg:
    alive = RewTerm(func=mdp.is_alive, weight=1.0)
    terminating = RewTerm(func=mdp.is_terminated, weight=-20.0)

    upright = RewTerm(func=mdp.flat_orientation_l2, weight=-5.0)

    height = RewTerm(
        func=mdp.base_height_l2,
        weight=-5.0,
        params={"asset_cfg": SceneEntityCfg("robot"), "target_height": 0.68},
    )

    pose = RewTerm(
        func=mdp.joint_pos_default_l1,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=ACTION_JOINTS_13)},
    )

    joint_vel = RewTerm(
        func=mdp.joint_vel_l2,
        weight=-0.001,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=ACTION_JOINTS_13)},
    )

    joint_acc = RewTerm(
        func=mdp.joint_acc_l2,
        weight=-1.0e-5,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=ACTION_JOINTS_13)},
    )

    base_z_vel = RewTerm(
        func=mdp.base_z_lin_vel_l2,
        weight=-0.1,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )

    joint_limit = RewTerm(
        func=mdp.joint_pos_limit_l1,
        weight=-2.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=ACTION_JOINTS_13)},
    )

    undesired_contact = RewTerm(
        func=mdp.undesired_contact_penalty,
        weight=-2.0,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=UNDESIRED_CONTACT_BODIES,
            ),
            "force_threshold": 1.0,
        },
    )

    smooth = RewTerm(func=mdp.action_rate_l2, weight=-0.01)

    effort = RewTerm(
        func=mdp.joint_torques_l2,
        weight=-1.0e-5,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=ACTION_JOINTS_13)},
    )

    yaw_ang_vel = RewTerm(
        func=mdp.base_yaw_ang_vel_l2,
        weight=-0.1,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )


@configclass
class StandTerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)

    fall = DoneTerm(
        func=mdp.fall_by_height,
        params={"asset_cfg": SceneEntityCfg("robot"), "min_height": 0.5},
    )

    bad_orientation = DoneTerm(
        func=mdp.bad_orientation,
        params={"asset_cfg": SceneEntityCfg("robot"), "limit": 0.95},
    )

    undesired_contact = DoneTerm(
        func=mdp.undesired_contact_termination,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=UNDESIRED_CONTACT_BODIES,
            ),
            "force_threshold": 1.0,
        },
    )


@configclass
class HuanStandEnvCfg(ManagerBasedRLEnvCfg):
    scene: StandSceneCfg = StandSceneCfg(num_envs=256, env_spacing=2.5)
    observations: StandObservationsCfg = StandObservationsCfg()
    actions: StandActionsCfg = StandActionsCfg()
    rewards: StandRewardsCfg = StandRewardsCfg()
    events: StandEventsCfg = StandEventsCfg()
    terminations: StandTerminationsCfg = StandTerminationsCfg()

    def __post_init__(self):
        self.sim.dt = 0.005
        self.decimation = 4
        self.episode_length_s = 20.0
        self.sim.render_interval = self.decimation

        if self.scene.contact_forces is not None:
            self.scene.contact_forces.update_period = self.sim.dt
        