from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


# ============================================================
# OBSERVATION HELPERS
# ============================================================

def zero_velocity_command(
    env: ManagerBasedRLEnv,
    dim: int = 3,
) -> torch.Tensor:
    return torch.zeros((env.num_envs, dim), device=env.device, dtype=torch.float32)


def base_height_obs(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    return robot.data.root_pos_w[:, 2:3]


def feet_contact_state(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    force_threshold: float = 1.0,
) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]

    if hasattr(contact_sensor.data, "net_forces_w_history"):
        forces = contact_sensor.data.net_forces_w_history
        force_mag = forces.norm(dim=-1).max(dim=1)[0]
        return (force_mag[:, sensor_cfg.body_ids] > float(force_threshold)).float()

    if hasattr(contact_sensor.data, "net_forces_w"):
        forces = contact_sensor.data.net_forces_w
        force_mag = forces.norm(dim=-1)
        return (force_mag[:, sensor_cfg.body_ids] > float(force_threshold)).float()

    return torch.zeros(
        (env.num_envs, len(sensor_cfg.body_ids)),
        device=env.device,
        dtype=torch.float32,
    )


def feet_speed_xy_obs(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    vel_xy = robot.data.body_lin_vel_w[:, asset_cfg.body_ids, :2]
    return vel_xy.reshape(env.num_envs, -1)


def height_scan(
    env: ManagerBasedRLEnv,
    num_rays: int = 8,
) -> torch.Tensor:
    return torch.zeros((env.num_envs, num_rays), device=env.device, dtype=torch.float32)


def surrounding_height_offsets(
    env: ManagerBasedRLEnv,
    num_points: int = 8,
) -> torch.Tensor:
    return torch.zeros((env.num_envs, num_points), device=env.device, dtype=torch.float32)


# ============================================================
# REWARDS
# ============================================================

def base_height_l2(
    env: ManagerBasedRLEnv,
    target_height: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    return torch.square(robot.data.root_pos_w[:, 2] - float(target_height))


def joint_pos_default_l1(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    q = robot.data.joint_pos[:, asset_cfg.joint_ids]
    q0 = robot.data.default_joint_pos[:, asset_cfg.joint_ids]
    return torch.sum(torch.abs(q - q0), dim=1)


def base_yaw_ang_vel_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    return torch.square(robot.data.root_ang_vel_w[:, 2])


def base_z_lin_vel_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    return torch.square(robot.data.root_lin_vel_w[:, 2])


def joint_pos_limit_l1(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    q = robot.data.joint_pos[:, asset_cfg.joint_ids]
    lim = robot.data.soft_joint_pos_limits[:, asset_cfg.joint_ids, :]
    q_min = lim[..., 0]
    q_max = lim[..., 1]

    below = torch.clamp(q_min - q, min=0.0)
    above = torch.clamp(q - q_max, min=0.0)
    return torch.sum(below + above, dim=1)


def track_forward_vel_exp(
    env: ManagerBasedRLEnv,
    command_name: str,
    std: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    vx = robot.data.root_lin_vel_w[:, 0]
    cmd_vx = env.command_manager.get_command(command_name)[:, 0]
    err = torch.square(vx - cmd_vx)
    return torch.exp(-err / (float(std) * float(std)))


def track_yaw_rate_exp(
    env: ManagerBasedRLEnv,
    command_name: str,
    std: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    wz = robot.data.root_ang_vel_w[:, 2]
    cmd_wz = env.command_manager.get_command(command_name)[:, 2]
    err = torch.square(wz - cmd_wz)
    return torch.exp(-err / (float(std) * float(std)))


def feet_slide_penalty(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    vel_threshold: float = 0.2,
    force_threshold: float = 1.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    robot = env.scene[asset_cfg.name]

    if hasattr(contact_sensor.data, "net_forces_w_history"):
        forces = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :]
        contact = forces.norm(dim=-1).max(dim=1)[0] > float(force_threshold)
    elif hasattr(contact_sensor.data, "net_forces_w"):
        forces = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :]
        contact = forces.norm(dim=-1) > float(force_threshold)
    else:
        return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)

    vel_xy = robot.data.body_lin_vel_w[:, asset_cfg.body_ids, :2].norm(dim=-1)
    sliding = (vel_xy > float(vel_threshold)) & contact
    return torch.sum(vel_xy * sliding.float(), dim=1)


def feet_air_time_reward(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    threshold: float = 0.25,
    min_speed: float = 0.2,
) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]

    if not hasattr(contact_sensor.data, "current_air_time"):
        return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)

    air_time = contact_sensor.data.current_air_time[:, sensor_cfg.body_ids]
    reward = torch.clamp(air_time, max=float(threshold)).sum(dim=1)

    cmd_speed = torch.norm(env.command_manager.get_command(command_name)[:, :2], dim=1)
    return reward * (cmd_speed > float(min_speed)).float()


def undesired_contact_penalty(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    force_threshold: float = 1.0,
) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]

    if hasattr(contact_sensor.data, "net_forces_w_history"):
        forces = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :]
        force_mag = forces.norm(dim=-1).max(dim=1)[0]
    elif hasattr(contact_sensor.data, "net_forces_w"):
        forces = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :]
        force_mag = forces.norm(dim=-1)
    else:
        return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)

    return torch.sum((force_mag > float(force_threshold)).float(), dim=1)


# ============================================================
# TERMINATIONS
# ============================================================

def fall_by_height(
    env: ManagerBasedRLEnv,
    min_height: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    return robot.data.root_pos_w[:, 2] < float(min_height)


def bad_orientation(
    env: ManagerBasedRLEnv,
    limit: float = 0.8,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    gravity_b = robot.data.projected_gravity_b
    tilt = torch.norm(gravity_b[:, :2], dim=1)
    return tilt > float(limit)


def undesired_contact_termination(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    force_threshold: float = 1.0,
) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]

    if hasattr(contact_sensor.data, "net_forces_w_history"):
        forces = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :]
        force_mag = forces.norm(dim=-1).max(dim=1)[0]
    elif hasattr(contact_sensor.data, "net_forces_w"):
        forces = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :]
        force_mag = forces.norm(dim=-1)
    else:
        return torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)

    return torch.any(force_mag > float(force_threshold), dim=1)