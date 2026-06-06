from gymnasium.envs.registration import register

register(
    id="Isaac-HuanHW2-Stand-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "hw2.stand_env_cfg:HuanStandEnvCfg",
        "rsl_rl_cfg_entry_point": "hw2.agents.rsl_rl_ppo_cfg:HumanoidN1PPORunnerCfg",
    },
)

register(
    id="Isaac-HuanHW2-Loco-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "hw2.locomotion_env_cfg:HuanLocomotionEnvCfg",
        "rsl_rl_cfg_entry_point": "hw2.agents.rsl_rl_ppo_cfg:HumanoidN1PPORunnerCfg",
    },
)