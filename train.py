"""Training script for SAC and DDPG with NARX-based sensor fusion in CARLA."""

import argparse
import os
import time
from typing import List

import numpy as np
from stable_baselines3 import DDPG, SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.noise import NormalActionNoise

import carla_config as settings
from envs.carla_gym_env import CarEnvGym
from models.sensor_fusion import NARXSensorFusionExtractor


class EpisodeMetricsCallback(BaseCallback):
    """Logs episode rewards and lengths during training."""

    def __init__(self, verbose: int = 0) -> None:
        super().__init__(verbose)
        self.episode_rewards: List[float] = []
        self.episode_lengths: List[int] = []

    def _on_step(self) -> bool:
        if len(self.model.ep_info_buffer) > 0:
            info = self.model.ep_info_buffer[-1]
            self.episode_rewards.append(float(info["r"]))
            self.episode_lengths.append(int(info["l"]))
        return True


def build_model(
    algo: str,
    mode: str,
    env: CarEnvGym,
    learning_rate: float,
    buffer_size: int,
    batch_size: int,
    gamma: float,
    tau: float,
    log_dir: str,
    resume_path: str = "",
):
    policy_kwargs = dict(
        features_extractor_class=NARXSensorFusionExtractor,
        features_extractor_kwargs=dict(mode=mode),
        net_arch=[256, 256],
        share_features_extractor=False,
    )

    if resume_path:
        cls = SAC if algo == "sac" else DDPG
        model = cls.load(resume_path, env=env, print_system_info=True)
        return model

    if algo == "sac":
        return SAC(
            policy="MultiInputPolicy",
            env=env,
            policy_kwargs=policy_kwargs,
            learning_rate=learning_rate,
            buffer_size=buffer_size,
            batch_size=batch_size,
            gamma=gamma,
            tau=tau,
            train_freq=4,
            gradient_steps=1,
            tensorboard_log=log_dir,
            verbose=1,
        )

    if algo == "ddpg":
        n_actions = env.action_space.shape[-1]
        action_noise = NormalActionNoise(
            mean=np.zeros(n_actions), sigma=0.1 * np.ones(n_actions)
        )
        return DDPG(
            policy="MultiInputPolicy",
            env=env,
            policy_kwargs=policy_kwargs,
            learning_rate=learning_rate,
            buffer_size=buffer_size,
            batch_size=batch_size,
            gamma=gamma,
            tau=tau,
            action_noise=action_noise,
            tensorboard_log=log_dir,
            verbose=1,
        )

    raise ValueError(f"Unsupported algorithm: {algo}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train SAC/DDPG with NARX sensor fusion in CARLA."
    )
    parser.add_argument("--algo", choices=["sac", "ddpg"], default="sac")
    parser.add_argument(
        "--mode",
        choices=list(NARXSensorFusionExtractor.VALID_MODES),
        default="narx_fusion",
    )
    parser.add_argument("--town", default=settings.CARLA_MAP)
    parser.add_argument("--narx-delay", type=int, default=settings.NARX_DELAY)
    parser.add_argument("--episodes", type=int, default=settings.episodes_num)
    parser.add_argument("--steps-per-save", type=int, default=5000)
    parser.add_argument("--lr", type=float, default=settings.lra)
    parser.add_argument("--buffer-size", type=int, default=settings.buffer_size)
    parser.add_argument("--batch-size", type=int, default=settings.batch_size)
    parser.add_argument("--gamma", type=float, default=settings.gamma)
    parser.add_argument("--tau", type=float, default=settings.tau)
    parser.add_argument("--save-dir", default="./checkpoints")
    parser.add_argument("--log-dir", default="./logs")
    parser.add_argument("--resume", default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_name = f"{args.algo}_{args.mode}"
    run_log_dir = os.path.join(args.log_dir, run_name)
    run_save_dir = os.path.join(args.save_dir, run_name)
    os.makedirs(run_log_dir, exist_ok=True)
    os.makedirs(run_save_dir, exist_ok=True)

    env = CarEnvGym(town_name=args.town, narx_delay=args.narx_delay)
    model = build_model(
        algo=args.algo,
        mode=args.mode,
        env=env,
        learning_rate=args.lr,
        buffer_size=args.buffer_size,
        batch_size=args.batch_size,
        gamma=args.gamma,
        tau=args.tau,
        log_dir=run_log_dir,
        resume_path=args.resume,
    )

    model.set_logger(configure(run_log_dir, ["stdout", "tensorboard"]))
    callback = EpisodeMetricsCallback()

    save_idx = 0
    while len(callback.episode_rewards) < args.episodes:
        save_idx += 1
        ckpt_path = os.path.join(run_save_dir, f"{run_name}_step_{save_idx}")
        try:
            model.learn(
                total_timesteps=args.steps_per_save,
                log_interval=4,
                callback=callback,
                reset_num_timesteps=False,
            )
            model.save(ckpt_path)
            model.save_replay_buffer(os.path.join(run_save_dir, "replay_buffer.pkl"))
        except Exception as exc:
            print(f"Training step interrupted ({exc}); retrying...")
            time.sleep(0.5)


if __name__ == "__main__":
    main()
