"""Evaluation script computing 25-route trajectory RMSE in CARLA."""

import argparse
import csv
import os
from typing import Dict, List

import numpy as np
from stable_baselines3 import DDPG, SAC

import carla_config as settings
from envs.carla_gym_env import CarEnvGym


def interpolate_route(route_xy: np.ndarray, num_points: int = 500) -> np.ndarray:
    """Uniformly interpolate a 2D waypoint polyline by arc length."""
    if len(route_xy) < 2:
        return route_xy

    diffs = np.diff(route_xy, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=1)
    cum_len = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_len = cum_len[-1]
    if total_len <= 1e-8:
        return route_xy

    sample_s = np.linspace(0.0, total_len, num_points)
    interp_x = np.interp(sample_s, cum_len, route_xy[:, 0])
    interp_y = np.interp(sample_s, cum_len, route_xy[:, 1])
    return np.column_stack([interp_x, interp_y])


def compute_route_rmse(actual_xy: np.ndarray, route_xy: np.ndarray) -> float:
    """Compute RMSE between actual trajectory points and nearest interpolated route points."""
    if len(actual_xy) == 0 or len(route_xy) == 0:
        return float("nan")

    ideal_xy = interpolate_route(route_xy, num_points=max(500, len(actual_xy)))
    # Squared Euclidean distance from each actual point to nearest ideal route point
    sq_dists = np.sum(
        (actual_xy[:, None, :] - ideal_xy[None, :, :]) ** 2, axis=-1
    )
    min_sq_dists = np.min(sq_dists, axis=1)
    return float(np.sqrt(np.mean(min_sq_dists)))


def summarize_rmse(rmse_values: List[float]) -> Dict[str, float]:
    valid = np.asarray([v for v in rmse_values if not np.isnan(v)], dtype=np.float64)
    if valid.size == 0:
        return {"mean": float("nan"), "min": float("nan"), "max": float("nan"), "std": float("nan")}
    return {
        "mean": float(np.mean(valid)),
        "min": float(np.min(valid)),
        "max": float(np.max(valid)),
        "std": float(np.std(valid)),
    }


def evaluate_agent(
    model_path: str,
    algo: str = "sac",
    town: str = settings.CARLA_MAP,
    narx_delay: int = settings.NARX_DELAY,
    num_routes: int = settings.EVAL_ROUTES,
    max_steps_per_route: int = 2000,
    output_csv: str = "",
) -> Dict[str, float]:
    env = CarEnvGym(town_name=town, narx_delay=narx_delay)
    cls = SAC if algo == "sac" else DDPG
    model = cls.load(model_path, env=env)

    route_rmses: List[float] = []
    for route_idx in range(num_routes):
        obs, _ = env.reset()
        ep_reward = 0.0
        for _ in range(max_steps_per_route):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            ep_reward += reward
            if terminated or truncated:
                break

        actual_xy, route_xy = env.get_trajectory_and_route()
        rmse = compute_route_rmse(actual_xy, route_xy)
        route_rmses.append(rmse)
        print(f"Route {route_idx + 1:02d}/{num_routes}: reward={ep_reward:.2f}, rmse={rmse:.4f}")

    stats = summarize_rmse(route_rmses)
    print(
        f"\nSummary ({algo.upper()} over {num_routes} routes): "
        f"Mean={stats['mean']:.4f}, Min={stats['min']:.4f}, "
        f"Max={stats['max']:.4f}, Std={stats['std']:.4f}"
    )

    if output_csv:
        os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
        with open(output_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["route_index", "rmse"])
            for idx, val in enumerate(route_rmses, start=1):
                writer.writerow([idx, val])
    return stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate trained CARLA agent over 25 routes.")
    parser.add_argument("--model", required=True, help="Path to saved SB3 .zip model")
    parser.add_argument("--algo", choices=["sac", "ddpg"], default="sac")
    parser.add_argument("--town", default=settings.CARLA_MAP)
    parser.add_argument("--narx-delay", type=int, default=settings.NARX_DELAY)
    parser.add_argument("--num-routes", type=int, default=settings.EVAL_ROUTES)
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--output-csv", default="")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate_agent(
        model_path=args.model,
        algo=args.algo,
        town=args.town,
        narx_delay=args.narx_delay,
        num_routes=args.num_routes,
        max_steps_per_route=args.max_steps,
        output_csv=args.output_csv,
    )
