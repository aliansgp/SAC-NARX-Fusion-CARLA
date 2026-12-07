import time
from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np

from models.sensor_fusion import NARXBuffer


class CarEnvGym(gym.Env):
    """Gymnasium wrapper around CARLA CarEnv with multi-modal and NARX observations."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        town_name: str = "Town01",
        narx_delay: int = 1,
        car_env: Optional[Any] = None,
    ) -> None:
        super().__init__()
        if car_env is None:
            from carla_env import CarEnv

            self.env = CarEnv()
        else:
            self.env = car_env

        self.env.town_name = town_name
        self.narx_buffer = NARXBuffer(delay=narx_delay, action_dim=2)

        # Action: [steer in [-1, 1], throttle_cmd in [-1, 1] (mapped to [0, 1] inside CarEnv)]
        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(2,), dtype=np.float32
        )

        tracking_dim = 31 if getattr(self.env, "WAYPOINTS", "X") == "XY" else 16
        self.observation_space = gym.spaces.Dict(
            {
                "image": gym.spaces.Box(
                    low=0.0, high=1.0, shape=(3, 60, 160), dtype=np.float32
                ),
                "tracking": gym.spaces.Box(
                    low=-np.inf, high=np.inf, shape=(tracking_dim,), dtype=np.float32
                ),
                "desired_pos": gym.spaces.Box(
                    low=-np.inf, high=np.inf, shape=(2,), dtype=np.float32
                ),
                "prev_action": gym.spaces.Box(
                    low=-1.0, high=1.0, shape=(2 * narx_delay,), dtype=np.float32
                ),
            }
        )

    def _get_desired_pos(self) -> np.ndarray:
        target = getattr(self.env, "Target", 0)
        if hasattr(target, "location"):
            return np.array([target.location.x, target.location.y], dtype=np.float32)
        if isinstance(target, (tuple, list, np.ndarray)) and len(target) >= 2:
            return np.array([target[0], target[1]], dtype=np.float32)
        return np.zeros(2, dtype=np.float32)

    def _format_obs(self, image: np.ndarray, state: np.ndarray) -> Dict[str, np.ndarray]:
        img_chw = np.moveaxis(image, -1, 0).astype(np.float32) / 255.0
        return {
            "image": img_chw,
            "tracking": np.asarray(state, dtype=np.float32).reshape(-1),
            "desired_pos": self._get_desired_pos(),
            "prev_action": self.narx_buffer.get_delayed_actions(),
        }

    def step(
        self, action: np.ndarray
    ) -> Tuple[Dict[str, np.ndarray], float, bool, bool, Dict[str, Any]]:
        action_arr = np.asarray(action, dtype=np.float32).reshape(2)
        [new_image, new_state], reward, done, info = self.env.step(action_arr)
        obs = self._format_obs(new_image, new_state)
        # Store current action for the next step's NARX exogenous input
        self.narx_buffer.push(action_arr)
        step_info = info if isinstance(info, dict) else {}
        return obs, float(reward), bool(done), False, step_info

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        super().reset(seed=seed)
        self.narx_buffer.reset()
        image, state = self.env.reset()
        time.sleep(0.5)
        return self._format_obs(image, state), {}

    def get_trajectory_and_route(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return actual (N, 2) trajectory and ideal (M, 2) route waypoints for RMSE."""
        pos_arr = np.asarray(getattr(self.env, "position_array", []), dtype=np.float64)
        actual_xy = pos_arr[:, :2] if pos_arr.size > 0 else np.empty((0, 2), dtype=np.float64)

        plan = getattr(self.env, "current_plan", [])
        if plan:
            route_xy = np.array(
                [[wp[0].transform.location.x, wp[0].transform.location.y] for wp in plan],
                dtype=np.float64,
            )
        else:
            route_xy = np.empty((0, 2), dtype=np.float64)
        return actual_xy, route_xy

    def render(self) -> None:
        pass


# Alias kept for compatibility with older scripts
CARLA_G = CarEnvGym
