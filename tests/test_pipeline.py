"""Unit tests for NARX sensor fusion, Gym wrapper, and RMSE evaluation."""

from types import SimpleNamespace
import unittest

import numpy as np
import torch

from envs.carla_gym_env import CarEnvGym
from evaluate import compute_route_rmse, summarize_rmse
from models.sensor_fusion import (
    NARXBuffer,
    NARXSensorFusionExtractor,
    ResidualAlexNetEncoder,
)


class _DummyCarEnv:
    WAYPOINTS = "X"

    def __init__(self) -> None:
        self.town_name = "Town01"
        self.Target = SimpleNamespace(location=SimpleNamespace(x=120.0, y=45.0))
        self.position_array = []
        self.current_plan = [
            (SimpleNamespace(transform=SimpleNamespace(location=SimpleNamespace(x=float(i), y=0.0))), None)
            for i in range(10)
        ]

    def reset(self):
        self.position_array = [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]
        img = np.zeros((60, 160, 3), dtype=np.uint8)
        state = np.zeros((16,), dtype=np.float32)
        return img, state

    def step(self, action):
        self.position_array.append([1.0, 0.1, 0.0, 0.0, 0.0, 0.0])
        img = np.ones((60, 160, 3), dtype=np.uint8) * 128
        state = np.ones((16,), dtype=np.float32) * 0.5
        return [img, state], 1.5, False, {}


class TestPipeline(unittest.TestCase):
    def test_residual_alexnet_encoder_output_shape(self) -> None:
        encoder = ResidualAlexNetEncoder(in_channels=3, out_features=50)
        x = torch.zeros((4, 3, 60, 160), dtype=torch.float32)
        out = encoder(x)
        self.assertEqual(out.shape, (4, 50))

    def test_narx_buffer_delay(self) -> None:
        buf = NARXBuffer(delay=2, action_dim=2)
        np.testing.assert_allclose(buf.get_delayed_actions(), [0.0, 0.0, 0.0, 0.0])
        buf.push(np.array([0.2, -0.5], dtype=np.float32))
        buf.push(np.array([0.8, 0.1], dtype=np.float32))
        np.testing.assert_allclose(
            buf.get_delayed_actions(), [0.8, 0.1, 0.2, -0.5], atol=1e-6
        )

    def test_gym_wrapper_and_extractor_modes(self) -> None:
        env = CarEnvGym(car_env=_DummyCarEnv(), narx_delay=1)
        obs, _ = env.reset()
        self.assertEqual(obs["image"].shape, (3, 60, 160))
        self.assertEqual(obs["tracking"].shape, (16,))
        self.assertEqual(obs["desired_pos"].shape, (2,))
        self.assertEqual(obs["prev_action"].shape, (2,))
        np.testing.assert_allclose(obs["prev_action"], [0.0, 0.0])

        action = np.array([0.3, -0.4], dtype=np.float32)
        obs2, reward, done, truncated, _ = env.step(action)
        self.assertFalse(done)
        self.assertFalse(truncated)
        self.assertAlmostEqual(reward, 1.5)
        # prev_action in obs2 is from before push, next step sees [0.3, -0.4]
        obs3, _, _, _, _ = env.step(np.array([0.0, 0.0], dtype=np.float32))
        np.testing.assert_allclose(obs3["prev_action"], [0.3, -0.4], atol=1e-6)

        batch_obs = {
            k: torch.as_tensor(v).unsqueeze(0).repeat(2, *([1] * v.ndim))
            for k, v in obs3.items()
        }
        for mode in NARXSensorFusionExtractor.VALID_MODES:
            extractor = NARXSensorFusionExtractor(env.observation_space, mode=mode)
            feats = extractor(batch_obs)
            self.assertEqual(feats.shape[0], 2)
            if mode == "narx_fusion":
                self.assertEqual(feats.shape[1], 14)

    def test_rmse_calculation(self) -> None:
        route = np.array([[0.0, 0.0], [10.0, 0.0]], dtype=np.float64)
        actual = np.array([[2.0, 0.0], [5.0, 0.0], [8.0, 0.0]], dtype=np.float64)
        rmse = compute_route_rmse(actual, route)
        self.assertLess(rmse, 0.02)

        stats = summarize_rmse([0.01, 0.02, 0.03])
        self.assertAlmostEqual(stats["mean"], 0.02)
        self.assertAlmostEqual(stats["min"], 0.01)
        self.assertAlmostEqual(stats["max"], 0.03)


if __name__ == "__main__":
    unittest.main()
