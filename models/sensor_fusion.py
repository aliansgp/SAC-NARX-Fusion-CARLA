"""Sensor Fusion and NARX feature extraction modules for CARLA SAC/DDPG agents.

Implements the architecture described in:
"Enhancing Autonomous Vehicle Control through Sensor Fusion, NARX-based
Reinforcement Learning with Soft Actor-Critic (SAC) in CARLA Simulator"
(Abdollahian et al.).
"""

from collections import deque
from typing import Deque, Dict, Optional

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class ResidualBlock(nn.Module):
    """Residual block implementing F_{W_i}(x) + W_s(x) (Eq. 11 in the paper)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels, kernel_size=1, stride=stride, bias=False
                ),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.relu(out + residual)
        return out


class ResidualAlexNetEncoder(nn.Module):
    """AlexNet-inspired convolutional backbone with residual blocks.

    Extracts ``out_features`` (default 50, Section 6.1) from front camera RGB images.
    """

    def __init__(self, in_channels: int = 3, out_features: int = 50) -> None:
        super().__init__()
        # AlexNet-style stem + intermediate conv stages
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )
        # Residual blocks for identity mapping and representation learning
        self.res1 = ResidualBlock(64, 64, stride=1)
        self.res2 = ResidualBlock(64, 128, stride=2)
        self.res3 = ResidualBlock(128, 256, stride=2)

        self.conv_head = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, out_features),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.res1(x)
        x = self.res2(x)
        x = self.res3(x)
        x = self.conv_head(x)
        return self.fc(x)


class NARXBuffer:
    """Sliding-window buffer storing delayed exogenous inputs (actions & desired pose)."""

    def __init__(self, delay: int = 1, action_dim: int = 2) -> None:
        if delay < 1:
            raise ValueError("NARX delay must be >= 1")
        self.delay = delay
        self.action_dim = action_dim
        self._actions: Deque[np.ndarray] = deque(maxlen=delay)
        self.reset()

    def reset(self) -> None:
        self._actions.clear()
        for _ in range(self.delay):
            self._actions.append(np.zeros(self.action_dim, dtype=np.float32))

    def push(self, action: np.ndarray) -> None:
        self._actions.append(np.asarray(action, dtype=np.float32).reshape(self.action_dim))

    def get_delayed_actions(self) -> np.ndarray:
        # Returns flattened history ordered from most recent to oldest: [a_{t-1}, ..., a_{t-d}]
        return np.concatenate(list(reversed(self._actions)), axis=0).astype(np.float32)


class NARXSensorFusionExtractor(BaseFeaturesExtractor):
    """Multi-modal sensor fusion + NARX feature extractor for Stable-Baselines3.

    Supports four modes matching the paper's ablation and benchmark setup:
      - ``narx_fusion``: Image (50) + Tracking (10) -> 60 -> FC(60, 10) + 4 NARX inputs = 14
      - ``fusion``:      Image (50) + Tracking (10) -> 60 -> FC(60, 10) (+ desired_pos if present)
      - ``image_only``:  Image (50) -> FC(50, 14)
      - ``sensor_only``: Tracking (+ desired_pos) -> FC(..., 14)
    """

    VALID_MODES = ("narx_fusion", "fusion", "image_only", "sensor_only")

    def __init__(
        self,
        observation_space: gym.spaces.Dict,
        mode: str = "narx_fusion",
        image_features_dim: int = 50,
        tracking_features_dim: int = 10,
        fused_features_dim: int = 10,
    ) -> None:
        if mode not in self.VALID_MODES:
            raise ValueError(f"Unsupported mode '{mode}'. Must be one of {self.VALID_MODES}.")

        self.mode = mode
        self.image_features_dim = image_features_dim
        self.tracking_features_dim = tracking_features_dim
        self.fused_features_dim = fused_features_dim

        spaces: Dict[str, gym.Space] = observation_space.spaces
        desired_dim = spaces["desired_pos"].shape[0] if "desired_pos" in spaces else 0
        prev_action_dim = spaces["prev_action"].shape[0] if "prev_action" in spaces else 0

        if mode == "narx_fusion":
            out_dim = fused_features_dim + desired_dim + prev_action_dim
        elif mode == "fusion":
            out_dim = fused_features_dim + desired_dim
        elif mode == "image_only":
            out_dim = fused_features_dim + desired_dim + prev_action_dim
        else:  # sensor_only
            out_dim = fused_features_dim + desired_dim

        super().__init__(observation_space, features_dim=out_dim)

        self.image_encoder: Optional[nn.Module] = None
        self.tracking_encoder: Optional[nn.Module] = None
        self.fusion_fc: Optional[nn.Module] = None
        self.mono_fc: Optional[nn.Module] = None

        if mode in ("narx_fusion", "fusion", "image_only"):
            if "image" not in spaces:
                raise KeyError(f"Mode '{mode}' requires 'image' in observation_space.")
            in_channels = spaces["image"].shape[0]
            self.image_encoder = ResidualAlexNetEncoder(
                in_channels=in_channels, out_features=image_features_dim
            )

        if mode in ("narx_fusion", "fusion", "sensor_only"):
            if "tracking" not in spaces:
                raise KeyError(f"Mode '{mode}' requires 'tracking' in observation_space.")
            tracking_dim = spaces["tracking"].shape[0]
            self.tracking_encoder = nn.Sequential(
                nn.Linear(tracking_dim, tracking_features_dim),
                nn.ReLU(inplace=True),
            )

        if mode in ("narx_fusion", "fusion"):
            concat_dim = image_features_dim + tracking_features_dim
            self.fusion_fc = nn.Sequential(
                nn.Linear(concat_dim, fused_features_dim),
                nn.ReLU(inplace=True),
            )
        elif mode == "image_only":
            self.mono_fc = nn.Sequential(
                nn.Linear(image_features_dim, out_dim),
                nn.ReLU(inplace=True),
            )
        elif mode == "sensor_only":
            self.mono_fc = nn.Sequential(
                nn.Linear(tracking_features_dim + desired_dim, out_dim),
                nn.ReLU(inplace=True),
            )

    def forward(self, observations: Dict[str, torch.Tensor]) -> torch.Tensor:
        if self.mode == "narx_fusion":
            assert self.image_encoder is not None
            assert self.tracking_encoder is not None
            assert self.fusion_fc is not None
            img_feat = self.image_encoder(observations["image"])  # (B, 50)
            trk_feat = self.tracking_encoder(observations["tracking"])  # (B, 10)
            fused = self.fusion_fc(torch.cat([img_feat, trk_feat], dim=1))  # (B, 10)
            parts = [fused]
            if "desired_pos" in observations:
                parts.append(observations["desired_pos"])
            if "prev_action" in observations:
                parts.append(observations["prev_action"])
            return torch.cat(parts, dim=1)  # (B, 14)

        if self.mode == "fusion":
            assert self.image_encoder is not None
            assert self.tracking_encoder is not None
            assert self.fusion_fc is not None
            img_feat = self.image_encoder(observations["image"])
            trk_feat = self.tracking_encoder(observations["tracking"])
            fused = self.fusion_fc(torch.cat([img_feat, trk_feat], dim=1))
            if "desired_pos" in observations:
                return torch.cat([fused, observations["desired_pos"]], dim=1)
            return fused

        if self.mode == "image_only":
            assert self.image_encoder is not None
            assert self.mono_fc is not None
            img_feat = self.image_encoder(observations["image"])
            return self.mono_fc(img_feat)

        # sensor_only
        assert self.tracking_encoder is not None
        assert self.mono_fc is not None
        trk_feat = self.tracking_encoder(observations["tracking"])
        if "desired_pos" in observations:
            trk_feat = torch.cat([trk_feat, observations["desired_pos"]], dim=1)
        return self.mono_fc(trk_feat)
