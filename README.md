# Sensor Fusion & NARX-based SAC for Autonomous Driving in CARLA

[![RoboCup 2024](https://img.shields.io/badge/RoboCup%20Symposium-2024%20(Springer%20LNCS)-00629B.svg)](https://doi.org/10.1007/978-3-031-85859-8_19)
[![DOI](https://img.shields.io/badge/DOI-10.1007%2F978--3--031--85859--8__19-blue.svg)](https://doi.org/10.1007/978-3-031-85859-8_19)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)

PyTorch and Stable-Baselines3 implementation of the control framework from **"Enhancing Autonomous Vehicle Control through Sensor Fusion, NARX-based Reinforcement Learning with Soft Actor-Critic (SAC) in CARLA Simulator"** (*RoboCup Symposium 2024*, Netherlands, Springer LNCS).

## Architecture Overview

The agent fuses front-facing RGB camera frames with vehicle tracking data and delayed exogenous inputs (NARX) before feeding separate feature extractors for the SAC Actor and Critic networks:

```text
Front RGB (3, 60, 160) ──► ResidualAlexNetEncoder ──► 50 dims ─┐
                                                                ├─► Concat (60) ─► FC(60→10) ─┐
Tracking Sensor (16)   ──► Linear(16→10) + ReLU  ──► 10 dims ─┘                               ├─► 14 dims ──► Actor / Q1 / Q2
                                                                                              │
NARX Exogenous Inputs: desired_pos (x_d, y_d) [2] + prev_action (a_{t-1}) [2] ────────────────┘
```

- **Image Branch (`ResidualAlexNetEncoder`)**: AlexNet-style convolutional stem with residual identity-mapping blocks ($F_{W_i}(\text{image}) + W_s(\text{image})$) extracting **50** visual features.
- **Tracking Branch**: Maps the 16-dimensional tracking/waypoint vector to **10** features.
- **Sensor Fusion & NARX**: Projects the concatenated 60-dimensional representation to **10** features and appends **4** exogenous inputs (previous throttle, previous steering angle, desired $X$, desired $Y$) to form the **14**-dimensional state vector.
- **Reward Function**:
  $$R_t = \sum_t |v_t \cos(\phi_t)| - |v_t \sin(\phi_t)| - |v_t||d_t|$$
  with $+100$ upon reaching the destination and $-200$ on collisions or lane-boundary crossings.

![SAC-NARX Sensor Fusion Architecture](assets/sac_narx_architecture.jpg)

## Repository Structure

```text
├── carla_config.py          # Training, sensor, and simulation parameters
├── carla_env.py             # CARLA client, sensors, route planner, and reward
├── envs/
│   └── carla_gym_env.py     # Gymnasium wrapper (CarEnvGym) with NARXBuffer
├── models/
│   └── sensor_fusion.py     # ResidualAlexNetEncoder & NARXSensorFusionExtractor
├── navigation/              # CARLA global/local route planners and controllers
├── tests/
│   └── test_pipeline.py     # Offline unit tests (shapes, NARX buffer, RMSE)
├── train.py                 # Training CLI for SAC and DDPG across all 4 modes
├── evaluate.py              # 25-route trajectory RMSE evaluation
└── requirements.txt
```

## Benchmark Results (25 Evaluation Routes in CARLA)

| Method | Mean RMSE | Min | Max | Std |
| :--- | :---: | :---: | :---: | :---: |
| **SAC NARX Fusion-based (Ours)** | **0.031** | **0.005** | **0.064** | **0.008** |
| SAC Fusion-based | 0.039 | 0.006 | 0.079 | 0.011 |
| SAC Sensor-based | 0.526 | 0.175 | 0.919 | 0.120 |
| SAC Image-based | 0.591 | 0.189 | 1.073 | 0.141 |
| DDPG Fusion-based | 0.119 | 0.080 | 0.158 | 0.012 |
| DDPG Sensor-based | 0.678 | 0.318 | 1.055 | 0.135 |
| DDPG Image-based | 0.752 | 0.240 | 1.379 | 0.173 |

![Training Return Curves](assets/training_return_curves.jpg)

## Setup & Usage

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Offline Unit Tests
Verifies encoder output shapes, `NARXBuffer` delay ordering, `CarEnvGym` observation spaces, and RMSE computation without requiring a running CARLA server:
```bash
python -m unittest tests/test_pipeline.py -v
```

### 3. Train
Launch CARLA (`Town01`, port `2000`), then run:
```bash
# Proposed method: SAC + NARX Sensor Fusion
python train.py --algo sac --mode narx_fusion --episodes 5000 --lr 0.0001 --buffer-size 1000000

# Ablations & baselines
python train.py --algo sac --mode fusion
python train.py --algo sac --mode image_only
python train.py --algo sac --mode sensor_only
python train.py --algo ddpg --mode fusion
```

### 4. Evaluate (25-Route RMSE)
```bash
python evaluate.py --model checkpoints/sac_narx_fusion/sac_narx_fusion_step_100.zip --algo sac --num-routes 25 --output-csv results_rmse.csv
```

## Citation
```bibtex
@inproceedings{abdollahian2025enhancing,
  title     = {Enhancing Autonomous Vehicle Control through Sensor Fusion, NARX-based Reinforcement Learning with Soft Actor-Critic (SAC) in CARLA Simulator},
  author    = {Abdollahian, Seyed Ali and Fazel, Sina and Rezaei Hadadi, Mohadeseh and Jalal Aghdasian, Amin and Sadeghnejad, Soroush},
  booktitle = {RoboCup 2024: Robot World Cup XXVII},
  publisher = {Springer},
  year      = {2025},
  doi       = {10.1007/978-3-031-85859-8_19}
}
```
