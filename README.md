# Lap Time Optimization Simulator

A reinforcement learning environment for optimizing F1-style lap times using a bicycle-model vehicle dynamics simulator. Train RL agents (PPO, SAC) to race against a tuned baseline controller on real and synthetic track layouts.

![Comparison Plot](results/comparison_simple_oval.png)

**[Live Replay Viewer Demo](https://claude.ai/artifact/YMzWZ6miKXBSWxEYgSjvx4)** — watch the baseline controller race the simple oval track with live telemetry gauges.

## Architecture

<p align="center">
  <img src="docs/architecture.svg" alt="Architecture Diagram" width="800"/>
</p>

<details>
<summary>Text version</summary>

```
┌─────────────────────────────────────────────────────────────┐
│                     Training Pipeline                        │
│  ┌──────────┐    ┌──────────────┐    ┌───────────────────┐  │
│  │ PPO/SAC  │───▶│ VecNormalize │───▶│  RacingEnv (Gym)  │  │
│  │ (SB3)    │    │  Obs + Rew   │    │                   │  │
│  └──────────┘    └──────────────┘    │  ┌─────────────┐  │  │
│                                      │  │  Reward Calc │  │  │
│                                      │  │  (progress,  │  │  │
│                                      │  │   centering, │  │  │
│                                      │  │   speed)     │  │  │
│                                      │  └─────────────┘  │  │
│                                      └────────┬──────────┘  │
│                                               │              │
│                                      ┌────────▼──────────┐  │
│                                      │  Vehicle Dynamics  │  │
│                                      │  (Bicycle Model)   │  │
│                                      │                    │  │
│                                      │  ┌──────────────┐  │  │
│                                      │  │ Pacejka Tire │  │  │
│                                      │  │ Aero Drag    │  │  │
│                                      │  │ Drivetrain   │  │  │
│                                      │  └──────────────┘  │  │
│                                      └────────┬──────────┘  │
│                                               │              │
│                                      ┌────────▼──────────┐  │
│                                      │   Track System     │  │
│                                      │  (Spline + FastF1) │  │
│                                      └───────────────────┘  │
└─────────────────────────────────────────────────────────────┘

┌─────────────────┐    ┌──────────────────┐    ┌──────────────┐
│  JAX Physics    │    │  Compare Script   │    │ Replay Viewer│
│  (vmap + scan)  │    │  (Baseline vs RL) │    │  (HTML/JS)   │
│  Batch rollouts │    │  4-panel plots    │    │  Drag & drop │
└─────────────────┘    └──────────────────┘    └──────────────┘
```

</details>

## Features

### Vehicle Dynamics
- **Bicycle model** with Pacejka magic formula tire forces
- Aerodynamic drag and downforce (Cd=1.0, Cl=3.0)
- 8-speed gearbox with torque curve interpolation and auto-shifting
- Weight transfer under braking/acceleration
- 5 physics substeps per agent decision (200 Hz physics, 40 Hz control)

### Gymnasium Environment
- **27-dimensional observation**: speed, yaw rate, lateral offset, heading error, slip angle, lateral accel, plus 10 lookahead curvature/width pairs
- **2D continuous action**: `[steering, accel]` where positive accel = throttle, negative = brake
- Track-aware reward: distance progress, centering bonus, smoothness, slip penalty, completion bonus
- Configurable off-track margin and episode length

### Track System
- Synthetic tracks from YAML configs (ovals, technical circuits)
- Real-world layouts via FastF1 telemetry (Monza, Silverstone, Spa)
- Spline interpolation with per-point width and curvature

### RL Training
- **PPO** and **SAC** via Stable-Baselines3
- VecNormalize for observation and reward normalization
- 256x256 MLP policy networks
- Comparison framework with 4-panel visualization

### JAX Physics Engine
- Full bicycle model reimplemented in JAX
- `jax.vmap` for batch parallelism across N vehicles
- `jax.lax.scan` for efficient substep rollouts
- JIT compilation for optimized execution

### Replay Viewer
- Interactive HTML/JS viewer — no server required
- Drag-and-drop JSON replay files
- Playback controls: play/pause, scrubber, 0.25x–4x speed
- Live telemetry gauges: speed, steering, lateral G
- Multiple runs overlay with toggleable visibility

## Quick Start

### Install

```bash
pip install -e ".[dev]"
```

### Run the Baseline Controller

```bash
python scripts/run_baseline.py --track configs/tracks/simple_oval.yaml
```

### Train an RL Agent

```bash
# PPO with 4 parallel environments
python scripts/train.py --algo PPO --track configs/tracks/simple_oval.yaml \
    --timesteps 500000 --n-envs 4

# SAC (single environment, off-policy)
python scripts/train.py --algo SAC --track configs/tracks/simple_oval.yaml \
    --timesteps 300000 --n-envs 1
```

### Compare Policies

```bash
python scripts/compare.py \
    --track configs/tracks/simple_oval.yaml \
    --models results/ppo_simple_oval.zip results/sac_simple_oval.zip
```

### Export and View Replays

```bash
# Export baseline replay
python scripts/export_replay.py --track configs/tracks/simple_oval.yaml \
    --baseline --name "Baseline"

# Open the viewer
open viewer/index.html
# Then drag & drop results/replay_simple_oval.json onto the page
```

### Run the Physics Benchmark

```bash
python scripts/benchmark_physics.py
```

## Results

### Baseline Controller

| Track | Lap Time | Max Speed |
|-------|----------|-----------|
| Simple Oval (1220m) | 46.6s | 230 km/h |
| Technical (1540m) | 54.0s | — |

The baseline uses lookahead curvature to plan target speeds with lateral acceleration limits, achieving consistent lap completion on all tracks.

### RL Training (CPU, limited budget)

| Algorithm | Steps | Time | Completion | Max Speed |
|-----------|-------|------|------------|-----------|
| PPO | 500k | 658s | 0% | 238 km/h |
| SAC | 300k | 1828s | 0% | 87 km/h |

Both agents learn to accelerate but struggle with corner navigation at this compute budget. RL racing typically requires 1M+ steps on GPU with curriculum learning to match hand-tuned controllers.

### Physics Benchmark (CPU)

| Engine | Throughput |
|--------|-----------|
| NumPy (single step) | 124,283 steps/s |
| JAX JIT (single step) | 51,329 steps/s |
| JAX vmap (N=256, batch) | 5,026 steps/s |

JAX is slower on CPU due to dispatch overhead. The real benefit comes on GPU where vmap can parallelize across hundreds of vehicles simultaneously.

## Project Structure

```
├── configs/
│   ├── cars/              # Vehicle parameter configs
│   ├── tracks/            # Track layout definitions (YAML + FastF1)
│   └── training/          # PPO/SAC hyperparameter configs
├── scripts/
│   ├── train.py           # RL training with SB3
│   ├── compare.py         # Policy comparison plots
│   ├── export_replay.py   # Telemetry export for viewer
│   ├── run_baseline.py    # Baseline controller evaluation
│   └── benchmark_physics.py  # NumPy vs JAX benchmark
├── src/lapopt/
│   ├── controllers/       # Baseline lookahead controller
│   ├── envs/              # Gymnasium environment, reward, observations
│   ├── physics/           # Dynamics, tires, aero, drivetrain, JAX port
│   ├── track/             # Spline track, FastF1 loader, surface model
│   └── training/          # Callbacks, evaluation, logging
├── tests/                 # 50 tests (physics, env, track, training)
├── viewer/                # HTML/JS replay viewer
└── results/               # Training results, benchmarks, replays
```

## Tracks

| Track | Type | Length | Source |
|-------|------|--------|--------|
| `simple_oval` | Synthetic | 1,220m | YAML |
| `technical` | Synthetic | 1,540m | YAML |
| `monza` | Real | 5,793m | FastF1 |
| `silverstone_2023` | Real | 5,891m | FastF1 |
| `spa` | Real | 7,004m | FastF1 |

## Tests

```bash
python -m pytest tests/ -v
```

50 tests covering vehicle dynamics, tire model, environment mechanics, track loading, reward computation, JAX physics, and training smoke tests.

## License

MIT
