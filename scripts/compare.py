#!/usr/bin/env python3
"""Compare RL policies against baseline on a track. Generates plots and JSON.

Usage:
    python scripts/compare.py --track configs/tracks/simple_oval.yaml \
        --models results/ppo_simple_oval.zip results/sac_simple_oval.zip
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from lapopt.controllers.baseline import BaselineController
from lapopt.envs.racing_env import RacingEnv
from lapopt.envs.reward import RewardWeights
from lapopt.track.loader import load_track


ALGORITHMS = {"ppo": PPO, "sac": SAC}


def run_baseline(track, env, max_speed=80.0, min_speed=10.0, lat_accel=5.0):
    ctrl = BaselineController(
        track, max_speed=max_speed, min_speed=min_speed,
        lateral_accel_limit=lat_accel,
    )
    obs, _ = env.reset(seed=0)
    done = False
    total_reward = 0.0
    max_spd = 0.0
    positions = []
    speeds = []

    while not done:
        action = ctrl.act(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        total_reward += reward
        spd = info.get("speed", 0.0)
        max_spd = max(max_spd, spd)
        pos = info.get("position", {"x": 0, "y": 0})
        positions.append((pos["x"], pos["y"]))
        speeds.append(spd * 3.6)

    return {
        "name": "Baseline",
        "lap_completed": info.get("lap_completed", False),
        "lap_time": info.get("sim_time", 0.0),
        "total_reward": total_reward,
        "max_speed_kmh": max_spd * 3.6,
        "positions": positions,
        "speeds": speeds,
        "termination": info.get("termination_reason", ""),
    }


def run_model(model, env, name):
    obs, _ = env.reset(seed=0)
    done = False
    total_reward = 0.0
    max_spd = 0.0
    positions = []
    speeds = []

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        total_reward += reward
        spd = info.get("speed", 0.0)
        max_spd = max(max_spd, spd)
        pos = info.get("position", {"x": 0, "y": 0})
        positions.append((pos["x"], pos["y"]))
        speeds.append(spd * 3.6)

    return {
        "name": name,
        "lap_completed": info.get("lap_completed", False),
        "lap_time": info.get("sim_time", 0.0),
        "total_reward": total_reward,
        "max_speed_kmh": max_spd * 3.6,
        "positions": positions,
        "speeds": speeds,
        "termination": info.get("termination_reason", ""),
    }


def run_model_vec(model, vec_env, name):
    """Run a model with VecNormalize wrapper."""
    obs = vec_env.reset()
    done = False
    total_reward = 0.0
    max_spd = 0.0
    positions = []
    speeds = []
    info = {}

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, rewards, dones, infos = vec_env.step(action)
        done = bool(dones[0])
        info = infos[0]
        total_reward += float(rewards[0])
        spd = info.get("speed", 0.0)
        max_spd = max(max_spd, spd)
        pos = info.get("position", {"x": 0, "y": 0})
        positions.append((pos["x"], pos["y"]))
        speeds.append(spd * 3.6)

    return {
        "name": name,
        "lap_completed": info.get("lap_completed", False),
        "lap_time": info.get("sim_time", 0.0),
        "total_reward": total_reward,
        "max_speed_kmh": max_spd * 3.6,
        "positions": positions,
        "speeds": speeds,
        "termination": info.get("termination_reason", ""),
    }


def plot_comparison(track, runs, track_name, output_path):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f"Policy Comparison — {track_name} ({track.total_length:.0f}m)",
                 fontsize=14, fontweight="bold")

    colors = {"Baseline": "#888888", "PPO": "#2196F3", "SAC": "#FF5722"}

    # 1) Track map with trajectories
    ax = axes[0, 0]
    ss = np.linspace(0, 1, 500)
    tx = [track.evaluate(s)[0] for s in ss]
    ty = [track.evaluate(s)[1] for s in ss]
    ax.plot(tx, ty, "k--", alpha=0.3, linewidth=1, label="Centreline")
    for run in runs:
        c = colors.get(run["name"], "#333")
        xs = [p[0] for p in run["positions"]]
        ys = [p[1] for p in run["positions"]]
        ax.plot(xs, ys, color=c, alpha=0.7, linewidth=1.2, label=run["name"])
    ax.set_aspect("equal")
    ax.set_title("Trajectories")
    ax.legend(fontsize=8)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")

    # 2) Speed traces
    ax = axes[0, 1]
    for run in runs:
        c = colors.get(run["name"], "#333")
        t = np.linspace(0, run["lap_time"], len(run["speeds"]))
        ax.plot(t, run["speeds"], color=c, alpha=0.7, linewidth=1, label=run["name"])
    ax.set_title("Speed Trace")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Speed (km/h)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # 3) Lap time comparison bar chart
    ax = axes[1, 0]
    names = [r["name"] for r in runs]
    times = [r["lap_time"] if r["lap_completed"] else 0 for r in runs]
    bar_colors = [colors.get(n, "#333") for n in names]
    bars = ax.bar(names, times, color=bar_colors, alpha=0.8)
    for bar, t, run in zip(bars, times, runs):
        if run["lap_completed"]:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    f"{t:.1f}s", ha="center", fontsize=9)
        else:
            ax.text(bar.get_x() + bar.get_width()/2, 1,
                    "DNF", ha="center", fontsize=9, color="red")
    ax.set_title("Lap Times")
    ax.set_ylabel("Time (s)")

    # 4) Summary table
    ax = axes[1, 1]
    ax.axis("off")
    headers = ["Policy", "Lap Time", "Max Speed", "Reward", "Status"]
    rows = []
    for r in runs:
        status = "Completed" if r["lap_completed"] else f"DNF ({r['termination']})"
        rows.append([
            r["name"],
            f"{r['lap_time']:.1f}s" if r["lap_completed"] else "—",
            f"{r['max_speed_kmh']:.0f} km/h",
            f"{r['total_reward']:.0f}",
            status,
        ])
    table = ax.table(cellText=rows, colLabels=headers, loc="center",
                     cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.0, 1.5)
    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor("#E0E0E0")
            cell.set_text_props(fontweight="bold")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Comparison plot saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Compare RL policies vs baseline")
    parser.add_argument("--track", required=True)
    parser.add_argument("--models", nargs="*", default=[])
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--max-speed", type=float, default=80.0)
    parser.add_argument("--min-speed", type=float, default=10.0)
    parser.add_argument("--lat-accel", type=float, default=5.0)
    parser.add_argument("--max-steps", type=int, default=5000)
    args = parser.parse_args()

    track = load_track(args.track)
    track_name = os.path.splitext(os.path.basename(args.track))[0]
    print(f"Track: {track_name} ({track.total_length:.0f}m)")

    rw = RewardWeights()
    env = RacingEnv(track=track, reward_weights=rw, max_steps=args.max_steps)

    runs = []

    print("Running baseline...")
    baseline = run_baseline(track, env, args.max_speed, args.min_speed, args.lat_accel)
    runs.append(baseline)
    print(f"  Baseline: {'%.1fs' % baseline['lap_time'] if baseline['lap_completed'] else 'DNF'}")

    for model_path in args.models:
        p = Path(model_path)
        stem = p.stem.replace(f"_{track_name}", "")
        algo_name = stem.upper()
        print(f"Running {algo_name}...")
        algo_cls = ALGORITHMS.get(stem.lower())
        if algo_cls is None:
            for key, cls in ALGORITHMS.items():
                if key in stem.lower():
                    algo_cls = cls
                    algo_name = key.upper()
                    break
        if algo_cls is None:
            print(f"  Skipping {model_path}: unknown algorithm")
            continue

        norm_path = str(p).replace(".zip", "_vecnorm.pkl")
        if os.path.exists(norm_path):
            def _make():
                return RacingEnv(track=track, reward_weights=rw,
                                 max_steps=args.max_steps, off_track_margin=10.0)
            vec = DummyVecEnv([_make])
            vec = VecNormalize.load(norm_path, vec)
            vec.training = False
            vec.norm_reward = False
            model = algo_cls.load(model_path, env=vec)
            result = run_model_vec(model, vec, algo_name)
        else:
            model = algo_cls.load(model_path, env=env)
            result = run_model(model, env, algo_name)
        runs.append(result)
        status = f"{result['lap_time']:.1f}s" if result["lap_completed"] else "DNF"
        print(f"  {algo_name}: {status}")

    os.makedirs(args.output_dir, exist_ok=True)
    plot_path = os.path.join(args.output_dir, f"comparison_{track_name}.png")
    plot_comparison(track, runs, track_name, plot_path)

    summary = []
    for r in runs:
        summary.append({
            "name": r["name"],
            "lap_completed": r["lap_completed"],
            "lap_time": round(r["lap_time"], 2) if r["lap_completed"] else None,
            "max_speed_kmh": round(r["max_speed_kmh"], 1),
            "total_reward": round(r["total_reward"], 1),
            "termination": r["termination"],
        })
    json_path = os.path.join(args.output_dir, f"comparison_{track_name}.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Summary saved to: {json_path}")

    env.close()


if __name__ == "__main__":
    main()
