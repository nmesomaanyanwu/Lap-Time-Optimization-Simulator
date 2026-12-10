#!/usr/bin/env python3
"""Run the baseline controller on a track and produce a trajectory plot.

Usage:
    python scripts/run_baseline.py [--track configs/tracks/simple_oval.yaml]
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from lapopt.track.loader import load_track
from lapopt.envs.racing_env import RacingEnv
from lapopt.controllers.baseline import BaselineController


def run_episode(env: RacingEnv, controller: BaselineController) -> dict:
    """Run one episode and collect telemetry."""
    obs, info = env.reset()
    done = False
    total_reward = 0.0
    telemetry = []

    while not done:
        action = controller.act(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        total_reward += float(reward)
        telemetry.append({
            "sim_time": info["sim_time"],
            "x": info["position"]["x"],
            "y": info["position"]["y"],
            "speed": info["speed"],
            "heading": info["heading"],
            "steering": info["steering"],
            "throttle": float(action[1]),
            "brake": float(action[2]),
            "progress": info["total_progress"],
            "lateral_accel": info["lateral_accel"],
        })

    return {
        "sim_time": info["sim_time"],
        "lap_completed": info.get("lap_completed", False),
        "termination_reason": info.get("termination_reason", "unknown"),
        "total_progress": info["total_progress"],
        "total_reward": total_reward,
        "max_speed_ms": max(f["speed"] for f in telemetry),
        "steps": len(telemetry),
        "telemetry": telemetry,
    }


def plot_trajectory(track, telemetry: list[dict], result: dict, out_path: str):
    """Generate a multi-panel trajectory plot."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        f"Baseline Controller — "
        f"{'Lap completed' if result['lap_completed'] else 'DNF'} "
        f"({result['termination_reason']})",
        fontsize=14,
    )

    # Panel 1: Track map with driving line
    ax = axes[0, 0]
    t_vals = np.linspace(0, 1, 500)
    track_x = [track.evaluate(t)[0] for t in t_vals]
    track_y = [track.evaluate(t)[1] for t in t_vals]
    ax.plot(track_x, track_y, "k-", alpha=0.3, linewidth=8, label="Track")
    xs = [f["x"] for f in telemetry]
    ys = [f["y"] for f in telemetry]
    speeds = [f["speed"] for f in telemetry]
    scatter = ax.scatter(xs, ys, c=speeds, cmap="RdYlGn", s=2, zorder=2)
    plt.colorbar(scatter, ax=ax, label="Speed (m/s)")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title("Driving Line (colour = speed)")
    ax.set_aspect("equal")
    ax.plot(xs[0], ys[0], "go", markersize=8, label="Start")
    ax.plot(xs[-1], ys[-1], "rs", markersize=8, label="End")
    ax.legend(fontsize=8)

    # Panel 2: Speed trace
    ax = axes[0, 1]
    times = [f["sim_time"] for f in telemetry]
    ax.plot(times, speeds, "b-", linewidth=0.8)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Speed (m/s)")
    ax.set_title("Speed Trace")
    ax.grid(True, alpha=0.3)

    # Panel 3: Controls
    ax = axes[1, 0]
    steerings = [f["steering"] for f in telemetry]
    throttles = [f["throttle"] for f in telemetry]
    brakes = [f["brake"] for f in telemetry]
    ax.plot(times, steerings, "g-", linewidth=0.6, label="Steering")
    ax.plot(times, throttles, "b-", linewidth=0.6, label="Throttle")
    ax.plot(times, brakes, "r-", linewidth=0.6, label="Brake")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Control Input")
    ax.set_title("Control Inputs")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Panel 4: Progress
    ax = axes[1, 1]
    progress = [f["progress"] for f in telemetry]
    ax.plot(times, progress, "m-", linewidth=1.0)
    ax.axhline(y=1.0, color="g", linestyle="--", alpha=0.5, label="Lap complete")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Lap Progress")
    ax.set_title("Lap Progress")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Trajectory plot saved to {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Run baseline controller")
    parser.add_argument(
        "--track",
        default="configs/tracks/simple_oval.yaml",
        help="Path to track YAML config",
    )
    parser.add_argument("--max-steps", type=int, default=10000)
    parser.add_argument("--max-speed", type=float, default=80.0)
    parser.add_argument("--min-speed", type=float, default=10.0)
    parser.add_argument("--lat-accel", type=float, default=5.0)
    parser.add_argument("--off-track-margin", type=float, default=5.0)
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    track = load_track(args.track)
    track_name = os.path.splitext(os.path.basename(args.track))[0]
    print(f"Track: {track_name} ({track.total_length:.0f}m, {track.n_waypoints} waypoints)")

    env = RacingEnv(track=track, max_steps=args.max_steps, off_track_margin=args.off_track_margin)
    controller = BaselineController(
        track=track, max_speed=args.max_speed, min_speed=args.min_speed,
        lateral_accel_limit=args.lat_accel,
    )

    result = run_episode(env, controller)

    print(f"\n{'='*50}")
    print(f"Result: {result['termination_reason']}")
    print(f"Lap completed: {result['lap_completed']}")
    print(f"Sim time: {result['sim_time']:.2f}s")
    print(f"Progress: {result['total_progress']:.4f}")
    print(f"Max speed: {result['max_speed_ms']:.1f} m/s ({result['max_speed_ms']*3.6:.1f} km/h)")
    print(f"Steps: {result['steps']}")
    print(f"Total reward: {result['total_reward']:.2f}")
    print(f"{'='*50}\n")

    plot_path = os.path.join(args.output_dir, f"baseline_{track_name}.png")
    plot_trajectory(track, result["telemetry"], result, plot_path)

    # Save telemetry as JSON (without the plot)
    json_path = os.path.join(args.output_dir, f"baseline_{track_name}.json")
    summary = {k: v for k, v in result.items() if k != "telemetry"}
    summary["track"] = track_name
    summary["track_length_m"] = track.total_length
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Summary saved to {json_path}")


if __name__ == "__main__":
    main()
