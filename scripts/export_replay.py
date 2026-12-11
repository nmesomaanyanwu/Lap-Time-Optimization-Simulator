#!/usr/bin/env python3
"""Export telemetry from a model run as JSON for the replay viewer.

Usage:
    python scripts/export_replay.py --track configs/tracks/simple_oval.yaml \
        --model results/sac_simple_oval.zip --name "SAC"
    python scripts/export_replay.py --track configs/tracks/simple_oval.yaml \
        --baseline --name "Baseline"
"""

from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from lapopt.controllers.baseline import BaselineController
from lapopt.envs.racing_env import RacingEnv
from lapopt.envs.reward import RewardWeights
from lapopt.track.loader import load_track


ALGORITHMS = {"ppo": PPO, "sac": SAC}


def collect_telemetry(env, actor_fn, name):
    """Run one episode collecting frame-by-frame telemetry."""
    obs, _ = env.reset(seed=0)
    done = False
    frames = []
    step_i = 0

    while not done:
        action = actor_fn(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        pos = info.get("position", {"x": 0, "y": 0})
        frames.append({
            "t": round(info.get("sim_time", 0.0), 3),
            "x": round(pos["x"], 2),
            "y": round(pos["y"], 2),
            "heading": round(info.get("heading", 0.0), 4),
            "speed": round(info.get("speed", 0.0), 2),
            "steering": round(info.get("steering", 0.0), 3),
            "slip": round(info.get("slip_angle", 0.0), 4),
            "lat_accel": round(info.get("lateral_accel", 0.0), 2),
            "reward": round(reward, 2),
        })
        step_i += 1

    return {
        "name": name,
        "lap_completed": info.get("lap_completed", False),
        "lap_time": round(info.get("sim_time", 0.0), 2),
        "max_speed_kmh": round(max(f["speed"] for f in frames) * 3.6, 1),
        "frames": frames,
    }


def collect_telemetry_vec(vec_env, model, name):
    """Run one episode collecting telemetry through a VecNormalize env."""
    obs = vec_env.reset()
    done = False
    frames = []

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, rewards, dones, infos = vec_env.step(action)
        done = bool(dones[0])
        info = infos[0]
        pos = info.get("position", {"x": 0, "y": 0})
        frames.append({
            "t": round(info.get("sim_time", 0.0), 3),
            "x": round(pos["x"], 2),
            "y": round(pos["y"], 2),
            "heading": round(info.get("heading", 0.0), 4),
            "speed": round(info.get("speed", 0.0), 2),
            "steering": round(info.get("steering", 0.0), 3),
            "slip": round(info.get("slip_angle", 0.0), 4),
            "lat_accel": round(info.get("lateral_accel", 0.0), 2),
            "reward": round(float(rewards[0]), 2),
        })

    return {
        "name": name,
        "lap_completed": info.get("lap_completed", False),
        "lap_time": round(info.get("sim_time", 0.0), 2),
        "max_speed_kmh": round(max(f["speed"] for f in frames) * 3.6, 1),
        "frames": frames,
    }


def export_track(track):
    """Export the track centreline as a list of (x, y) points."""
    n = max(500, int(track.total_length / 2))
    points = []
    for i in range(n):
        t = i / n
        x, y = track.evaluate(t)
        w = track.width_at(t)
        points.append({"x": round(x, 2), "y": round(y, 2), "w": round(w, 1)})
    return points


def main():
    parser = argparse.ArgumentParser(description="Export replay telemetry")
    parser.add_argument("--track", required=True)
    parser.add_argument("--model", default=None)
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--name", default="Policy")
    parser.add_argument("--max-speed", type=float, default=80.0)
    parser.add_argument("--min-speed", type=float, default=10.0)
    parser.add_argument("--lat-accel", type=float, default=5.0)
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--max-steps", type=int, default=5000)
    args = parser.parse_args()

    track = load_track(args.track)
    track_name = os.path.splitext(os.path.basename(args.track))[0]
    rw = RewardWeights()
    env = RacingEnv(track=track, reward_weights=rw, max_steps=args.max_steps,
                    off_track_margin=10.0)

    runs = []

    if args.baseline:
        ctrl = BaselineController(track, max_speed=args.max_speed,
                                  min_speed=args.min_speed,
                                  lateral_accel_limit=args.lat_accel)
        telem = collect_telemetry(env, ctrl.act, args.name)
        runs.append(telem)
        print(f"Baseline: {'%.1fs' % telem['lap_time'] if telem['lap_completed'] else 'DNF'}")

    if args.model:
        algo_name = None
        for key in ALGORITHMS:
            if key in os.path.basename(args.model).lower():
                algo_name = key
                break
        if algo_name is None:
            algo_name = "ppo"
        algo_cls = ALGORITHMS[algo_name]

        norm_path = args.model.replace(".zip", "_vecnorm.pkl")
        if os.path.exists(norm_path):
            def _make():
                return RacingEnv(track=track, reward_weights=rw,
                                 max_steps=args.max_steps, off_track_margin=10.0)
            vec = DummyVecEnv([_make])
            vec = VecNormalize.load(norm_path, vec)
            vec.training = False
            vec.norm_reward = False
            model = algo_cls.load(args.model, env=vec)
            telem = collect_telemetry_vec(vec, model, args.name)
        else:
            model = algo_cls.load(args.model, env=env)
            def model_act(obs):
                action, _ = model.predict(obs, deterministic=True)
                return action
            telem = collect_telemetry(env, model_act, args.name)
        runs.append(telem)
        status = f"{telem['lap_time']:.1f}s" if telem["lap_completed"] else "DNF"
        print(f"{args.name}: {status}")

    replay_data = {
        "track_name": track_name,
        "track_length_m": round(track.total_length, 1),
        "track_points": export_track(track),
        "runs": runs,
    }

    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, f"replay_{track_name}.json")
    with open(out_path, "w") as f:
        json.dump(replay_data, f)
    print(f"Replay data saved to: {out_path} ({os.path.getsize(out_path) / 1024:.0f} KB)")
    env.close()


if __name__ == "__main__":
    main()
