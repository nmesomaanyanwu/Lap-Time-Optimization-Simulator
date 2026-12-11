#!/usr/bin/env python3
"""Train an RL policy on a track and evaluate against baseline.

Usage:
    python scripts/train.py --algo PPO --track configs/tracks/simple_oval.yaml --timesteps 200000
    python scripts/train.py --algo SAC --track configs/tracks/technical.yaml --timesteps 200000
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from lapopt.envs.racing_env import RacingEnv
from lapopt.envs.reward import RewardWeights
from lapopt.track.loader import load_track
from lapopt.training.evaluate import evaluate_model
from lapopt.training.logger import LocalLogger


ALGORITHMS = {"PPO": PPO, "SAC": SAC}


class RewardLoggingCallback(BaseCallback):
    """Tracks episode statistics for training curves."""

    def __init__(self, verbose: int = 0) -> None:
        super().__init__(verbose)
        self.episode_rewards: list[float] = []
        self.episode_lengths: list[int] = []
        self.episode_lap_times: list[float] = []
        self.episode_completions: list[bool] = []
        self._current_rewards: list[float] = []

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            if "episode" in info:
                self.episode_rewards.append(info["episode"]["r"])
                self.episode_lengths.append(info["episode"]["l"])
            term = info.get("termination_reason", "")
            if term and term != "running":
                self.episode_lap_times.append(info.get("sim_time", 0.0))
                self.episode_completions.append(term == "lap_completed")
        return True


def make_env(track, reward_weights=None, max_steps=5000, off_track_margin=5.0):
    def _init():
        return RacingEnv(
            track=track,
            reward_weights=reward_weights,
            max_steps=max_steps,
            off_track_margin=off_track_margin,
        )
    return _init


def main():
    parser = argparse.ArgumentParser(description="Train RL racing policy")
    parser.add_argument("--algo", default="PPO", choices=["PPO", "SAC"])
    parser.add_argument("--track", default="configs/tracks/simple_oval.yaml")
    parser.add_argument("--timesteps", type=int, default=200_000)
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=5000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--eval-episodes", type=int, default=3)
    parser.add_argument("--off-track-margin", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    track = load_track(args.track)
    track_name = os.path.splitext(os.path.basename(args.track))[0]
    print(f"Track: {track_name} ({track.total_length:.0f}m)")
    print(f"Algorithm: {args.algo}, Timesteps: {args.timesteps:,}")
    print(f"Parallel envs: {args.n_envs}, Seed: {args.seed}")
    print(f"Off-track margin: {args.off_track_margin}m")

    rw = RewardWeights()
    raw_env = DummyVecEnv([make_env(track, rw, args.max_steps, args.off_track_margin) for _ in range(args.n_envs)])
    vec_env = VecNormalize(raw_env, norm_obs=True, norm_reward=True, clip_obs=10.0)
    algo_cls = ALGORITHMS[args.algo]
    policy_kwargs = dict(net_arch=[256, 256])
    hp = {"learning_rate": args.lr, "seed": args.seed, "policy_kwargs": policy_kwargs}
    if args.algo == "PPO":
        hp.update(n_steps=2048, batch_size=64, n_epochs=10,
                  gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.01)
    else:
        hp.update(buffer_size=300_000, learning_starts=5000,
                  batch_size=256, tau=0.005, gamma=0.99, train_freq=1)

    model = algo_cls("MlpPolicy", vec_env, verbose=1, **hp)

    reward_cb = RewardLoggingCallback(verbose=0)

    print(f"\nTraining {args.algo} for {args.timesteps:,} timesteps...")
    t0 = time.time()
    model.learn(total_timesteps=args.timesteps, callback=[reward_cb])
    train_time = time.time() - t0
    print(f"Training completed in {train_time:.1f}s")

    os.makedirs(args.output_dir, exist_ok=True)
    model_path = os.path.join(args.output_dir, f"{args.algo.lower()}_{track_name}")
    model.save(model_path)
    norm_path = os.path.join(args.output_dir, f"{args.algo.lower()}_{track_name}_vecnorm.pkl")
    vec_env.save(norm_path)
    print(f"Model saved to: {model_path}")

    print(f"\nEvaluating {args.algo} ({args.eval_episodes} episodes)...")
    eval_vec = DummyVecEnv([make_env(track, rw, args.max_steps, args.off_track_margin)])
    eval_vec = VecNormalize.load(norm_path, eval_vec)
    eval_vec.training = False
    eval_vec.norm_reward = False
    results = evaluate_model(model, eval_vec, n_episodes=args.eval_episodes)

    completed = [r for r in results if r["lap_completed"]]
    all_times = [r["lap_time"] for r in results]
    comp_times = [r["lap_time"] for r in completed]

    summary = {
        "algorithm": args.algo,
        "track": track_name,
        "track_length_m": track.total_length,
        "total_timesteps": args.timesteps,
        "training_time_s": round(train_time, 1),
        "eval_episodes": args.eval_episodes,
        "completion_rate": len(completed) / len(results),
        "best_lap_time": round(min(comp_times), 2) if comp_times else None,
        "mean_lap_time": round(float(np.mean(comp_times)), 2) if comp_times else None,
        "max_speed_kmh": round(max(r["max_speed_kmh"] for r in results), 1),
        "mean_reward": round(float(np.mean([r["total_reward"] for r in results])), 1),
        "training_episodes": len(reward_cb.episode_rewards),
        "training_completion_rate": (
            sum(reward_cb.episode_completions) / max(len(reward_cb.episode_completions), 1)
        ),
        "model_path": model_path,
    }

    out_path = os.path.join(args.output_dir, f"{args.algo.lower()}_{track_name}.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*50}")
    print(f"  {args.algo} on {track_name}")
    print(f"{'='*50}")
    print(f"  Completion rate: {summary['completion_rate']:.0%}")
    if comp_times:
        print(f"  Best lap time:  {summary['best_lap_time']:.2f}s")
        print(f"  Mean lap time:  {summary['mean_lap_time']:.2f}s")
    print(f"  Max speed:      {summary['max_speed_kmh']:.1f} km/h")
    print(f"  Mean reward:    {summary['mean_reward']:.1f}")
    print(f"{'='*50}")

    vec_env.close()
    eval_vec.close()


if __name__ == "__main__":
    main()
