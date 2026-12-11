"""Deterministic evaluation of a trained model."""

from __future__ import annotations

from typing import Any

import numpy as np
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.vec_env import VecEnv


def evaluate_model(
    model: BaseAlgorithm,
    env: VecEnv | Any,
    n_episodes: int = 1,
) -> list[dict[str, Any]]:
    """Run deterministic rollouts and return per-episode summaries.

    Supports both VecEnv and plain Gymnasium env.
    """
    is_vec = isinstance(env, VecEnv)
    results: list[dict[str, Any]] = []

    for _ in range(n_episodes):
        if is_vec:
            obs = env.reset()
        else:
            obs, _ = env.reset()
        done = False
        total_reward = 0.0
        max_speed = 0.0
        telemetry: list[dict[str, Any]] = []
        info: dict[str, Any] = {}

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            if is_vec:
                obs, rewards, dones, infos = env.step(action)
                reward = float(rewards[0])
                done = bool(dones[0])
                info = infos[0]
            else:
                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                reward = float(reward)
            total_reward += reward
            max_speed = max(max_speed, info.get("speed", 0.0))
            telemetry.append(info)

        results.append({
            "lap_time": info.get("sim_time", 0.0),
            "lap_completed": info.get("lap_completed", False),
            "total_reward": total_reward,
            "max_speed_ms": max_speed,
            "max_speed_kmh": max_speed * 3.6,
            "total_steps": len(telemetry),
            "telemetry": telemetry,
        })

    return results
