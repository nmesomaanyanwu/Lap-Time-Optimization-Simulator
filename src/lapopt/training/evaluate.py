"""Deterministic evaluation of a trained model."""

from __future__ import annotations

from typing import Any

import numpy as np
from stable_baselines3.common.base_class import BaseAlgorithm

from lapopt.envs.racing_env import RacingEnv


def evaluate_model(
    model: BaseAlgorithm,
    env: RacingEnv,
    n_episodes: int = 1,
) -> list[dict[str, Any]]:
    """Run deterministic rollouts and return per-episode summaries.

    Parameters
    ----------
    model : BaseAlgorithm
        A trained SB3 model.
    env : RacingEnv
        The racing environment (not vectorised).
    n_episodes : int
        Number of evaluation episodes to run.

    Returns
    -------
    list[dict]
        One summary dict per episode with lap time, max speed, etc.
    """
    results: list[dict[str, Any]] = []

    for _ in range(n_episodes):
        obs, info = env.reset()
        done = False
        total_reward = 0.0
        max_speed = 0.0
        telemetry: list[dict[str, Any]] = []

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            total_reward += float(reward)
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
