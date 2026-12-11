"""Action space definition for the racing environment."""

from __future__ import annotations

import numpy as np
import gymnasium as gym


def build_action_space() -> gym.spaces.Box:
    """Continuous action space: [steering, accel].

    steering: [-1, 1]  (full left to full right)
    accel:    [-1, 1]   (full brake to full throttle)
    """
    return gym.spaces.Box(
        low=np.array([-1.0, -1.0], dtype=np.float32),
        high=np.array([1.0, 1.0], dtype=np.float32),
        dtype=np.float32,
    )
