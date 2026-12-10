"""Observation space construction for the racing environment."""

from __future__ import annotations

import numpy as np
import gymnasium as gym

N_LOOKAHEAD = 10  # number of lookahead curvature/width pairs
LOOKAHEAD_SPACING_M = 20.0  # metres between each lookahead sample


def build_observation_space() -> gym.spaces.Box:
    """Build the continuous observation space.

    Observations (dim = 7 + 2*N_LOOKAHEAD = 27):
        0: speed (m/s)                       [0, 100]
        1: yaw_rate (rad/s)                  [-5, 5]
        2: lateral_offset (m)                [-15, 15]
        3: heading_error (rad)               [-pi, pi]
        4: surface_grip                      [0, 1]
        5: slip_angle (rad)                  [-1, 1]
        6: lateral_accel (m/s^2)             [-50, 50]
        7..7+N: lookahead curvatures         [-0.1, 0.1]
        7+N..7+2N: lookahead widths          [5, 20]
    """
    n = 7 + 2 * N_LOOKAHEAD
    low = np.full(n, -np.inf, dtype=np.float32)
    high = np.full(n, np.inf, dtype=np.float32)

    low[0], high[0] = 0.0, 100.0
    low[1], high[1] = -5.0, 5.0
    low[2], high[2] = -15.0, 15.0
    low[3], high[3] = -np.pi, np.pi
    low[4], high[4] = 0.0, 1.0
    low[5], high[5] = -1.0, 1.0
    low[6], high[6] = -50.0, 50.0

    for i in range(N_LOOKAHEAD):
        low[7 + i], high[7 + i] = -0.1, 0.1          # curvature
        low[7 + N_LOOKAHEAD + i], high[7 + N_LOOKAHEAD + i] = 5.0, 20.0  # width

    return gym.spaces.Box(low=low, high=high, dtype=np.float32)


def build_observation(
    speed: float,
    yaw_rate: float,
    lateral_offset: float,
    heading_error: float,
    surface_grip: float,
    slip_angle: float,
    lateral_accel: float,
    lookahead: list[tuple[float, float]],
) -> np.ndarray:
    """Construct a flat observation vector."""
    obs = np.zeros(7 + 2 * N_LOOKAHEAD, dtype=np.float32)
    obs[0] = speed
    obs[1] = yaw_rate
    obs[2] = lateral_offset
    obs[3] = heading_error
    obs[4] = surface_grip
    obs[5] = slip_angle
    obs[6] = lateral_accel

    for i, (curv, width) in enumerate(lookahead[:N_LOOKAHEAD]):
        obs[7 + i] = curv
        obs[7 + N_LOOKAHEAD + i] = width

    return obs
