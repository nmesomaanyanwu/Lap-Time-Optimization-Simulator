"""Gymnasium environment for the racing simulator."""

from __future__ import annotations

import math
from enum import Enum
from typing import Any

import numpy as np
import gymnasium as gym

from lapopt.physics.vehicle import VehicleState
from lapopt.physics.dynamics import VehicleDynamics, VehicleParams
from lapopt.physics.tire_model import PacejkaTireModel
from lapopt.physics.aero import AeroModel
from lapopt.physics.drivetrain import Drivetrain
from lapopt.track.track import Track
from lapopt.track.surface import SurfaceMap
from lapopt.envs.observation import build_observation_space, build_observation, N_LOOKAHEAD, LOOKAHEAD_SPACING_M
from lapopt.envs.action import build_action_space
from lapopt.envs.reward import RewardCalculator, RewardWeights


class TerminationReason(Enum):
    RUNNING = "running"
    LAP_COMPLETED = "lap_completed"
    OFF_TRACK = "off_track"
    TIMEOUT = "timeout"
    REVERSE = "reverse"


class RacingEnv(gym.Env):
    """A reinforcement-learning environment that simulates a single-lap race.

    The agent controls steering, throttle, and brake to complete a lap as
    quickly as possible on a configurable track with realistic vehicle dynamics.

    Units
    -----
    - Positions: metres
    - Speed: m/s
    - Angles: radians
    - Time: seconds
    - Forces: Newtons

    Coordinate convention: +x is the initial track heading, +y is 90° CCW.
    Progress is measured as forward traversal [0, 1] around the circuit.
    A valid lap requires monotonic forward progress crossing 1.0.

    Parameters
    ----------
    track : Track
        The track to race on.
    vehicle_params : VehicleParams, optional
        Vehicle physics parameters.
    reward_weights : RewardWeights, optional
        Weights for each reward component.
    physics_substeps : int
        Number of physics steps per agent decision.
    physics_dt : float
        Timestep for each physics sub-step (seconds).
    max_steps : int
        Maximum agent steps before truncation.
    off_track_margin : float
        Distance beyond track edge before termination (metres).
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        track: Track,
        vehicle_params: VehicleParams | None = None,
        reward_weights: RewardWeights | None = None,
        physics_substeps: int = 5,
        physics_dt: float = 0.01,
        max_steps: int = 5000,
        off_track_margin: float = 5.0,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        self.track = track
        self.surface_map = SurfaceMap()
        self.dynamics = VehicleDynamics(
            vehicle_params=vehicle_params,
            tire_model=PacejkaTireModel(),
            aero_model=AeroModel(),
            drivetrain=Drivetrain(),
        )
        self.reward_calc = RewardCalculator(reward_weights, track_length=track.total_length)
        self.physics_substeps = physics_substeps
        self.physics_dt = physics_dt
        self.action_dt = physics_substeps * physics_dt
        self.max_steps = max_steps
        self.off_track_margin = off_track_margin
        self.render_mode = render_mode

        self.observation_space = build_observation_space()
        self.action_space = build_action_space()

        # State
        self.state: VehicleState = VehicleState()
        self.step_count: int = 0
        self.prev_progress: float = 0.0
        self.total_progress: float = 0.0
        self.prev_steering: float = 0.0
        self.sim_time: float = 0.0
        self.termination_reason: TerminationReason = TerminationReason.RUNNING
        self._max_reverse: float = -0.05

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)

        start_x, start_y = self.track.evaluate(0.0)
        start_heading = self.track.start_heading

        self.state = VehicleState(
            x=start_x, y=start_y, heading=start_heading, vx=10.0
        )
        self.step_count = 0
        self.prev_progress = 0.0
        self.total_progress = 0.0
        self.prev_steering = 0.0
        self.sim_time = 0.0
        self.termination_reason = TerminationReason.RUNNING

        obs = self._get_obs()
        info = self._get_info()
        return obs, info

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        steering = float(np.clip(action[0], -1.0, 1.0))
        accel = float(np.clip(action[1] if len(action) > 1 else 0.0, -1.0, 1.0))
        throttle = max(0.0, accel)
        brake = max(0.0, -accel)

        # Run physics sub-steps
        for _ in range(self.physics_substeps):
            tq = self.track.query(self.state.x, self.state.y)
            grip = self.surface_map.get_grip(tq.lateral_offset, tq.track_width)
            self.state = self.dynamics.step(
                self.state, steering, throttle, brake, grip, self.physics_dt
            )
            self.sim_time += self.physics_dt

        # Track query after full step
        tq = self.track.query(self.state.x, self.state.y)
        current_progress = tq.progress

        # Progress delta (handle lap wrap-around)
        progress_delta = current_progress - self.prev_progress
        if progress_delta < -0.5:
            progress_delta += 1.0
        elif progress_delta > 0.5:
            progress_delta -= 1.0
        self.total_progress += progress_delta

        # Lap completed: must have driven forward past 1.0
        lap_completed = self.total_progress >= 1.0

        # Reward
        steering_change = steering - self.prev_steering
        reward, reward_info = self.reward_calc.compute(
            progress_delta=progress_delta,
            lateral_offset=tq.lateral_offset,
            track_width=tq.track_width,
            steering_change=steering_change,
            slip_angle=self.state.slip_angle,
            speed=self.state.speed,
            lap_completed=lap_completed,
        )

        self.prev_progress = current_progress
        self.prev_steering = steering
        self.step_count += 1

        # Termination conditions
        terminated = False
        truncated = False

        off_track = abs(tq.lateral_offset) > (tq.track_width / 2.0 + self.off_track_margin)
        reverse = self.total_progress < self._max_reverse

        if lap_completed:
            terminated = True
            self.termination_reason = TerminationReason.LAP_COMPLETED
        elif off_track:
            terminated = True
            self.termination_reason = TerminationReason.OFF_TRACK
        elif reverse:
            terminated = True
            self.termination_reason = TerminationReason.REVERSE
        elif self.step_count >= self.max_steps:
            truncated = True
            self.termination_reason = TerminationReason.TIMEOUT

        obs = self._get_obs()
        info = self._get_info()
        info["reward_components"] = reward_info
        info["lap_completed"] = lap_completed
        info["off_track"] = off_track
        info["termination_reason"] = self.termination_reason.value

        return obs, reward, terminated, truncated, info

    def _get_obs(self) -> np.ndarray:
        tq = self.track.query(self.state.x, self.state.y)
        heading_error = self.state.heading - tq.track_heading
        heading_error = math.atan2(math.sin(heading_error), math.cos(heading_error))

        grip = self.surface_map.get_grip(tq.lateral_offset, tq.track_width)
        lookahead = self.track.get_lookahead(tq.progress, N_LOOKAHEAD, LOOKAHEAD_SPACING_M)

        return build_observation(
            speed=self.state.speed,
            yaw_rate=self.state.yaw_rate,
            lateral_offset=tq.lateral_offset,
            heading_error=heading_error,
            surface_grip=grip,
            slip_angle=self.state.slip_angle,
            lateral_accel=self.state.lateral_accel,
            lookahead=lookahead,
        )

    def _get_info(self) -> dict[str, Any]:
        return {
            "sim_time": self.sim_time,
            "step": self.step_count,
            "total_progress": self.total_progress,
            "speed": self.state.speed,
            "position": {"x": self.state.x, "y": self.state.y},
            "heading": self.state.heading,
            "steering": self.prev_steering,
            "lateral_accel": self.state.lateral_accel,
            "slip_angle": self.state.slip_angle,
        }
