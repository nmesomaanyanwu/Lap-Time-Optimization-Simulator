"""Deterministic centreline-following controller with curvature-based speed control."""

from __future__ import annotations

import math

import numpy as np

from lapopt.track.track import Track, TrackQuery


class BaselineController:
    """Centreline-following controller with curvature feedforward.

    Steering combines three terms:
      1. Curvature feedforward: steer into the corner based on track geometry
      2. Heading-error P-control: correct heading deviation
      3. Lateral-offset correction: return to centreline

    Speed target is v = sqrt(a_lat_limit / curvature), clamped to
    [min_speed, max_speed].

    All inputs and outputs use the same conventions as RacingEnv:
      action = [steering, throttle, brake]  with steering in [-1, 1].
    """

    WHEELBASE = 3.5
    MAX_STEER_RAD = math.radians(20.0)

    def __init__(
        self,
        track: Track,
        max_speed: float = 80.0,
        min_speed: float = 10.0,
        lateral_accel_limit: float = 5.0,
        steering_gain: float = 2.0,
        lateral_gain: float = 0.3,
    ) -> None:
        self.track = track
        self.max_speed = max_speed
        self.min_speed = min_speed
        self.lateral_accel_limit = lateral_accel_limit
        self.steering_gain = steering_gain
        self.lateral_gain = lateral_gain
        self._prev_heading_error = 0.0

    def act(self, obs: np.ndarray) -> np.ndarray:
        """Return [steering, throttle, brake] from an observation vector.

        Observation layout (from observation.py):
          0: speed, 1: yaw_rate, 2: lateral_offset, 3: heading_error,
          4: surface_grip, 5: slip_angle, 6: lateral_accel,
          7..16: lookahead curvatures, 17..26: lookahead widths
        """
        speed = float(obs[0])
        lateral_offset = float(obs[2])
        heading_error = float(obs[3])

        curv_ahead = obs[7:17]

        # Use nearby curvature (first 4 points ~ 80m) for speed target
        near_curv = float(np.max(np.abs(curv_ahead[:4]))) if len(curv_ahead) >= 4 else 0.0
        far_curv = float(np.max(np.abs(curv_ahead)))

        if near_curv > 1e-4:
            near_target = math.sqrt(self.lateral_accel_limit / near_curv)
        else:
            near_target = self.max_speed

        if far_curv > 1e-4:
            far_target = math.sqrt(self.lateral_accel_limit / far_curv)
        else:
            far_target = self.max_speed

        blend = min(1.0, speed / 30.0)
        target_speed = near_target * (1.0 - blend) + min(near_target, far_target) * blend
        target_speed = float(np.clip(target_speed, self.min_speed, self.max_speed))

        # --- Steering ---
        # Feedforward: steer proportional to upcoming curvature (2nd lookahead point)
        ff_curv = float(curv_ahead[1]) if len(curv_ahead) > 1 else 0.0
        ff_steer_rad = math.atan(ff_curv * self.WHEELBASE)
        ff_steer = ff_steer_rad / self.MAX_STEER_RAD

        # P-control on heading error
        p_steer = -self.steering_gain * heading_error

        # D-term on heading error for damping
        d_heading = heading_error - self._prev_heading_error
        self._prev_heading_error = heading_error
        d_steer = -1.0 * d_heading

        # Lateral offset correction (capped gain boost at low speed)
        effective_lat_gain = self.lateral_gain * min(4.0, max(1.0, 15.0 / max(speed, 2.0)))
        lat_steer = -effective_lat_gain * lateral_offset / max(speed, 2.0)

        steer = ff_steer + p_steer + d_steer + lat_steer
        steer = float(np.clip(steer, -1.0, 1.0))

        # --- Speed control ---
        speed_error = target_speed - speed
        if speed_error > 1.0:
            throttle = min(1.0, 0.3 + speed_error / 20.0)
            brake = 0.0
        elif speed_error < -1.0:
            throttle = 0.0
            brake = min(1.0, -speed_error / 15.0)
        else:
            throttle = 0.2
            brake = 0.0

        return np.array([steer, throttle, brake], dtype=np.float32)
