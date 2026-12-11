"""Reward shaping functions for the racing environment."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RewardWeights:
    """Configurable weights for each reward component."""

    progress: float = 1.0
    centering: float = 0.1
    off_track: float = -10.0
    smoothness: float = 0.01
    slip_penalty: float = -0.1
    completion_bonus: float = 500.0
    speed_bonus: float = 0.02


class RewardCalculator:
    """Computes the step reward from multiple weighted components.

    Progress reward is normalized by track length so the per-metre
    incentive is consistent across different circuits.
    """

    def __init__(
        self,
        weights: RewardWeights | None = None,
        track_length: float = 1000.0,
    ) -> None:
        self.w = weights or RewardWeights()
        self.track_length = max(track_length, 1.0)

    def compute(
        self,
        progress_delta: float,
        lateral_offset: float,
        track_width: float,
        steering_change: float,
        slip_angle: float,
        speed: float,
        lap_completed: bool,
    ) -> tuple[float, dict[str, float]]:
        """Return (total_reward, component_dict)."""
        components: dict[str, float] = {}

        distance_m = progress_delta * self.track_length
        components["progress"] = self.w.progress * distance_m

        half_width = max(track_width / 2.0, 0.1)
        ratio = min(abs(lateral_offset) / half_width, 1.0)
        components["centering"] = self.w.centering * (1.0 - ratio)

        if abs(lateral_offset) > half_width:
            overshoot = abs(lateral_offset) - half_width
            components["off_track"] = self.w.off_track * (1.0 + overshoot)
        else:
            components["off_track"] = 0.0

        components["smoothness"] = self.w.smoothness * max(0.0, 1.0 - abs(steering_change) * 5.0)

        if abs(slip_angle) > 0.15:
            components["slip"] = self.w.slip_penalty * abs(slip_angle)
        else:
            components["slip"] = 0.0

        components["speed"] = self.w.speed_bonus * min(speed, 80.0)

        components["completion"] = self.w.completion_bonus if lap_completed else 0.0

        total = sum(components.values())
        return total, components
