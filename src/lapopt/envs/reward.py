"""Reward shaping functions for the racing environment."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RewardWeights:
    """Configurable weights for each reward component."""

    progress: float = 1.0
    time_penalty: float = -0.1
    off_track: float = -10.0
    smoothness: float = 0.05
    slip_penalty: float = -0.5
    completion_bonus: float = 100.0


class RewardCalculator:
    """Computes the step reward from multiple weighted components."""

    def __init__(self, weights: RewardWeights | None = None) -> None:
        self.w = weights or RewardWeights()

    def compute(
        self,
        progress_delta: float,
        lateral_offset: float,
        track_width: float,
        steering_change: float,
        slip_angle: float,
        lap_completed: bool,
    ) -> tuple[float, dict[str, float]]:
        """Return (total_reward, component_dict)."""
        components: dict[str, float] = {}

        # Forward progress reward
        components["progress"] = self.w.progress * progress_delta * 1000.0

        # Time penalty — encourages going faster
        components["time"] = self.w.time_penalty

        # Off-track penalty
        half_width = track_width / 2.0
        if abs(lateral_offset) > half_width:
            overshoot = abs(lateral_offset) - half_width
            components["off_track"] = self.w.off_track * (1.0 + overshoot)
        else:
            components["off_track"] = 0.0

        # Smoothness bonus (low steering change)
        components["smoothness"] = self.w.smoothness * max(0.0, 1.0 - abs(steering_change) * 5.0)

        # Tire slip penalty
        if abs(slip_angle) > 0.15:
            components["slip"] = self.w.slip_penalty * abs(slip_angle)
        else:
            components["slip"] = 0.0

        # Lap completion bonus
        components["completion"] = self.w.completion_bonus if lap_completed else 0.0

        total = sum(components.values())
        return total, components
