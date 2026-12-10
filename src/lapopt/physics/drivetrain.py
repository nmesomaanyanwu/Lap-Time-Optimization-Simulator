"""Engine, gearbox, and braking model."""

from __future__ import annotations

import bisect
from dataclasses import dataclass, field


@dataclass
class DrivetrainParams:
    """Drivetrain configuration."""

    # Engine torque curve: list of (rpm, torque_Nm) pairs
    torque_curve: list[tuple[float, float]] = field(default_factory=lambda: [
        (3000, 300),
        (5000, 420),
        (7000, 480),
        (9000, 500),
        (11000, 470),
        (13000, 400),
        (15000, 300),
    ])

    gear_ratios: list[float] = field(default_factory=lambda: [
        3.5, 2.6, 2.0, 1.6, 1.3, 1.1, 0.95, 0.85,
    ])

    final_drive: float = 3.2
    tire_radius: float = 0.33  # metres
    max_brake_force: float = 30000.0  # N total
    brake_bias: float = 0.6  # fraction to front axle

    idle_rpm: float = 3000.0
    max_rpm: float = 15000.0


class Drivetrain:
    """Converts throttle/brake inputs into longitudinal forces."""

    def __init__(self, params: DrivetrainParams | None = None) -> None:
        self.params = params or DrivetrainParams()
        self._rpm_vals = [p[0] for p in self.params.torque_curve]
        self._torque_vals = [p[1] for p in self.params.torque_curve]

    def engine_torque(self, rpm: float) -> float:
        """Linearly interpolate the torque curve."""
        rpm = max(self.params.idle_rpm, min(rpm, self.params.max_rpm))
        idx = bisect.bisect_right(self._rpm_vals, rpm) - 1
        idx = max(0, min(idx, len(self._rpm_vals) - 2))
        r0, r1 = self._rpm_vals[idx], self._rpm_vals[idx + 1]
        t0, t1 = self._torque_vals[idx], self._torque_vals[idx + 1]
        frac = (rpm - r0) / (r1 - r0) if r1 != r0 else 0.0
        return t0 + frac * (t1 - t0)

    def wheel_torque(self, rpm: float, gear: int, throttle: float) -> float:
        """Net drive torque at the wheels for given throttle [0, 1]."""
        p = self.params
        gear_idx = max(0, min(gear - 1, len(p.gear_ratios) - 1))
        ratio = p.gear_ratios[gear_idx] * p.final_drive
        return self.engine_torque(rpm) * ratio * max(0.0, min(throttle, 1.0))

    def drive_force(self, rpm: float, gear: int, throttle: float) -> float:
        """Longitudinal drive force at the contact patch (N)."""
        return self.wheel_torque(rpm, gear, throttle) / self.params.tire_radius

    def brake_force(self, brake_input: float) -> tuple[float, float]:
        """Return (front_brake_N, rear_brake_N) for brake input [0, 1]."""
        total = self.params.max_brake_force * max(0.0, min(brake_input, 1.0))
        front = total * self.params.brake_bias
        rear = total * (1.0 - self.params.brake_bias)
        return front, rear

    def rpm_from_speed(self, speed: float, gear: int) -> float:
        """Compute engine RPM from wheel speed and gear."""
        p = self.params
        gear_idx = max(0, min(gear - 1, len(p.gear_ratios) - 1))
        ratio = p.gear_ratios[gear_idx] * p.final_drive
        wheel_rps = speed / (2.0 * 3.14159265 * p.tire_radius)
        return max(p.idle_rpm, min(wheel_rps * ratio * 60.0, p.max_rpm))

    def auto_gear(self, speed: float, current_gear: int) -> int:
        """Simple auto-shift: upshift at high RPM, downshift at low RPM."""
        p = self.params
        rpm = self.rpm_from_speed(speed, current_gear)
        num_gears = len(p.gear_ratios)

        if rpm > p.max_rpm * 0.92 and current_gear < num_gears:
            return current_gear + 1
        if rpm < p.idle_rpm * 1.2 and current_gear > 1:
            return current_gear - 1
        return current_gear
