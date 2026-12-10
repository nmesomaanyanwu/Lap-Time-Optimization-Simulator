"""Vehicle state representation."""

from __future__ import annotations

import dataclasses
import math


@dataclasses.dataclass
class VehicleState:
    """Full kinematic and dynamic state of the vehicle."""

    # Position
    x: float = 0.0
    y: float = 0.0

    # Orientation and angular rate
    heading: float = 0.0  # radians, 0 = +x direction
    yaw_rate: float = 0.0  # rad/s

    # Velocities in the body frame
    vx: float = 0.0  # longitudinal (forward) m/s
    vy: float = 0.0  # lateral m/s

    # Drivetrain
    gear: int = 1
    rpm: float = 3000.0

    # Telemetry helpers
    lateral_accel: float = 0.0
    longitudinal_accel: float = 0.0

    @property
    def speed(self) -> float:
        """Total speed in m/s."""
        return math.hypot(self.vx, self.vy)

    @property
    def slip_angle(self) -> float:
        """Vehicle body slip angle in radians."""
        if abs(self.vx) < 0.5:
            return 0.0
        return math.atan2(self.vy, self.vx)

    def copy(self) -> VehicleState:
        return dataclasses.replace(self)
