"""Aerodynamic drag and downforce model."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class AeroParams:
    """Aerodynamic parameters."""

    Cd: float = 1.0     # Drag coefficient
    Cl: float = 3.0     # Downforce (lift) coefficient
    frontal_area: float = 1.5  # m^2
    air_density: float = 1.225  # kg/m^3 (sea level)


class AeroModel:
    """Computes aerodynamic forces as a function of speed."""

    def __init__(self, params: AeroParams | None = None) -> None:
        self.params = params or AeroParams()

    def drag_force(self, speed: float) -> float:
        """Aerodynamic drag in Newtons (opposes motion)."""
        p = self.params
        return 0.5 * p.Cd * p.frontal_area * p.air_density * speed ** 2

    def downforce(self, speed: float) -> float:
        """Aerodynamic downforce in Newtons (pushes car into track)."""
        p = self.params
        return 0.5 * p.Cl * p.frontal_area * p.air_density * speed ** 2
