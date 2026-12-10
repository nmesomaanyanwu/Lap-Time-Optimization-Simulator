"""Simplified Pacejka 'Magic Formula' tire model."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class TireParams:
    """Parameters for the Pacejka Magic Formula: F = D * sin(C * atan(B*x - E*(B*x - atan(B*x))))."""

    B: float = 10.0   # Stiffness factor
    C: float = 1.9    # Shape factor
    D: float = 1.0    # Peak factor (normalised — multiplied by Fz at runtime)
    E: float = -0.5   # Curvature factor


class PacejkaTireModel:
    """Computes lateral and longitudinal tire forces using the Pacejka model.

    Uses a friction-ellipse to combine lateral and longitudinal forces so the
    total force never exceeds the grip limit.
    """

    def __init__(
        self,
        lateral_params: TireParams | None = None,
        longitudinal_params: TireParams | None = None,
        mu: float = 1.0,
    ) -> None:
        self.lat = lateral_params or TireParams(B=10.0, C=1.9, D=1.0, E=-0.5)
        self.lon = longitudinal_params or TireParams(B=12.0, C=2.3, D=1.0, E=-0.6)
        self.mu = mu  # surface grip multiplier

    @staticmethod
    def _magic_formula(params: TireParams, slip: float, normal_load: float) -> float:
        """Evaluate the Pacejka formula for a single axis."""
        peak = params.D * normal_load
        bx = params.B * slip
        return peak * math.sin(
            params.C * math.atan(bx - params.E * (bx - math.atan(bx)))
        )

    def compute_forces(
        self,
        slip_angle: float,
        slip_ratio: float,
        normal_load: float,
        surface_grip: float = 1.0,
    ) -> tuple[float, float]:
        """Return (lateral_force, longitudinal_force) in Newtons.

        Parameters
        ----------
        slip_angle : float
            Tire slip angle in radians.
        slip_ratio : float
            Longitudinal slip ratio (dimensionless).
        normal_load : float
            Vertical load on the tire in Newtons.
        surface_grip : float
            Multiplier for surface type (1.0 = dry asphalt).
        """
        effective_grip = self.mu * surface_grip
        effective_load = normal_load * effective_grip

        fy_raw = self._magic_formula(self.lat, slip_angle, effective_load)
        fx_raw = self._magic_formula(self.lon, slip_ratio, effective_load)

        # Friction ellipse: limit combined force magnitude
        max_force = effective_load * self.lat.D
        combined = math.hypot(fx_raw, fy_raw)
        if combined > max_force and combined > 0:
            scale = max_force / combined
            fx_raw *= scale
            fy_raw *= scale

        return fy_raw, fx_raw
