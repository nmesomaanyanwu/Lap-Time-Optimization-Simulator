"""Bicycle-model vehicle dynamics integrator."""

from __future__ import annotations

import math
from dataclasses import dataclass

from lapopt.physics.vehicle import VehicleState
from lapopt.physics.tire_model import PacejkaTireModel
from lapopt.physics.aero import AeroModel
from lapopt.physics.drivetrain import Drivetrain


@dataclass
class VehicleParams:
    """Physical constants for the vehicle."""

    mass: float = 798.0       # kg (F1-like)
    wheelbase: float = 3.5    # metres
    cg_to_front: float = 1.7  # metres (CG to front axle)
    cg_to_rear: float = 1.8   # metres (CG to rear axle)
    cg_height: float = 0.3    # metres
    max_steer_angle: float = math.radians(20)  # max steering angle
    yaw_inertia: float = 1200.0  # kg*m^2


class VehicleDynamics:
    """Bicycle-model integrator combining tire, aero, and drivetrain forces.

    The bicycle model collapses left/right wheels into single front/rear
    contact patches. This keeps the state space small for RL while preserving
    oversteer/understeer behaviour.
    """

    def __init__(
        self,
        vehicle_params: VehicleParams | None = None,
        tire_model: PacejkaTireModel | None = None,
        aero_model: AeroModel | None = None,
        drivetrain: Drivetrain | None = None,
    ) -> None:
        self.vp = vehicle_params or VehicleParams()
        self.tire = tire_model or PacejkaTireModel()
        self.aero = aero_model or AeroModel()
        self.drivetrain = drivetrain or Drivetrain()

    def _compute_normal_loads(self, state: VehicleState) -> tuple[float, float]:
        """Static + longitudinal-transfer normal loads on front/rear axles."""
        vp = self.vp
        g = 9.81
        total_weight = vp.mass * g + self.aero.downforce(state.speed)

        # Static distribution
        front_static = total_weight * (vp.cg_to_rear / vp.wheelbase)
        rear_static = total_weight * (vp.cg_to_front / vp.wheelbase)

        # Longitudinal weight transfer
        transfer = vp.mass * state.longitudinal_accel * vp.cg_height / vp.wheelbase
        front_load = max(0.0, front_static - transfer)
        rear_load = max(0.0, rear_static + transfer)

        return front_load, rear_load

    def step(
        self,
        state: VehicleState,
        steering: float,
        throttle: float,
        brake: float,
        surface_grip: float = 1.0,
        dt: float = 0.01,
    ) -> VehicleState:
        """Advance the vehicle state by dt seconds.

        Parameters
        ----------
        state : VehicleState
            Current state.
        steering : float
            Normalised steering input [-1, 1].
        throttle : float
            Throttle input [0, 1].
        brake : float
            Brake input [0, 1].
        surface_grip : float
            Track surface grip multiplier.
        dt : float
            Timestep in seconds.
        """
        vp = self.vp
        s = state.copy()

        steer_angle = steering * vp.max_steer_angle

        # Auto-shift
        s.gear = self.drivetrain.auto_gear(s.speed, s.gear)
        s.rpm = self.drivetrain.rpm_from_speed(max(s.vx, 0.1), s.gear)

        # Normal loads
        front_load, rear_load = self._compute_normal_loads(s)

        # Tire slip angles (bicycle model)
        if abs(s.vx) < 0.5:
            alpha_f = 0.0
            alpha_r = 0.0
        else:
            alpha_f = steer_angle - math.atan2(
                s.vy + vp.cg_to_front * s.yaw_rate, abs(s.vx)
            )
            alpha_r = -math.atan2(
                s.vy - vp.cg_to_rear * s.yaw_rate, abs(s.vx)
            )

        # Longitudinal slip ratio (simplified)
        drive_force = self.drivetrain.drive_force(s.rpm, s.gear, throttle)
        front_brake, rear_brake = self.drivetrain.brake_force(brake)
        slip_ratio_r = 0.0
        if abs(s.vx) > 0.5:
            net_lon_force = drive_force - rear_brake
            slip_ratio_r = net_lon_force / max(rear_load * 1.0, 1.0) * 0.1

        # Tire forces
        fy_front, _ = self.tire.compute_forces(
            alpha_f, 0.0, front_load, surface_grip
        )
        fy_rear, fx_rear = self.tire.compute_forces(
            alpha_r, slip_ratio_r, rear_load, surface_grip
        )

        # Longitudinal dynamics
        drag = self.aero.drag_force(s.speed)
        fx_total = drive_force - front_brake - rear_brake - drag + fx_rear
        ax = fx_total / vp.mass

        # Lateral dynamics
        fy_total = fy_front * math.cos(steer_angle) + fy_rear
        ay = fy_total / vp.mass

        # Yaw moment
        moment = fy_front * math.cos(steer_angle) * vp.cg_to_front - fy_rear * vp.cg_to_rear
        yaw_accel = moment / vp.yaw_inertia

        # Euler integration (body frame)
        s.vx += (ax + s.vy * s.yaw_rate) * dt
        s.vy += (ay - s.vx * s.yaw_rate) * dt
        s.yaw_rate += yaw_accel * dt

        # Clamp speed to physical limits
        s.vx = max(s.vx, 0.0)
        s.vx = min(s.vx, 100.0)  # ~360 km/h hard cap
        s.vy = max(-30.0, min(s.vy, 30.0))

        # Update heading and world-frame position
        s.heading += s.yaw_rate * dt
        s.heading = s.heading % (2.0 * math.pi)

        cos_h = math.cos(s.heading)
        sin_h = math.sin(s.heading)
        s.x += (s.vx * cos_h - s.vy * sin_h) * dt
        s.y += (s.vx * sin_h + s.vy * cos_h) * dt

        # Store accelerations for telemetry
        s.longitudinal_accel = ax
        s.lateral_accel = ay

        return s
