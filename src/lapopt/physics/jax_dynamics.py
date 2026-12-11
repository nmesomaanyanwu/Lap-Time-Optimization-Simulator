"""JAX/XLA-compiled vehicle dynamics for vectorised rollouts.

This module re-implements the bicycle-model physics step from dynamics.py
using JAX arrays so the step function can be:
  1. JIT-compiled for single-step speedup
  2. vmap'd to run many vehicles in parallel (batch rollouts)

Requires: pip install jax jaxlib
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp


# Vehicle state is a flat array for JAX compatibility:
#   [x, y, heading, yaw_rate, vx, vy, gear, rpm, lon_accel, lat_accel]
_X, _Y, _HEADING, _YAW_RATE, _VX, _VY = 0, 1, 2, 3, 4, 5
_GEAR, _RPM, _LON_ACCEL, _LAT_ACCEL = 6, 7, 8, 9
STATE_DIM = 10

# Default vehicle parameters as a dict of arrays
DEFAULT_PARAMS = {
    "mass": 798.0,
    "wheelbase": 3.5,
    "cg_to_front": 1.7,
    "cg_to_rear": 1.8,
    "cg_height": 0.3,
    "max_steer_angle": jnp.radians(20.0),
    "yaw_inertia": 1200.0,
    "Cd": 1.0,
    "Cl": 3.0,
    "frontal_area": 1.5,
    "air_density": 1.225,
    "tire_B_lat": 10.0,
    "tire_C_lat": 1.9,
    "tire_D_lat": 1.0,
    "tire_E_lat": -0.5,
    "tire_B_lon": 12.0,
    "tire_C_lon": 2.3,
    "tire_D_lon": 1.0,
    "tire_E_lon": -0.6,
    "tire_radius": 0.33,
    "max_brake_force": 30000.0,
    "brake_bias": 0.6,
    "drive_force_max": 15000.0,
}


def make_initial_state(x: float = 0.0, y: float = 0.0,
                       heading: float = 0.0, vx: float = 0.5) -> jnp.ndarray:
    return jnp.array([x, y, heading, 0.0, vx, 0.0, 1.0, 3000.0, 0.0, 0.0])


def _pacejka(B: float, C: float, D: float, E: float,
             slip: jnp.ndarray, normal_load: jnp.ndarray) -> jnp.ndarray:
    peak = D * normal_load
    bx = B * slip
    return peak * jnp.sin(C * jnp.arctan(bx - E * (bx - jnp.arctan(bx))))


@partial(jax.jit, static_argnames=())
def step(state: jnp.ndarray, steering: jnp.ndarray, accel: jnp.ndarray,
         surface_grip: jnp.ndarray, dt: float, params: dict) -> jnp.ndarray:
    """Advance vehicle state by dt seconds (JIT-compiled).

    Args:
        state: shape (10,) vehicle state vector
        steering: scalar in [-1, 1]
        accel: scalar in [-1, 1] (positive = throttle, negative = brake)
        surface_grip: scalar grip multiplier
        dt: timestep in seconds
        params: dict of vehicle parameters

    Returns:
        Updated state vector (10,)
    """
    p = params
    g = 9.81

    vx = state[_VX]
    vy = state[_VY]
    yaw_rate = state[_YAW_RATE]
    heading = state[_HEADING]
    lon_accel = state[_LON_ACCEL]

    steer_angle = steering * p["max_steer_angle"]
    speed = jnp.sqrt(vx**2 + vy**2)

    throttle = jnp.clip(accel, 0.0, 1.0)
    brake = jnp.clip(-accel, 0.0, 1.0)

    # Aero
    q = 0.5 * p["air_density"] * p["frontal_area"] * speed**2
    drag = p["Cd"] * q
    downforce = p["Cl"] * q

    # Normal loads
    total_weight = p["mass"] * g + downforce
    front_static = total_weight * (p["cg_to_rear"] / p["wheelbase"])
    rear_static = total_weight * (p["cg_to_front"] / p["wheelbase"])
    transfer = p["mass"] * lon_accel * p["cg_height"] / p["wheelbase"]
    front_load = jnp.maximum(0.0, front_static - transfer)
    rear_load = jnp.maximum(0.0, rear_static + transfer)

    # Slip angles (guard low speed)
    safe_vx = jnp.maximum(jnp.abs(vx), 0.5)
    alpha_f = steer_angle - jnp.arctan2(vy + p["cg_to_front"] * yaw_rate, safe_vx)
    alpha_r = -jnp.arctan2(vy - p["cg_to_rear"] * yaw_rate, safe_vx)
    low_speed_mask = jnp.abs(vx) < 0.5
    alpha_f = jnp.where(low_speed_mask, 0.0, alpha_f)
    alpha_r = jnp.where(low_speed_mask, 0.0, alpha_r)

    # Drive/brake forces (simplified)
    drive_force = p["drive_force_max"] * throttle
    total_brake = p["max_brake_force"] * brake
    front_brake = total_brake * p["brake_bias"]
    rear_brake = total_brake * (1.0 - p["brake_bias"])

    # Slip ratio
    net_lon = drive_force - rear_brake
    slip_ratio_r = jnp.where(
        jnp.abs(vx) > 0.5,
        net_lon / jnp.maximum(rear_load, 1.0) * 0.1,
        0.0,
    )

    # Tire forces
    eff_grip = surface_grip
    fy_front = _pacejka(p["tire_B_lat"], p["tire_C_lat"], p["tire_D_lat"], p["tire_E_lat"],
                        alpha_f, front_load * eff_grip)
    fy_rear = _pacejka(p["tire_B_lat"], p["tire_C_lat"], p["tire_D_lat"], p["tire_E_lat"],
                       alpha_r, rear_load * eff_grip)
    fx_rear = _pacejka(p["tire_B_lon"], p["tire_C_lon"], p["tire_D_lon"], p["tire_E_lon"],
                       slip_ratio_r, rear_load * eff_grip)

    # Friction ellipse
    max_force_f = front_load * eff_grip * p["tire_D_lat"]
    combined_f = jnp.sqrt(fy_front**2)
    scale_f = jnp.where(combined_f > max_force_f, max_force_f / jnp.maximum(combined_f, 1e-6), 1.0)
    fy_front = fy_front * scale_f

    max_force_r = rear_load * eff_grip * p["tire_D_lat"]
    combined_r = jnp.sqrt(fx_rear**2 + fy_rear**2)
    scale_r = jnp.where(combined_r > max_force_r, max_force_r / jnp.maximum(combined_r, 1e-6), 1.0)
    fx_rear = fx_rear * scale_r
    fy_rear = fy_rear * scale_r

    # Longitudinal
    fx_total = drive_force - front_brake - rear_brake - drag + fx_rear
    ax = fx_total / p["mass"]

    # Lateral
    fy_total = fy_front * jnp.cos(steer_angle) + fy_rear
    ay = fy_total / p["mass"]

    # Yaw
    moment = fy_front * jnp.cos(steer_angle) * p["cg_to_front"] - fy_rear * p["cg_to_rear"]
    yaw_accel = moment / p["yaw_inertia"]

    # Euler integration
    new_vx = jnp.maximum(vx + (ax + vy * yaw_rate) * dt, 0.0)
    new_vy = vy + (ay - vx * yaw_rate) * dt
    new_yaw_rate = yaw_rate + yaw_accel * dt
    new_heading = (heading + new_yaw_rate * dt) % (2.0 * jnp.pi)

    cos_h = jnp.cos(new_heading)
    sin_h = jnp.sin(new_heading)
    new_x = state[_X] + (new_vx * cos_h - new_vy * sin_h) * dt
    new_y = state[_Y] + (new_vx * sin_h + new_vy * cos_h) * dt

    return jnp.array([
        new_x, new_y, new_heading, new_yaw_rate,
        new_vx, new_vy, state[_GEAR], state[_RPM],
        ax, ay,
    ])


# Vectorised: run N vehicles in parallel
step_batch = jax.vmap(step, in_axes=(0, 0, 0, 0, None, None))


def step_multi(states: jnp.ndarray, steerings: jnp.ndarray,
               accels: jnp.ndarray, grips: jnp.ndarray,
               dt: float, params: dict | None = None, n_substeps: int = 5) -> jnp.ndarray:
    """Run n_substeps physics steps on a batch of vehicles.

    Args:
        states: (N, 10) batch of vehicle states
        steerings: (N,) steering inputs
        accels: (N,) accel inputs
        grips: (N,) surface grip
        dt: per-substep timestep
        params: vehicle parameters
        n_substeps: number of integration steps

    Returns:
        (N, 10) updated states
    """
    if params is None:
        params = {k: jnp.float32(v) if not isinstance(v, jnp.ndarray) else v
                  for k, v in DEFAULT_PARAMS.items()}

    def body_fn(carry, _):
        return step_batch(carry, steerings, accels, grips, dt, params), None

    final_states, _ = jax.lax.scan(body_fn, states, None, length=n_substeps)
    return final_states
