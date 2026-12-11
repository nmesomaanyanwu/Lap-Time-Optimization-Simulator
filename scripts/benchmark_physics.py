#!/usr/bin/env python3
"""Benchmark NumPy vs JAX physics step performance.

Compares:
  1. Single-step latency (NumPy vs JAX JIT)
  2. Batch throughput (N vehicles in parallel with JAX vmap)
  3. Multi-substep rollout (scan over substeps)

Usage:
    python scripts/benchmark_physics.py
"""

from __future__ import annotations

import time
import math
import json
import os

import numpy as np


def benchmark_numpy(n_steps: int = 10_000) -> dict:
    """Benchmark the NumPy/Python physics step."""
    from lapopt.physics.dynamics import VehicleDynamics, VehicleParams
    from lapopt.physics.vehicle import VehicleState
    from lapopt.physics.tire_model import PacejkaTireModel
    from lapopt.physics.aero import AeroModel
    from lapopt.physics.drivetrain import Drivetrain

    dynamics = VehicleDynamics(
        vehicle_params=VehicleParams(),
        tire_model=PacejkaTireModel(),
        aero_model=AeroModel(),
        drivetrain=Drivetrain(),
    )

    state = VehicleState(x=0, y=0, heading=0, vx=30.0)
    dt = 0.01
    steering, throttle, brake = 0.1, 0.5, 0.0

    # Warmup
    for _ in range(100):
        state = dynamics.step(state, steering, throttle, brake, 1.0, dt)

    state = VehicleState(x=0, y=0, heading=0, vx=30.0)
    t0 = time.perf_counter()
    for _ in range(n_steps):
        state = dynamics.step(state, steering, throttle, brake, 1.0, dt)
    elapsed = time.perf_counter() - t0

    return {
        "engine": "NumPy",
        "n_steps": n_steps,
        "total_time_s": round(elapsed, 4),
        "steps_per_sec": round(n_steps / elapsed),
        "us_per_step": round(elapsed / n_steps * 1e6, 2),
    }


def benchmark_jax_single(n_steps: int = 2_000) -> dict:
    """Benchmark the JIT-compiled JAX single step."""
    import jax
    import jax.numpy as jnp
    from lapopt.physics.jax_dynamics import step, make_initial_state, DEFAULT_PARAMS

    params = {k: jnp.float32(v) if not isinstance(v, jnp.ndarray) else v
              for k, v in DEFAULT_PARAMS.items()}

    state = make_initial_state(vx=30.0)
    steering = jnp.float32(0.1)
    accel = jnp.float32(0.5)
    grip = jnp.float32(1.0)
    dt = 0.01

    # JIT warmup (includes compilation)
    t_compile_start = time.perf_counter()
    state = step(state, steering, accel, grip, dt, params)
    state.block_until_ready()
    compile_time = time.perf_counter() - t_compile_start

    # Benchmark
    state = make_initial_state(vx=30.0)
    t0 = time.perf_counter()
    for _ in range(n_steps):
        state = step(state, steering, accel, grip, dt, params)
    state.block_until_ready()
    elapsed = time.perf_counter() - t0

    return {
        "engine": "JAX (JIT, single)",
        "n_steps": n_steps,
        "compile_time_s": round(compile_time, 4),
        "total_time_s": round(elapsed, 4),
        "steps_per_sec": round(n_steps / elapsed),
        "us_per_step": round(elapsed / n_steps * 1e6, 2),
    }


def benchmark_jax_batch(batch_sizes: list[int] = None, n_substeps: int = 5,
                        n_iters: int = 200) -> list[dict]:
    """Benchmark batched JAX rollouts (vmap + scan)."""
    import jax
    import jax.numpy as jnp
    from lapopt.physics.jax_dynamics import step_multi, make_initial_state, DEFAULT_PARAMS

    if batch_sizes is None:
        batch_sizes = [1, 4, 16, 64, 256]

    params = {k: jnp.float32(v) if not isinstance(v, jnp.ndarray) else v
              for k, v in DEFAULT_PARAMS.items()}

    results = []
    for N in batch_sizes:
        states = jnp.tile(make_initial_state(vx=30.0), (N, 1))
        steerings = jnp.full(N, 0.1)
        accels = jnp.full(N, 0.5)
        grips = jnp.ones(N)

        # Warmup / compile
        t_comp = time.perf_counter()
        out = step_multi(states, steerings, accels, grips, 0.01, params, n_substeps)
        out.block_until_ready()
        compile_time = time.perf_counter() - t_comp

        t0 = time.perf_counter()
        for _ in range(n_iters):
            states = step_multi(states, steerings, accels, grips, 0.01, params, n_substeps)
        states.block_until_ready()
        elapsed = time.perf_counter() - t0

        total_steps = N * n_substeps * n_iters
        results.append({
            "engine": f"JAX (vmap, N={N})",
            "batch_size": N,
            "n_substeps": n_substeps,
            "n_iters": n_iters,
            "compile_time_s": round(compile_time, 4),
            "total_time_s": round(elapsed, 4),
            "total_physics_steps": total_steps,
            "steps_per_sec": round(total_steps / elapsed),
            "us_per_step": round(elapsed / total_steps * 1e6, 3),
        })
        print(f"  N={N:>5}: {results[-1]['steps_per_sec']:>10,} steps/s  "
              f"({results[-1]['us_per_step']} us/step)")

    return results


def main():
    print("=" * 60)
    print("  Physics Engine Benchmark: NumPy vs JAX/XLA")
    print("=" * 60)

    n_steps = 10_000

    print(f"\n1. NumPy single-step ({n_steps:,} steps)...")
    numpy_result = benchmark_numpy(n_steps)
    print(f"   {numpy_result['steps_per_sec']:,} steps/s "
          f"({numpy_result['us_per_step']} us/step)")

    try:
        import jax
        print(f"\n   JAX version: {jax.__version__}")
        print(f"   Devices: {jax.devices()}")

        print(f"\n2. JAX JIT single-step ({n_steps:,} steps)...")
        jax_single = benchmark_jax_single(n_steps)
        print(f"   {jax_single['steps_per_sec']:,} steps/s "
              f"({jax_single['us_per_step']} us/step)")
        print(f"   JIT compile: {jax_single['compile_time_s']}s")

        speedup = numpy_result['us_per_step'] / max(jax_single['us_per_step'], 0.01)
        print(f"   Speedup vs NumPy: {speedup:.1f}x")

        print(f"\n3. JAX batched rollouts (vmap + scan, 1000 iters)...")
        batch_results = benchmark_jax_batch()

        all_results = {
            "numpy": numpy_result,
            "jax_single": jax_single,
            "jax_batch": batch_results,
            "speedup_single": round(speedup, 2),
        }

    except ImportError:
        print("\n   JAX not installed — skipping JAX benchmarks.")
        print("   Install with: pip install jax jaxlib")
        all_results = {"numpy": numpy_result}

    os.makedirs("results", exist_ok=True)
    with open("results/benchmark_physics.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to results/benchmark_physics.json")


if __name__ == "__main__":
    main()
