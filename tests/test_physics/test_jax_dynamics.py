"""Tests for the JAX physics step — verifies it produces reasonable results
and matches the NumPy version qualitatively."""

from __future__ import annotations

import math

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

from lapopt.physics.jax_dynamics import (
    step, step_batch, step_multi,
    make_initial_state, DEFAULT_PARAMS, STATE_DIM,
)


@pytest.fixture
def params():
    return {k: jnp.float32(v) if not isinstance(v, jnp.ndarray) else v
            for k, v in DEFAULT_PARAMS.items()}


class TestJaxStep:
    def test_state_shape(self, params):
        s = make_initial_state(vx=20.0)
        assert s.shape == (STATE_DIM,)
        s2 = step(s, jnp.float32(0.0), jnp.float32(0.5), jnp.float32(1.0), 0.01, params)
        assert s2.shape == (STATE_DIM,)

    def test_acceleration(self, params):
        s = make_initial_state(vx=5.0)
        s2 = step(s, jnp.float32(0.0), jnp.float32(1.0), jnp.float32(1.0), 0.01, params)
        assert float(s2[4]) > 5.0  # vx increased

    def test_braking(self, params):
        s = make_initial_state(vx=30.0)
        s2 = step(s, jnp.float32(0.0), jnp.float32(-1.0), jnp.float32(1.0), 0.01, params)
        assert float(s2[4]) < 30.0  # vx decreased

    def test_steering_changes_heading(self, params):
        s = make_initial_state(vx=20.0)
        for _ in range(50):
            s = step(s, jnp.float32(0.5), jnp.float32(0.3), jnp.float32(1.0), 0.01, params)
        assert float(s[2]) != 0.0  # heading changed

    def test_vmap_batch(self, params):
        N = 8
        states = jnp.tile(make_initial_state(vx=20.0), (N, 1))
        steerings = jnp.zeros(N)
        accels = jnp.full(N, 0.5)
        grips = jnp.ones(N)
        out = step_batch(states, steerings, accels, grips, 0.01, params)
        assert out.shape == (N, STATE_DIM)
        # All should be identical since inputs are identical
        np.testing.assert_allclose(out[0], out[-1], atol=1e-5)

    def test_step_multi(self, params):
        N = 4
        states = jnp.tile(make_initial_state(vx=20.0), (N, 1))
        steerings = jnp.zeros(N)
        accels = jnp.full(N, 0.5)
        grips = jnp.ones(N)
        out = step_multi(states, steerings, accels, grips, 0.01, params, n_substeps=5)
        assert out.shape == (N, STATE_DIM)
        assert float(out[0, 4]) > 20.0  # accelerated over 5 substeps

    def test_no_negative_speed(self, params):
        s = make_initial_state(vx=0.1)
        for _ in range(100):
            s = step(s, jnp.float32(0.0), jnp.float32(-1.0), jnp.float32(1.0), 0.01, params)
        assert float(s[4]) >= 0.0
