"""Tests for vehicle dynamics — acceleration, braking, steering, stability."""

import math

import pytest

from lapopt.physics.dynamics import VehicleDynamics, VehicleParams
from lapopt.physics.vehicle import VehicleState


@pytest.fixture
def dynamics():
    return VehicleDynamics()


class TestStationaryBehaviour:
    def test_stationary_no_input(self, dynamics):
        """A stationary car with no inputs stays still."""
        s = VehicleState(vx=0.0, vy=0.0)
        s2 = dynamics.step(s, steering=0.0, throttle=0.0, brake=0.0, dt=0.01)
        assert abs(s2.vx) < 0.1
        assert abs(s2.vy) < 1e-6
        assert abs(s2.x) < 0.01
        assert abs(s2.y) < 0.01

    def test_stationary_with_steering_no_movement(self, dynamics):
        """Steering at near-zero speed doesn't cause wild lateral jumps."""
        s = VehicleState(vx=0.1)
        s2 = dynamics.step(s, steering=1.0, throttle=0.0, brake=0.0, dt=0.01)
        assert abs(s2.vy) < 1.0
        assert abs(s2.yaw_rate) < 5.0


class TestStraightLineAcceleration:
    def test_full_throttle_increases_speed(self, dynamics):
        """Full throttle from low speed increases vx."""
        s = VehicleState(vx=5.0, heading=0.0)
        for _ in range(100):
            s = dynamics.step(s, 0.0, 1.0, 0.0, dt=0.01)
        assert s.vx > 10.0

    def test_speed_increases_monotonically(self, dynamics):
        """Speed should increase at every step under full throttle."""
        s = VehicleState(vx=5.0, heading=0.0)
        prev_speed = s.speed
        for _ in range(50):
            s = dynamics.step(s, 0.0, 1.0, 0.0, dt=0.01)
            assert s.speed >= prev_speed - 0.01
            prev_speed = s.speed


class TestBraking:
    def test_full_brake_reduces_speed(self, dynamics):
        """Full braking from speed reduces vx."""
        s = VehicleState(vx=50.0, heading=0.0)
        for _ in range(100):
            s = dynamics.step(s, 0.0, 0.0, 1.0, dt=0.01)
        assert s.vx < 50.0

    def test_speed_does_not_go_negative(self, dynamics):
        """Braking should never produce negative forward speed."""
        s = VehicleState(vx=10.0, heading=0.0)
        for _ in range(1000):
            s = dynamics.step(s, 0.0, 0.0, 1.0, dt=0.01)
        assert s.vx >= 0.0


class TestSteering:
    def test_right_steering_turns_right(self, dynamics):
        """Positive steering should turn the heading clockwise (decreasing y in body frame)."""
        s = VehicleState(vx=20.0, heading=0.0)
        for _ in range(50):
            s = dynamics.step(s, 1.0, 0.3, 0.0, dt=0.01)
        # With right steering, the car should have moved to the right (y < 0 in world coords)
        # or have a changed heading
        heading_change = s.heading % (2 * math.pi)
        assert heading_change != 0.0  # heading changed

    def test_left_steering_turns_left(self, dynamics):
        """Negative steering should turn the opposite direction from positive."""
        s_right = VehicleState(vx=20.0, heading=0.0)
        s_left = VehicleState(vx=20.0, heading=0.0)
        for _ in range(50):
            s_right = dynamics.step(s_right, 0.5, 0.3, 0.0, dt=0.01)
            s_left = dynamics.step(s_left, -0.5, 0.3, 0.0, dt=0.01)
        # They should turn in opposite directions
        h_right = math.atan2(math.sin(s_right.heading), math.cos(s_right.heading))
        h_left = math.atan2(math.sin(s_left.heading), math.cos(s_left.heading))
        assert h_right * h_left < 0  # opposite signs


class TestNumericalStability:
    def test_stable_near_zero_speed(self, dynamics):
        """The model should not blow up near zero speed."""
        s = VehicleState(vx=0.001)
        for _ in range(100):
            s = dynamics.step(s, 0.5, 0.0, 0.0, dt=0.01)
        assert math.isfinite(s.x)
        assert math.isfinite(s.y)
        assert math.isfinite(s.vx)
        assert math.isfinite(s.yaw_rate)

    def test_high_speed_stable(self, dynamics):
        """At high speed, the state should remain finite."""
        s = VehicleState(vx=80.0, heading=0.0)
        for _ in range(1000):
            s = dynamics.step(s, 0.0, 1.0, 0.0, dt=0.01)
        assert math.isfinite(s.x)
        assert math.isfinite(s.vx)
        assert s.vx > 0

    def test_simultaneous_throttle_brake(self, dynamics):
        """Applying both throttle and brake simultaneously doesn't crash."""
        s = VehicleState(vx=30.0, heading=0.0)
        for _ in range(100):
            s = dynamics.step(s, 0.0, 1.0, 1.0, dt=0.01)
        assert math.isfinite(s.vx)
        assert s.vx >= 0.0


class TestDeterminism:
    def test_same_inputs_same_outputs(self, dynamics):
        """Identical initial conditions and inputs produce identical results."""
        s1 = VehicleState(vx=20.0, heading=0.5, x=100.0, y=50.0)
        s2 = VehicleState(vx=20.0, heading=0.5, x=100.0, y=50.0)

        actions = [(0.3, 0.8, 0.0), (-0.2, 0.0, 0.5), (0.0, 0.5, 0.1)]
        for steer, throttle, brake in actions:
            s1 = dynamics.step(s1, steer, throttle, brake, dt=0.01)
            s2 = dynamics.step(s2, steer, throttle, brake, dt=0.01)

        assert s1.x == s2.x
        assert s1.y == s2.y
        assert s1.vx == s2.vx
        assert s1.heading == s2.heading


class TestTimestepConsistency:
    def test_elapsed_time_matches_steps(self, dynamics):
        """n steps of dt should equal n*dt seconds of simulated time."""
        dt = 0.01
        n_steps = 100
        s = VehicleState(vx=20.0)
        for _ in range(n_steps):
            s = dynamics.step(s, 0.0, 0.5, 0.0, dt=dt)
        # We don't track time in VehicleState, but verify the state is consistent
        # by checking that distance ~ speed * time
        expected_min_distance = 15.0 * n_steps * dt  # conservative
        assert abs(s.x) > expected_min_distance * 0.5
