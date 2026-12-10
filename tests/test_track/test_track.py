"""Tests for track representation — closure, queries, lap semantics."""

import math

import pytest
import numpy as np

from lapopt.track.track import Track
from lapopt.track.loader import load_track


def _make_oval_track() -> Track:
    """Create the simple oval for testing."""
    return load_track("configs/tracks/simple_oval.yaml")


@pytest.fixture
def oval_track():
    return _make_oval_track()


class TestTrackClosure:
    def test_periodic_spline_closes(self, oval_track):
        """The track at t=0 and t≈1 should be the same point."""
        x0, y0 = oval_track.evaluate(0.0)
        x1, y1 = oval_track.evaluate(0.9999)
        gap = math.hypot(x1 - x0, y1 - y0)
        assert gap < 5.0, f"Track closure gap {gap:.1f}m is too large"

    def test_heading_continuous_through_seam(self, oval_track):
        """Heading should not jump wildly at the start/finish seam."""
        h_before = oval_track.heading_at(0.995)
        h_after = oval_track.heading_at(0.005)
        diff = abs(math.atan2(math.sin(h_after - h_before), math.cos(h_after - h_before)))
        assert diff < math.radians(30), f"Heading jump at seam: {math.degrees(diff):.1f}°"


class TestTrackQuery:
    def test_on_centreline_has_zero_offset(self, oval_track):
        """A point on the centreline should have near-zero lateral offset."""
        x, y = oval_track.evaluate(0.25)
        tq = oval_track.query(x, y)
        assert abs(tq.lateral_offset) < 1.0
        assert abs(tq.progress - 0.25) < 0.02

    def test_offset_point_has_nonzero_offset(self, oval_track):
        """A point shifted perpendicular to the track has a lateral offset."""
        t = 0.1
        x, y = oval_track.evaluate(t)
        h = oval_track.heading_at(t)
        # Shift 5m to the left of the centreline
        x_off = x - 5.0 * math.sin(h)
        y_off = y + 5.0 * math.cos(h)
        tq = oval_track.query(x_off, y_off)
        assert abs(tq.lateral_offset) > 3.0

    def test_progress_increases_along_track(self, oval_track):
        """Sampling points forward along the track should give increasing progress."""
        progresses = []
        for i in range(20):
            t = i / 20.0
            x, y = oval_track.evaluate(t)
            tq = oval_track.query(x, y)
            progresses.append(tq.progress)
        # Progress should be monotonically increasing (mod 1.0, within tolerance)
        for i in range(1, len(progresses)):
            delta = progresses[i] - progresses[i - 1]
            if delta < -0.5:
                delta += 1.0
            assert delta > -0.02, f"Progress went backward at step {i}"


class TestLookahead:
    def test_lookahead_returns_correct_count(self, oval_track):
        """get_lookahead returns the requested number of points."""
        result = oval_track.get_lookahead(0.0, n_points=10, spacing_m=10.0)
        assert len(result) == 10

    def test_lookahead_contains_curvature_and_width(self, oval_track):
        result = oval_track.get_lookahead(0.0, n_points=5, spacing_m=20.0)
        for curv, width in result:
            assert math.isfinite(curv)
            assert width > 0


class TestTrackProperties:
    def test_total_length_positive(self, oval_track):
        assert oval_track.total_length > 100

    def test_width_positive_everywhere(self, oval_track):
        for t in np.linspace(0, 1, 100):
            w = oval_track.width_at(t)
            assert w > 0

    def test_curvature_finite(self, oval_track):
        for t in np.linspace(0, 1, 100):
            c = oval_track.curvature_at(t)
            assert math.isfinite(c)


class TestTrackFromConfig:
    def test_load_monza(self):
        track = load_track("configs/tracks/monza.yaml")
        assert track.total_length > 2000
        assert track.n_waypoints > 100

    def test_load_spa(self):
        track = load_track("configs/tracks/spa.yaml")
        assert track.total_length > 2000
        assert track.n_waypoints > 100
