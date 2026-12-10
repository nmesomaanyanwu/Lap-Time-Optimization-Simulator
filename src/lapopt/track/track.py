"""Spline-based track representation."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline


@dataclass
class TrackQuery:
    """Result of querying a position against the track."""

    progress: float          # 0..1 fraction around the lap
    lateral_offset: float    # signed distance from centreline (m)
    track_heading: float     # heading of the track at the nearest point (rad)
    curvature: float         # 1/radius at the nearest point
    track_width: float       # width at the nearest point (m)


class Track:
    """A closed-circuit race track built from centreline waypoints.

    The centreline is parameterised by arc-length using cubic splines.
    """

    def __init__(
        self,
        waypoints_x: list[float],
        waypoints_y: list[float],
        widths: list[float] | None = None,
    ) -> None:
        n = len(waypoints_x)
        assert n == len(waypoints_y) and n >= 4, "Need >= 4 waypoints"

        self.n_waypoints = n
        self.widths_raw = widths if widths else [10.0] * n

        wx = list(waypoints_x)
        wy = list(waypoints_y)
        ws = list(self.widths_raw)

        # Ensure geometric closure for periodic spline.
        closure_gap = math.hypot(wx[-1] - wx[0], wy[-1] - wy[0])
        if closure_gap < 1.0:
            # Replace the last point with an exact copy of the first
            wx[-1] = wx[0]
            wy[-1] = wy[0]
            ws[-1] = ws[0]
        else:
            # Append the first point to close the loop
            wx.append(wx[0])
            wy.append(wy[0])
            ws.append(ws[0])

        # Compute cumulative arc-length parameter
        dists = [0.0]
        for i in range(1, len(wx)):
            d = math.hypot(wx[i] - wx[i - 1], wy[i] - wy[i - 1])
            dists.append(dists[-1] + d)
        self.total_length = dists[-1]

        # Normalise to [0, 1]
        t = np.array(dists) / self.total_length

        # Build splines
        self._sx = CubicSpline(t, wx, bc_type="periodic")
        self._sy = CubicSpline(t, wy, bc_type="periodic")
        self._sw = CubicSpline(t, ws, bc_type="periodic")

        # Pre-sample for fast nearest-point lookup
        self._n_samples = max(1000, n * 20)
        self._t_samples = np.linspace(0, 1, self._n_samples, endpoint=False)
        self._x_samples = self._sx(self._t_samples)
        self._y_samples = self._sy(self._t_samples)

        # Cache start/finish position and heading
        self.start_x, self.start_y = self.evaluate(0.0)
        self.start_heading = self.heading_at(0.005)

    def evaluate(self, t: float) -> tuple[float, float]:
        """Centreline (x, y) at normalised parameter t in [0, 1]."""
        t = t % 1.0
        return float(self._sx(t)), float(self._sy(t))

    def heading_at(self, t: float) -> float:
        """Track heading (radians) at parameter t."""
        t = t % 1.0
        dx = float(self._sx(t, 1))
        dy = float(self._sy(t, 1))
        return math.atan2(dy, dx)

    def curvature_at(self, t: float) -> float:
        """Signed curvature at parameter t."""
        t = t % 1.0
        dx = float(self._sx(t, 1))
        dy = float(self._sy(t, 1))
        ddx = float(self._sx(t, 2))
        ddy = float(self._sy(t, 2))
        denom = (dx ** 2 + dy ** 2) ** 1.5
        if denom < 1e-9:
            return 0.0
        return (dx * ddy - dy * ddx) / denom

    def width_at(self, t: float) -> float:
        """Track width (metres) at parameter t."""
        return float(self._sw(t % 1.0))

    def query(self, x: float, y: float) -> TrackQuery:
        """Find the nearest track point and return a full query result."""
        dx = self._x_samples - x
        dy = self._y_samples - y
        dists_sq = dx * dx + dy * dy
        idx = int(np.argmin(dists_sq))

        t = float(self._t_samples[idx])
        cx, cy = float(self._x_samples[idx]), float(self._y_samples[idx])

        # Signed lateral offset (positive = left of centreline)
        track_heading = self.heading_at(t)
        rel_x = x - cx
        rel_y = y - cy
        lateral = -rel_x * math.sin(track_heading) + rel_y * math.cos(track_heading)

        return TrackQuery(
            progress=t,
            lateral_offset=lateral,
            track_heading=track_heading,
            curvature=self.curvature_at(t),
            track_width=self.width_at(t),
        )

    def get_lookahead(
        self, progress: float, n_points: int = 10, spacing_m: float = 10.0
    ) -> list[tuple[float, float]]:
        """Return upcoming (curvature, width) tuples ahead of current progress."""
        dt = spacing_m / self.total_length
        result = []
        for i in range(1, n_points + 1):
            t = (progress + i * dt) % 1.0
            result.append((self.curvature_at(t), self.width_at(t)))
        return result
