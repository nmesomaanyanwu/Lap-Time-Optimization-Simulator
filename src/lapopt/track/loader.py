"""Load track definitions from YAML config files."""

from __future__ import annotations

import math

import yaml

from lapopt.track.track import Track


def _generate_from_segments(segments: list[dict]) -> tuple[list[float], list[float]]:
    """Generate waypoints from a list of segment definitions."""
    x, y = 0.0, 0.0
    heading = 0.0
    xs, ys = [x], [y]
    step = 5.0  # metres between generated waypoints

    for seg in segments:
        seg_type = seg["type"]

        if seg_type == "straight":
            length = seg["length"]
            n_steps = max(1, int(length / step))
            for _ in range(n_steps):
                x += step * math.cos(heading)
                y += step * math.sin(heading)
                xs.append(x)
                ys.append(y)

        elif seg_type == "corner":
            radius = seg["radius"]
            angle_deg = seg["angle"]
            direction = seg.get("direction", "right")
            angle_rad = math.radians(angle_deg)
            n_steps = max(4, int(radius * angle_rad / step))
            d_angle = angle_rad / n_steps
            sign = -1.0 if direction == "right" else 1.0

            for _ in range(n_steps):
                heading += sign * d_angle
                x += step * math.cos(heading)
                y += step * math.sin(heading)
                xs.append(x)
                ys.append(y)

    gap = math.hypot(xs[-1] - xs[0], ys[-1] - ys[0])
    if gap > 50.0:
        import warnings
        warnings.warn(
            f"Track does not close spatially (gap={gap:.0f}m). "
            "Fix the segment geometry or use pre-computed waypoints."
        )

    return xs, ys


def load_track(config_path: str) -> Track:
    """Load a track from a YAML file.

    The YAML can contain either:
      - ``waypoints``: explicit (x, y) coordinate list
      - ``segments``: list of {type, length/radius/angle/direction} dicts
    """
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    if "waypoints" in cfg:
        default_width = cfg.get("width", 10.0)
        wx = [p["x"] for p in cfg["waypoints"]]
        wy = [p["y"] for p in cfg["waypoints"]]
        widths = [p.get("width", default_width) for p in cfg["waypoints"]]
        return Track(wx, wy, widths)

    elif "segments" in cfg:
        wx, wy = _generate_from_segments(cfg["segments"])
        width = cfg.get("default_width", 10.0)
        return Track(wx, wy, [width] * len(wx))

    else:
        raise ValueError("Track config must contain 'waypoints' or 'segments'")
