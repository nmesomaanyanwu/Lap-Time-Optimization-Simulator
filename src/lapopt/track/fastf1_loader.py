"""Load real circuit layouts from FastF1 telemetry data.

Requires cached FastF1 data or F1 account credentials (F1_USERNAME,
F1_PASSWORD environment variables).
"""

from __future__ import annotations

import os
from typing import Any

import yaml

from lapopt.track.track import Track


def _load_telemetry(
    year: int,
    gp: str,
    session_type: str,
    driver: str | None,
    cache_dir: str | None,
):
    """Load FastF1 telemetry, returning (telemetry_df, lap_row)."""
    import fastf1

    if cache_dir is None:
        cache_dir = os.path.expanduser("~/.cache/fastf1")
    os.makedirs(cache_dir, exist_ok=True)
    fastf1.Cache.enable_cache(cache_dir)

    session = fastf1.get_session(year, gp, session_type)
    session.load()

    if driver:
        lap = session.laps.pick_drivers(driver).pick_fastest()
    else:
        lap = session.laps.pick_fastest()

    tel = lap.get_telemetry()
    if "X" not in tel.columns or "Y" not in tel.columns:
        raise ValueError("Telemetry does not contain position data (X, Y)")

    return tel, lap


def load_track_from_fastf1(
    year: int,
    gp: str,
    session_type: str = "R",
    driver: str | None = None,
    cache_dir: str | None = None,
    downsample: int = 2,
    width: float = 12.0,
    expected_length_m: float | None = None,
) -> tuple[Track, dict[str, Any]]:
    """Build a Track from FastF1 telemetry X/Y positions.

    Parameters
    ----------
    expected_length_m : float or None
        Real circuit length in metres. If provided, coordinates are scaled
        so the spline length matches. FastF1 uses an internal coordinate
        system that is roughly 10x real metres.

    Returns (Track, metadata dict).
    """
    tel, lap = _load_telemetry(year, gp, session_type, driver, cache_dir)

    x_raw = tel["X"].values.astype(float)
    y_raw = tel["Y"].values.astype(float)
    speeds = tel["Speed"].values.astype(float)

    wx = x_raw[::downsample].tolist()
    wy = y_raw[::downsample].tolist()

    if expected_length_m is not None:
        raw_track = Track(wx, wy, [width] * len(wx))
        scale = expected_length_m / raw_track.total_length
        wx = [x * scale for x in wx]
        wy = [y * scale for y in wy]

    track = Track(wx, wy, [width] * len(wx))

    metadata = {
        "year": year,
        "gp": gp,
        "session": session_type,
        "driver": str(lap["Driver"]),
        "lap_time": str(lap["LapTime"]),
        "n_raw_points": len(x_raw),
        "n_track_points": len(wx),
        "speed_range_kmh": [float(speeds.min()), float(speeds.max())],
        "track_length_m": track.total_length,
    }

    return track, metadata


def save_fastf1_track_yaml(
    year: int,
    gp: str,
    output_path: str,
    session_type: str = "R",
    driver: str | None = None,
    cache_dir: str | None = None,
    downsample: int = 2,
    width: float = 12.0,
    expected_length_m: float | None = None,
) -> dict[str, Any]:
    """Load a track from FastF1 and save it as a YAML waypoint file."""
    track, metadata = load_track_from_fastf1(
        year, gp, session_type, driver, cache_dir,
        downsample, width, expected_length_m,
    )

    n = track.n_waypoints
    waypoints = []
    for i in range(n):
        t = i / n
        x, y = track.evaluate(t)
        waypoints.append({"x": round(x, 1), "y": round(y, 1)})

    config = {
        "name": f"{gp} {year} (FastF1)",
        "width": width,
        "source": f"FastF1 {year} {gp} {session_type} - {metadata['driver']}",
        "waypoints": waypoints,
    }

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w") as f:
        yaml.dump(config, f, default_flow_style=False)

    return metadata
