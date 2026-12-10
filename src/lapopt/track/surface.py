"""Track surface types and grip mapping."""

from __future__ import annotations

from enum import Enum


class SurfaceType(Enum):
    """Track surface types with associated grip multipliers."""

    ASPHALT = 1.0
    KERB = 0.85
    GRAVEL = 0.3
    GRASS = 0.2


class SurfaceMap:
    """Maps lateral offset to a surface type.

    Within track width -> asphalt, on the edge -> kerb, outside -> gravel/grass.
    """

    def __init__(self, kerb_width: float = 1.0, gravel_width: float = 3.0) -> None:
        self.kerb_width = kerb_width
        self.gravel_width = gravel_width

    def get_surface(self, lateral_offset: float, track_width: float) -> SurfaceType:
        """Determine surface type from lateral offset and track width."""
        half_width = track_width / 2.0
        abs_offset = abs(lateral_offset)

        if abs_offset <= half_width:
            return SurfaceType.ASPHALT
        elif abs_offset <= half_width + self.kerb_width:
            return SurfaceType.KERB
        elif abs_offset <= half_width + self.kerb_width + self.gravel_width:
            return SurfaceType.GRAVEL
        else:
            return SurfaceType.GRASS

    def get_grip(self, lateral_offset: float, track_width: float) -> float:
        """Return the grip multiplier for the current position."""
        return self.get_surface(lateral_offset, track_width).value
