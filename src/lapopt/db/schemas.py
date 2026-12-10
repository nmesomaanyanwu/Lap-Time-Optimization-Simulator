"""Pydantic models for MongoDB documents.

Fields like ``hyperparameters``, ``metadata``, and ``extras`` use ``dict``
intentionally so that different algorithms and experiments can store different
parameter sets without schema migrations --- leveraging MongoDB's flexible
document model.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class TrainingRun(BaseModel):
    """One complete training experiment."""

    run_id: str
    created_at: datetime = Field(default_factory=_utcnow)
    algorithm: str                     # "PPO", "SAC", etc.
    hyperparameters: dict[str, Any]    # variable schema per algorithm
    car_config: dict[str, Any]
    track_config: dict[str, Any]
    reward_weights: dict[str, float]
    status: str = "running"            # running | completed | failed
    total_timesteps: int = 0
    best_lap_time: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class TelemetryFrame(BaseModel):
    """A single simulation snapshot recorded during training."""

    run_id: str
    step: int
    timestamp: float                   # simulation time (seconds)
    position: dict[str, float]         # {x, y}
    speed: float
    heading: float
    steering: float
    throttle: float
    brake: float
    lateral_offset: float
    tire_slip: float
    reward: float
    sector: int = 0
    extras: dict[str, Any] = Field(default_factory=dict)


class SessionData(BaseModel):
    """Flexible session data for ad-hoc experiment information."""

    run_id: str
    session_type: str
    data: dict[str, Any]
