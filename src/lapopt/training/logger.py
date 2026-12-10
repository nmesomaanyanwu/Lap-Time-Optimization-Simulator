"""Training logger abstraction — decouple training from any specific storage backend."""

from __future__ import annotations

import json
import os
from typing import Any, Protocol, runtime_checkable

from lapopt.db.schemas import TrainingRun, TelemetryFrame


@runtime_checkable
class TrainingLogger(Protocol):
    """Interface for training run and telemetry persistence."""

    def log_run_start(self, run: TrainingRun) -> None: ...
    def log_run_end(self, run_id: str, status: str, **kwargs: Any) -> None: ...
    def log_telemetry_batch(self, frames: list[TelemetryFrame]) -> None: ...


class LocalLogger:
    """Writes training metadata and telemetry to local JSON files."""

    def __init__(self, output_dir: str = "results") -> None:
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self._telemetry_count = 0

    def log_run_start(self, run: TrainingRun) -> None:
        path = os.path.join(self.output_dir, f"run_{run.run_id}.json")
        with open(path, "w") as f:
            json.dump(run.model_dump(mode="json"), f, indent=2, default=str)

    def log_run_end(self, run_id: str, status: str, **kwargs: Any) -> None:
        path = os.path.join(self.output_dir, f"run_{run_id}.json")
        if os.path.exists(path):
            with open(path) as f:
                data = json.load(f)
        else:
            data = {"run_id": run_id}
        data["status"] = status
        data.update(kwargs)
        with open(path, "w") as f:
            json.dump(data, f, indent=2, default=str)

    def log_telemetry_batch(self, frames: list[TelemetryFrame]) -> None:
        if not frames:
            return
        self._telemetry_count += len(frames)


class MongoLogger:
    """Persists training data to MongoDB (opt-in)."""

    def __init__(self) -> None:
        from lapopt.db.client import get_database
        from lapopt.db.run_repo import RunRepository
        from lapopt.db.telemetry_repo import TelemetryRepository

        db = get_database()
        self._run_repo = RunRepository(db)
        self._telemetry_repo = TelemetryRepository(db)

    def log_run_start(self, run: TrainingRun) -> None:
        self._run_repo.create_run(run)

    def log_run_end(self, run_id: str, status: str, **kwargs: Any) -> None:
        self._run_repo.update_status(
            run_id,
            status,
            best_lap_time=kwargs.get("best_lap_time"),
            total_timesteps=kwargs.get("total_timesteps"),
        )

    def log_telemetry_batch(self, frames: list[TelemetryFrame]) -> None:
        self._telemetry_repo.insert_batch(frames)
