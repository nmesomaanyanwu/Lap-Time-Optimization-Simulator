"""CRUD operations for training run documents in MongoDB."""

from __future__ import annotations

from typing import Any

from pymongo.database import Database

from lapopt.db.schemas import TrainingRun


class RunRepository:
    """Manages the ``training_runs`` collection."""

    COLLECTION = "training_runs"

    def __init__(self, db: Database) -> None:
        self.collection = db[self.COLLECTION]
        self._ensure_indexes()

    def _ensure_indexes(self) -> None:
        self.collection.create_index("run_id", unique=True)
        self.collection.create_index([("algorithm", 1), ("best_lap_time", 1)])

    def create_run(self, run: TrainingRun) -> str:
        """Insert a new training run document. Returns the run_id."""
        self.collection.insert_one(run.model_dump())
        return run.run_id

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        """Fetch a single run by its ID."""
        return self.collection.find_one({"run_id": run_id}, {"_id": 0})

    def update_status(
        self,
        run_id: str,
        status: str,
        best_lap_time: float | None = None,
        total_timesteps: int | None = None,
    ) -> None:
        """Update run status and optional metrics."""
        update: dict[str, Any] = {"$set": {"status": status}}
        if best_lap_time is not None:
            update["$set"]["best_lap_time"] = best_lap_time
        if total_timesteps is not None:
            update["$set"]["total_timesteps"] = total_timesteps
        self.collection.update_one({"run_id": run_id}, update)

    def list_runs(
        self,
        algorithm: str | None = None,
        status: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Query training runs with optional filters."""
        query: dict[str, Any] = {}
        if algorithm:
            query["algorithm"] = algorithm
        if status:
            query["status"] = status
        cursor = (
            self.collection.find(query, {"_id": 0})
            .sort("created_at", -1)
            .limit(limit)
        )
        return list(cursor)

    def delete_run(self, run_id: str) -> None:
        """Remove a training run document."""
        self.collection.delete_one({"run_id": run_id})
