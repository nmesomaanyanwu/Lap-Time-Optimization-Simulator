"""High-volume telemetry persistence with bulk inserts."""

from __future__ import annotations

from typing import Any

from pymongo import InsertOne
from pymongo.database import Database

from lapopt.db.schemas import TelemetryFrame


class TelemetryRepository:
    """Manages the ``telemetry`` collection for simulation frame data."""

    COLLECTION = "telemetry"

    def __init__(self, db: Database) -> None:
        self.collection = db[self.COLLECTION]
        self._ensure_indexes()

    def _ensure_indexes(self) -> None:
        self.collection.create_index([("run_id", 1), ("step", 1)])
        self.collection.create_index("run_id")

    def insert_batch(self, frames: list[TelemetryFrame]) -> int:
        """Bulk-insert telemetry frames. Returns number of documents inserted.

        Uses ``ordered=False`` so that individual insert failures do not block
        the rest of the batch.
        """
        if not frames:
            return 0
        ops = [InsertOne(f.model_dump()) for f in frames]
        result = self.collection.bulk_write(ops, ordered=False)
        return result.inserted_count

    def get_frames(
        self,
        run_id: str,
        step_min: int | None = None,
        step_max: int | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve telemetry frames for a run, optionally within a step range."""
        query: dict[str, Any] = {"run_id": run_id}
        if step_min is not None or step_max is not None:
            step_filter: dict[str, int] = {}
            if step_min is not None:
                step_filter["$gte"] = step_min
            if step_max is not None:
                step_filter["$lte"] = step_max
            query["step"] = step_filter
        return list(self.collection.find(query, {"_id": 0}).sort("step", 1))

    def get_lap_summary(self, run_id: str) -> dict[str, Any]:
        """Aggregate summary statistics for a training run's telemetry."""
        pipeline = [
            {"$match": {"run_id": run_id}},
            {
                "$group": {
                    "_id": "$run_id",
                    "total_frames": {"$sum": 1},
                    "max_speed": {"$max": "$speed"},
                    "avg_speed": {"$avg": "$speed"},
                    "total_reward": {"$sum": "$reward"},
                    "max_step": {"$max": "$step"},
                    "final_time": {"$max": "$timestamp"},
                }
            },
        ]
        results = list(self.collection.aggregate(pipeline))
        if results:
            summary = results[0]
            summary.pop("_id", None)
            return summary
        return {}

    def delete_run_telemetry(self, run_id: str) -> int:
        """Delete all telemetry for a given run. Returns count deleted."""
        result = self.collection.delete_many({"run_id": run_id})
        return result.deleted_count
