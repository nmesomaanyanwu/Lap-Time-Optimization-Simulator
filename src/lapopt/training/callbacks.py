"""Custom Stable-Baselines3 callbacks for telemetry logging and checkpoints."""

from __future__ import annotations

import os
from typing import Any

from stable_baselines3.common.callbacks import BaseCallback

from lapopt.db.schemas import TelemetryFrame
from lapopt.training.logger import TrainingLogger


class TelemetryCallback(BaseCallback):
    """Logs simulation telemetry via a TrainingLogger during training."""

    def __init__(
        self,
        logger: TrainingLogger,
        run_id: str,
        flush_every: int = 500,
        verbose: int = 0,
    ) -> None:
        super().__init__(verbose)
        self._logger = logger
        self.run_id = run_id
        self.flush_every = flush_every
        self._buffer: list[TelemetryFrame] = []

    def _on_step(self) -> bool:
        infos: list[dict[str, Any]] = self.locals.get("infos", [])
        actions = self.locals.get("actions", [])
        rewards = self.locals.get("rewards", [])

        for i, info in enumerate(infos):
            action = actions[i] if i < len(actions) else [0, 0, 0]
            reward = float(rewards[i]) if i < len(rewards) else 0.0

            accel_val = float(action[1]) if len(action) > 1 else 0.0
            frame = TelemetryFrame(
                run_id=self.run_id,
                step=self.num_timesteps,
                timestamp=info.get("sim_time", 0.0),
                position=info.get("position", {"x": 0.0, "y": 0.0}),
                speed=info.get("speed", 0.0),
                heading=info.get("heading", 0.0),
                steering=float(action[0]),
                throttle=max(0.0, accel_val),
                brake=max(0.0, -accel_val),
                lateral_offset=info.get("lateral_offset", 0.0),
                tire_slip=info.get("slip_angle", 0.0),
                reward=reward,
            )
            self._buffer.append(frame)

        if len(self._buffer) >= self.flush_every:
            self._flush()

        return True

    def _flush(self) -> None:
        if self._buffer:
            self._logger.log_telemetry_batch(self._buffer)
            if self.verbose:
                print(f"[TelemetryCallback] Flushed {len(self._buffer)} frames")
            self._buffer.clear()

    def _on_training_end(self) -> None:
        self._flush()


class CheckpointCallback(BaseCallback):
    """Saves model checkpoints to disk at regular intervals."""

    def __init__(
        self,
        save_dir: str,
        save_every: int = 10000,
        verbose: int = 0,
    ) -> None:
        super().__init__(verbose)
        self.save_dir = save_dir
        self.save_every = save_every
        os.makedirs(save_dir, exist_ok=True)

    def _on_step(self) -> bool:
        if self.num_timesteps % self.save_every == 0:
            path = os.path.join(self.save_dir, f"model_{self.num_timesteps}")
            self.model.save(path)
            if self.verbose:
                print(f"[CheckpointCallback] Saved {path}")
        return True
