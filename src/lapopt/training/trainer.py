"""Training orchestration — builds SB3 models and runs the learning loop."""

from __future__ import annotations

import uuid
from typing import Any

from stable_baselines3 import PPO, SAC
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from lapopt.envs.racing_env import RacingEnv
from lapopt.envs.reward import RewardWeights
from lapopt.physics.dynamics import VehicleParams
from lapopt.track.track import Track
from lapopt.db.schemas import TrainingRun
from lapopt.training.callbacks import TelemetryCallback, CheckpointCallback
from lapopt.training.logger import TrainingLogger, LocalLogger

ALGORITHMS = {
    "PPO": PPO,
    "SAC": SAC,
}


class Trainer:
    """End-to-end training orchestrator.

    Builds the Gym environment, instantiates an SB3 algorithm, attaches
    callbacks for telemetry logging and checkpoints, and runs
    ``model.learn()``.
    """

    def __init__(
        self,
        config: dict[str, Any],
        logger: TrainingLogger | None = None,
    ) -> None:
        self.config = config
        self.run_id = config.get("run_id", str(uuid.uuid4()))
        self.logger = logger or LocalLogger(
            output_dir=config.get("output_dir", "results")
        )

    def _make_env(self, track: Track) -> RacingEnv:
        vp_cfg = self.config.get("vehicle", {})
        rw_cfg = self.config.get("reward_weights", {})
        return RacingEnv(
            track=track,
            vehicle_params=VehicleParams(**vp_cfg) if vp_cfg else None,
            reward_weights=RewardWeights(**rw_cfg) if rw_cfg else None,
            physics_substeps=self.config.get("physics_substeps", 5),
            physics_dt=self.config.get("physics_dt", 0.01),
            max_steps=self.config.get("max_steps", 5000),
        )

    def train(
        self,
        track: Track,
        total_timesteps: int = 100_000,
        n_envs: int = 1,
        checkpoint_dir: str = "checkpoints",
        use_subproc: bool = False,
    ) -> str:
        """Run training and return the model save path."""
        env_fns = [lambda: self._make_env(track) for _ in range(n_envs)]
        vec_cls = SubprocVecEnv if use_subproc else DummyVecEnv
        vec_env = vec_cls(env_fns)

        algo_name = self.config.get("algorithm", "PPO").upper()
        algo_cls = ALGORITHMS.get(algo_name)
        if algo_cls is None:
            raise ValueError(f"Unknown algorithm: {algo_name}. Choose from {list(ALGORITHMS)}")

        hp = self.config.get("hyperparameters", {})
        model = algo_cls("MlpPolicy", vec_env, verbose=1, **hp)

        training_run = TrainingRun(
            run_id=self.run_id,
            algorithm=algo_name,
            hyperparameters=hp,
            car_config=self.config.get("vehicle", {}),
            track_config=self.config.get("track", {}),
            reward_weights=self.config.get("reward_weights", {}),
            total_timesteps=total_timesteps,
        )
        self.logger.log_run_start(training_run)

        callbacks = [
            TelemetryCallback(self.logger, self.run_id, flush_every=500, verbose=1),
            CheckpointCallback(checkpoint_dir, save_every=10_000, verbose=1),
        ]

        try:
            model.learn(total_timesteps=total_timesteps, callback=callbacks)
            self.logger.log_run_end(
                self.run_id, "completed", total_timesteps=total_timesteps,
            )
        except Exception:
            self.logger.log_run_end(self.run_id, "failed")
            raise

        save_path = f"{checkpoint_dir}/{self.run_id}_final"
        model.save(save_path)

        vec_env.close()
        return save_path
