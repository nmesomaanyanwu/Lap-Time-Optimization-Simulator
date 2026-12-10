"""Tests for the decoupled training pipeline (no MongoDB required)."""

from __future__ import annotations

import json
import os
import shutil
import tempfile

import pytest

from lapopt.track.loader import load_track
from lapopt.training.logger import LocalLogger, TrainingLogger
from lapopt.training.trainer import Trainer


OVAL_CONFIG = os.path.join(
    os.path.dirname(__file__), "..", "..", "configs", "tracks", "simple_oval.yaml"
)


@pytest.fixture
def tmp_dir():
    d = tempfile.mkdtemp()
    yield d
    shutil.rmtree(d, ignore_errors=True)


class TestLocalLogger:
    def test_implements_protocol(self):
        assert isinstance(LocalLogger(), TrainingLogger)

    def test_log_run_creates_json(self, tmp_dir):
        from lapopt.db.schemas import TrainingRun

        logger = LocalLogger(output_dir=tmp_dir)
        run = TrainingRun(
            run_id="test-123",
            algorithm="PPO",
            hyperparameters={"lr": 3e-4},
            car_config={},
            track_config={},
            reward_weights={},
            total_timesteps=100,
        )
        logger.log_run_start(run)

        path = os.path.join(tmp_dir, "run_test-123.json")
        assert os.path.exists(path)
        with open(path) as f:
            data = json.load(f)
        assert data["run_id"] == "test-123"
        assert data["algorithm"] == "PPO"

    def test_log_run_end_updates(self, tmp_dir):
        from lapopt.db.schemas import TrainingRun

        logger = LocalLogger(output_dir=tmp_dir)
        run = TrainingRun(
            run_id="test-456",
            algorithm="SAC",
            hyperparameters={},
            car_config={},
            track_config={},
            reward_weights={},
            total_timesteps=0,
        )
        logger.log_run_start(run)
        logger.log_run_end("test-456", "completed", total_timesteps=5000)

        path = os.path.join(tmp_dir, "run_test-456.json")
        with open(path) as f:
            data = json.load(f)
        assert data["status"] == "completed"
        assert data["total_timesteps"] == 5000


class TestTrainerNoDB:
    @pytest.mark.skipif(
        not os.path.exists(OVAL_CONFIG),
        reason="simple_oval.yaml not found",
    )
    def test_ppo_smoke(self, tmp_dir):
        track = load_track(OVAL_CONFIG)
        logger = LocalLogger(output_dir=tmp_dir)
        checkpoint_dir = os.path.join(tmp_dir, "ckpt")

        config = {
            "algorithm": "PPO",
            "hyperparameters": {"learning_rate": 3e-4, "n_steps": 64},
            "max_steps": 200,
        }
        trainer = Trainer(config=config, logger=logger)
        save_path = trainer.train(
            track=track,
            total_timesteps=64,
            checkpoint_dir=checkpoint_dir,
        )

        assert os.path.exists(save_path + ".zip")
        run_files = [f for f in os.listdir(tmp_dir) if f.startswith("run_")]
        assert len(run_files) == 1

    @pytest.mark.skipif(
        not os.path.exists(OVAL_CONFIG),
        reason="simple_oval.yaml not found",
    )
    def test_sac_smoke(self, tmp_dir):
        track = load_track(OVAL_CONFIG)
        logger = LocalLogger(output_dir=tmp_dir)
        checkpoint_dir = os.path.join(tmp_dir, "ckpt")

        config = {
            "algorithm": "SAC",
            "hyperparameters": {"learning_rate": 3e-4, "batch_size": 32},
            "max_steps": 200,
        }
        trainer = Trainer(config=config, logger=logger)
        save_path = trainer.train(
            track=track,
            total_timesteps=64,
            checkpoint_dir=checkpoint_dir,
        )

        assert os.path.exists(save_path + ".zip")
