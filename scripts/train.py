#!/usr/bin/env python3
"""Train an RL policy on a track.

Usage:
    python scripts/train.py --algo PPO --track configs/tracks/simple_oval.yaml --timesteps 100000
    python scripts/train.py --algo SAC --track configs/tracks/technical.yaml --timesteps 50000 --mongo
"""

from __future__ import annotations

import argparse

from lapopt.track.loader import load_track
from lapopt.training.trainer import Trainer
from lapopt.training.logger import LocalLogger, MongoLogger


def main():
    parser = argparse.ArgumentParser(description="Train RL racing policy")
    parser.add_argument("--algo", default="PPO", choices=["PPO", "SAC"])
    parser.add_argument("--track", default="configs/tracks/simple_oval.yaml")
    parser.add_argument("--timesteps", type=int, default=100_000)
    parser.add_argument("--n-envs", type=int, default=1)
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--mongo", action="store_true", help="Log to MongoDB instead of local JSON")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    track = load_track(args.track)
    print(f"Track: {args.track} ({track.total_length:.0f}m)")
    print(f"Algorithm: {args.algo}, Timesteps: {args.timesteps}")

    logger = MongoLogger() if args.mongo else LocalLogger(output_dir=args.output_dir)

    config = {
        "algorithm": args.algo,
        "hyperparameters": {
            "learning_rate": args.lr,
            "batch_size": args.batch_size,
        },
        "output_dir": args.output_dir,
    }

    trainer = Trainer(config=config, logger=logger)
    save_path = trainer.train(
        track=track,
        total_timesteps=args.timesteps,
        n_envs=args.n_envs,
        checkpoint_dir=args.checkpoint_dir,
    )
    print(f"\nModel saved to: {save_path}")


if __name__ == "__main__":
    main()
