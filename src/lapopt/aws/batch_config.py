"""AWS Batch job definitions for parallel hyperparameter sweeps."""

from __future__ import annotations

import os
from typing import Any

import boto3


def submit_training_job(
    config_s3_key: str,
    job_name: str = "lapopt-train",
    job_queue: str | None = None,
    job_definition: str | None = None,
) -> dict[str, Any]:
    """Submit an AWS Batch job for a single training run.

    Parameters
    ----------
    config_s3_key : str
        S3 key for the training config YAML.
    job_name : str
        Name for the Batch job.
    job_queue : str, optional
        Batch job queue ARN. Defaults to ``BATCH_JOB_QUEUE`` env var.
    job_definition : str, optional
        Batch job definition ARN. Defaults to ``BATCH_JOB_DEFINITION`` env var.
    """
    batch = boto3.client("batch")
    bucket = os.environ.get("S3_BUCKET", "lapopt-checkpoints")

    response = batch.submit_job(
        jobName=job_name,
        jobQueue=job_queue or os.environ["BATCH_JOB_QUEUE"],
        jobDefinition=job_definition or os.environ["BATCH_JOB_DEFINITION"],
        containerOverrides={
            "environment": [
                {"name": "MONGO_URI", "value": os.environ.get("MONGO_URI", "")},
                {"name": "S3_BUCKET", "value": bucket},
                {"name": "CONFIG_S3_KEY", "value": config_s3_key},
            ],
        },
    )

    return {
        "job_id": response["jobId"],
        "job_name": response["jobName"],
    }


def submit_sweep(
    config_s3_keys: list[str],
    job_name_prefix: str = "lapopt-sweep",
    job_queue: str | None = None,
    job_definition: str | None = None,
) -> list[dict[str, Any]]:
    """Submit multiple Batch jobs for a hyperparameter sweep."""
    results = []
    for i, key in enumerate(config_s3_keys):
        result = submit_training_job(
            config_s3_key=key,
            job_name=f"{job_name_prefix}-{i}",
            job_queue=job_queue,
            job_definition=job_definition,
        )
        results.append(result)
    return results
