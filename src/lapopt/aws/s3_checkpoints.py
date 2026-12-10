"""Upload and download model checkpoints to/from S3."""

from __future__ import annotations

import os

import boto3


def _get_bucket() -> str:
    return os.environ.get("S3_BUCKET", "lapopt-checkpoints")


def upload_checkpoint(local_path: str, s3_key: str | None = None) -> str:
    """Upload a local model checkpoint to S3.

    Returns the S3 key used.
    """
    s3 = boto3.client("s3")
    bucket = _get_bucket()
    if s3_key is None:
        s3_key = f"checkpoints/{os.path.basename(local_path)}"
    s3.upload_file(local_path, bucket, s3_key)
    return s3_key


def download_checkpoint(s3_key: str, local_path: str) -> str:
    """Download a model checkpoint from S3 to a local path."""
    s3 = boto3.client("s3")
    bucket = _get_bucket()
    os.makedirs(os.path.dirname(local_path) or ".", exist_ok=True)
    s3.download_file(bucket, s3_key, local_path)
    return local_path
