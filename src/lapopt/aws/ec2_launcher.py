"""Launch and manage EC2 instances for training."""

from __future__ import annotations

import os
from typing import Any

import boto3


def launch_training_instance(
    config_s3_key: str,
    instance_type: str = "g4dn.xlarge",
    ami_id: str | None = None,
    key_name: str | None = None,
) -> dict[str, Any]:
    """Launch an EC2 instance configured to run a training job.

    The instance runs user-data that pulls the Docker image, sets environment
    variables (including MONGO_URI), and starts training with the given config.

    Parameters
    ----------
    config_s3_key : str
        S3 key for the training config YAML.
    instance_type : str
        EC2 instance type (GPU recommended for faster training).
    ami_id : str, optional
        AMI ID. Defaults to the ``EC2_AMI_ID`` environment variable.
    key_name : str, optional
        SSH key pair name for access.

    Returns
    -------
    dict
        Instance metadata including ``instance_id``.
    """
    ec2 = boto3.client("ec2")
    ami = ami_id or os.environ.get("EC2_AMI_ID", "ami-0abcdef1234567890")
    bucket = os.environ.get("S3_BUCKET", "lapopt-checkpoints")
    mongo_uri = os.environ.get("MONGO_URI", "mongodb://localhost:27017")

    user_data = f"""#!/bin/bash
set -e
export MONGO_URI="{mongo_uri}"
export S3_BUCKET="{bucket}"
aws s3 cp s3://{bucket}/{config_s3_key} /tmp/config.yaml
docker pull lapopt:latest
docker run --gpus all \\
    -e MONGO_URI="$MONGO_URI" \\
    -e S3_BUCKET="$S3_BUCKET" \\
    lapopt:latest --config /tmp/config.yaml
"""

    params: dict[str, Any] = {
        "ImageId": ami,
        "InstanceType": instance_type,
        "MinCount": 1,
        "MaxCount": 1,
        "UserData": user_data,
        "IamInstanceProfile": {"Name": os.environ.get("EC2_IAM_ROLE", "lapopt-training")},
    }
    if key_name:
        params["KeyName"] = key_name

    response = ec2.run_instances(**params)
    instance = response["Instances"][0]
    return {
        "instance_id": instance["InstanceId"],
        "instance_type": instance_type,
        "state": instance["State"]["Name"],
    }


def terminate_instance(instance_id: str) -> None:
    """Terminate an EC2 instance."""
    ec2 = boto3.client("ec2")
    ec2.terminate_instances(InstanceIds=[instance_id])
