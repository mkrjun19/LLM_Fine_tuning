"""Upload price data and launch SageMaker LoRA SFT.

This script:
1. Uploads the prepared train, validation, and test JSONL files to S3.
2. Registers or reuses SageMaker AI Registry dataset resources.
3. Creates or reuses a model-package group.
4. Applies LoRA and training hyperparameters.
5. Launches a serverless or serverful SageMaker training job without waiting for completion.

Run 01_prepare_sft_dataset.py before this script.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import boto3
from botocore.exceptions import ClientError
from sagemaker.core.helper.session_helper import Session, get_execution_role
from sagemaker.core.resources import ModelPackageGroup
from sagemaker.ai_registry.dataset import DataSet
from sagemaker.ai_registry.dataset_utils import CustomizationTechnique
from sagemaker.train.common import TrainingType
from sagemaker.train.sft_trainer import SFTTrainer
from sagemaker.core.training.configs import TrainingJobCompute


def parse_args():
    # These values mirror the notebook defaults and can be overridden for experiments.
    parser = argparse.ArgumentParser(
        description="Upload price data and launch SageMaker Llama 3.2 SFT"
    )
    parser.add_argument(
        "--model-id",
        default="meta-textgeneration-llama-3-2-3b-instruct",
    )
    parser.add_argument("--dataset-prefix", default="llama32-price-sft")
    parser.add_argument("--local-data", default="price-sft-data")
    parser.add_argument("--global-batch-size", type=int, default=64)
    parser.add_argument("--max-epochs", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=0.0001)
    parser.add_argument("--lr-scheduler", choices=["cosine", "constant"], default="cosine")
    parser.add_argument("--warmup-ratio", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=0.001)
    parser.add_argument("--gradient-clipping", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--gradient-clipping-threshold", type=float, default=0.3)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--lora-dropout", type=float, default=0.1)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataset-max-len", type=int, default=512)
    parser.add_argument("--base-job-name", default="llama32-3b-price-sft")
    parser.add_argument(
        "--execution-mode",
        choices=["serverful", "serverless"],
        default="serverful",
        help="Serverful uses a SageMaker Training Job instance; serverless uses no instance selection.",
    )
    parser.add_argument(
        "--instance-type",
        default="ml.g5.2xlarge",
        help="SageMaker Training Job instance type used in serverful mode.",
    )
    parser.add_argument("--instance-count", type=int, default=1)
    parser.add_argument("--volume-size-gb", type=int, default=100)
    parser.add_argument(
        "--managed-spot",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable managed spot training for serverful SageMaker Training Jobs.",
    )
    parser.add_argument(
        "--recipe-name",
        help="Optional serverful SageMaker Hub recipe name.",
    )
    parser.add_argument(
        "--hf-token-env",
        default="HF_TOKEN",
        help="Environment variable containing a Hugging Face access token for gated serverful models.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate serverful configuration without launching the training job.",
    )
    parser.add_argument(
        "--role-arn",
        help="Execution role ARN. Not required in SageMaker Studio.",
    )
    parser.add_argument(
        "--config-output",
        default="sagemaker_sft_run.json",
        help="Where to save the job and model-package details.",
    )
    return parser.parse_args()


def model_package_group_name(model_id):
    # SageMaker model-package names have a 63-character limit; preserve a readable
    # base name and append a short deterministic hash only when truncation is required.
    candidate = f"{model_id}-price-sft-mpg"
    if len(candidate) <= 63:
        return candidate

    digest = hashlib.sha1(model_id.encode()).hexdigest()[:6]
    suffix = "-price-sft-mpg"
    keep = 63 - len(suffix) - len(digest) - 1
    return f"{model_id[:keep].rstrip('-')}-{digest}{suffix}"


def main():
    # Resolve Studio/local credentials and SageMaker execution role once.
    args = parse_args()
    session = Session()
    region = session.boto_region_name
    bucket = session.default_bucket()

    try:
        role_arn = args.role_arn or get_execution_role()
    except ValueError as error:
        raise SystemExit(
            "Not running in SageMaker Studio. Pass --role-arn or set "
            "ROLE_ARN."
        ) from error

    local_data = Path(args.local_data)
    # Verify all three local split files before creating or changing AWS resources.
    for split_name in ("train", "validation", "test"):
        local_file = local_data / split_name / "dataset.jsonl"
        if not local_file.is_file():
            raise FileNotFoundError(
                f"Missing {local_file}. Run 01_prepare_sft_dataset.py first."
            )

    s3 = boto3.client("s3", region_name=region)
    # Upload all splits even when already registered because S3 object contents may change.
    s3_paths = {}
    for split_name in ("train", "validation", "test"):
        key = (
            f"{args.dataset_prefix}/{split_name}/dataset.jsonl"
        )
        local_file = local_data / split_name / "dataset.jsonl"
        s3.upload_file(str(local_file), bucket, key)
        s3_paths[split_name] = f"s3://{bucket}/{key}"
        print(f"Uploaded {split_name}: {s3_paths[split_name]}")

    def get_or_create_dataset(name, source, technique=None):
        # Dataset names are versioned resources; reuse an existing name instead of failing
        # if this script is rerun with the same dataset prefix.
        try:
            dataset = DataSet.get(name=name)
            print(f"Dataset exists: {name}")
            return dataset
        except Exception:
            kwargs = {
                "name": name,
                "source": source,
                "wait": True,
                "role": role_arn,
            }
            if technique is not None:
                kwargs["customization_technique"] = technique
            dataset = DataSet.create(**kwargs)
            print(f"Registered dataset: {name}")
            return dataset

    training_dataset = get_or_create_dataset(
        f"{args.dataset_prefix}-train",
        s3_paths["train"],
        CustomizationTechnique.SFT,
    )
    validation_dataset = get_or_create_dataset(
        f"{args.dataset_prefix}-validation",
        s3_paths["validation"],
        CustomizationTechnique.SFT,
    )
    get_or_create_dataset(
        f"{args.dataset_prefix}-test",
        s3_paths["test"],
    )

    # Model-package groups are containers for versioned trained models.
    mpg = model_package_group_name(args.model_id)
    try:
        ModelPackageGroup.get(model_package_group_name=mpg)
        print(f"Model package group exists: {mpg}")
    except ClientError:
        ModelPackageGroup.create(
            model_package_group_name=mpg,
            model_package_group_description=(
                "Llama 3.2 3B price prediction LoRA tuning"
            ),
        )
        print(f"Created model package group: {mpg}")

    default_prefix = session.default_bucket_prefix
    output_path = (
        f"s3://{bucket}/{default_prefix}/{args.model_id}-price-sft"
        if default_prefix
        else f"s3://{bucket}/{args.model_id}-price-sft"
    )

    # Serverful mode bypasses the serverless model-customization quota, while
    # serverless mode deliberately has no instance selection.
    compute = None
    training_environment = None
    if args.execution_mode == "serverful":
        compute = TrainingJobCompute(
            instance_type=args.instance_type,
            instance_count=args.instance_count,
            volume_size_in_gb=args.volume_size_gb,
            enable_managed_spot_training=args.managed_spot,
        )
        hf_token = (
            os.environ.get(args.hf_token_env)
            or os.environ.get("HF_TOKEN")
            or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        )
        if not hf_token:
            raise SystemExit(
                "Serverful training of Llama 3.2 3B is gated on Hugging Face. "
                "Set HF_TOKEN to a Hugging Face token after accepting the model "
                "license at https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct. "
                "No training job is launched without this credential."
            )
        # Pass the token only to the SageMaker training container environment.
        # It is not written to sagemaker_sft_run.json or printed in logs.
        training_environment = {
            "HF_TOKEN": hf_token,
            "HUGGING_FACE_HUB_TOKEN": hf_token,
        }
        print(
            f"\nServerful mode: {args.instance_type} "
            f"x {args.instance_count}"
        )
        if args.recipe_name:
            print(f"Recipe: {args.recipe_name}")

    trainer = SFTTrainer(
        model=args.model_id,
        training_type=TrainingType.LORA,
        model_package_group=mpg,
        training_dataset=(
            s3_paths["train"] if args.execution_mode == "serverful"
            else training_dataset
        ),
        validation_dataset=(
            s3_paths["validation"] if args.execution_mode == "serverful"
            else validation_dataset
        ),
        s3_output_path=output_path,
        sagemaker_session=session,
        role=role_arn,
        accept_eula=True,
        base_job_name=args.base_job_name,
        compute=compute,
        recipe_name=args.recipe_name,
        environment=training_environment,
    )

    # The hyperparameter block is intentionally explicit for reproducibility and auditing.
    trainer.hyperparameters.global_batch_size = args.global_batch_size
    trainer.hyperparameters.max_epochs = args.max_epochs
    trainer.hyperparameters.learning_rate = args.learning_rate
    trainer.hyperparameters.lr_scheduler = args.lr_scheduler
    trainer.hyperparameters.lr_warmup_steps_ratio = args.warmup_ratio
    trainer.hyperparameters.weight_decay = args.weight_decay
    trainer.hyperparameters.gradient_clipping = args.gradient_clipping
    trainer.hyperparameters.gradient_clipping_threshold = args.gradient_clipping_threshold
    trainer.hyperparameters.lora_rank = args.lora_rank
    trainer.hyperparameters.lora_alpha = args.lora_alpha
    trainer.hyperparameters.lora_dropout = args.lora_dropout
    trainer.hyperparameters.dataset_max_len = args.dataset_max_len
    trainer.hyperparameters.logging_steps = args.logging_steps
    trainer.hyperparameters.seed = args.seed

    print("\nHyperparameters:")
    for key, value in trainer.hyperparameters.to_dict().items():
        print(f"  {key}: {value}")

    if args.dry_run:
        trainer.train(wait=False, dry_run=True)
        print("\nDRY RUN PASSED: No serverful training job was launched.")
        return

    # Launch asynchronously so Studio or the terminal can close while training runs.
    training_job = trainer.train(wait=False)
    if training_job is None:
        raise SystemExit(
            "SageMaker did not return a training job object. "
            "Run --dry-run first and check SageMaker console/CloudWatch."
        )
    job_name = training_job.training_job_name

    run = {
        "region": region,
        "bucket": bucket,
        "model_id": args.model_id,
        "model_package_group": mpg,
        "execution_mode": args.execution_mode,
        "instance_type": args.instance_type if args.execution_mode == "serverful" else None,
        "instance_count": args.instance_count if args.execution_mode == "serverful" else None,
        "recipe_name": args.recipe_name,
        "training_job_name": job_name,
        "output_path": output_path,
        "s3_paths": s3_paths,
        "hyperparameters": trainer.hyperparameters.to_dict(),
    }
    Path(args.config_output).write_text(
        json.dumps(run, indent=2),
        encoding="utf-8",
    )

    print(f"\nLAUNCHED: {job_name}")
    print(f"Run config: {args.config_output}")


if __name__ == "__main__":
    main()
