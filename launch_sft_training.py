import argparse
import hashlib
import json
from pathlib import Path

import boto3
from botocore.exceptions import ClientError
from sagemaker.core.helper.session_helper import Session, get_execution_role
from sagemaker.core.resources import ModelPackageGroup
from sagemaker.ai_registry.dataset import DataSet
from sagemaker.ai_registry.dataset_utils import CustomizationTechnique
from sagemaker.train.common import TrainingType
from sagemaker.train.sft_trainer import SFTTrainer


def parse_args():
    parser = argparse.ArgumentParser(
        description="Upload price data and launch SageMaker Llama 3.2 SFT"
    )
    parser.add_argument(
        "--model-id",
        default="meta-textgeneration-llama-3-2-3b-instruct",
    )
    parser.add_argument("--dataset-prefix", default="llama32-price-sft")
    parser.add_argument("--local-data", default="price-sft-data")
    parser.add_argument("--global-batch-size", type=int, default=32)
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
    parser.add_argument("--merge-weights", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dataset-max-len", type=int, default=512)
    parser.add_argument("--base-job-name", default="llama32-3b-price-sft")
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
    candidate = f"{model_id}-price-sft-mpg"
    if len(candidate) <= 63:
        return candidate

    digest = hashlib.sha1(model_id.encode()).hexdigest()[:6]
    suffix = "-price-sft-mpg"
    keep = 63 - len(suffix) - len(digest) - 1
    return f"{model_id[:keep].rstrip('-')}-{digest}{suffix}"


def main():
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
    for split_name in ("train", "validation", "test"):
        local_file = local_data / split_name / "dataset.jsonl"
        if not local_file.is_file():
            raise FileNotFoundError(
                f"Missing {local_file}. Run prepare_sft_dataset.py first."
            )

    s3 = boto3.client("s3", region_name=region)
    s3_paths = {}
    for split_name in ("train", "validation", "test"):
        key = (
            f"{args.dataset_prefix}/{split_name}/dataset.jsonl"
        )
        local_file = local_data / split_name / "dataset.jsonl"
        s3.upload_file(str(local_file), bucket, key)
        s3_paths[split_name] = f"s3://{bucket}/{key}"
        print(f"Uploaded {split_name}: {s3_paths[split_name]}")

    training_dataset = DataSet.create(
        name=f"{args.dataset_prefix}-train",
        source=s3_paths["train"],
        customization_technique=CustomizationTechnique.SFT,
        wait=True,
        role=role_arn,
    )
    validation_dataset = DataSet.create(
        name=f"{args.dataset_prefix}-validation",
        source=s3_paths["validation"],
        customization_technique=CustomizationTechnique.SFT,
        wait=True,
        role=role_arn,
    )
    DataSet.create(
        name=f"{args.dataset_prefix}-test",
        source=s3_paths["test"],
        wait=True,
        role=role_arn,
    )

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

    trainer = SFTTrainer(
        model=args.model_id,
        training_type=TrainingType.LORA,
        model_package_group=mpg,
        training_dataset=training_dataset,
        validation_dataset=validation_dataset,
        s3_output_path=output_path,
        sagemaker_session=session,
        role=role_arn,
        accept_eula=True,
        base_job_name=args.base_job_name,
        mlflow_experiment_name=f"{args.dataset_prefix}-experiments",
    )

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
    trainer.hyperparameters.merge_weights = args.merge_weights

    print("\nHyperparameters:")
    for key, value in trainer.hyperparameters.to_dict().items():
        print(f"  {key}: {value}")

    training_job = trainer.train(wait=False)
    job_name = training_job.training_job_name

    run = {
        "region": region,
        "bucket": bucket,
        "model_id": args.model_id,
        "model_package_group": mpg,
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
