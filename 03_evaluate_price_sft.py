"""Evaluate the fine-tuned price model with SageMaker managed custom scoring.

This script requires a managed MLflow tracking server and a Lambda execution role.
For a quota-free local alternative, use 04c_ab_compare_price.py.
"""
import argparse
import pathlib
import time

import boto3
from sagemaker.ai_registry.air_constants import REWARD_FUNCTION
from sagemaker.ai_registry.dataset import DataSet
from sagemaker.ai_registry.evaluator import Evaluator
from sagemaker.train.evaluate import CustomScorerEvaluator

import price_sft_config as config


def parse_args():
    # Keep evaluation mode explicit so managed-evaluation prerequisites are validated early.
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--score-only",
        action="store_true",
        help="Do not require a managed MLflow evaluation server.",
    )
    return parser.parse_args()


args = parse_args()

if args.score_only:
    raise SystemExit(
        "Score-only mode is not managed evaluation. "
        "Run 04c_ab_compare_price.py instead."
    )

if not config.MLFLOW_TRACKING_SERVER_ARN:
    raise SystemExit(
        "Set MLFLOW_TRACKING_SERVER_ARN for managed evaluation."
    )
if not config.LAMBDA_ROLE_ARN:
    raise SystemExit(
        "Set LAMBDA_ROLE_ARN to register the custom reward function."
    )

session = config.SESSION
sm = boto3.client("sagemaker", region_name=config.AWS_REGION)

# Read the latest package so evaluation always targets the most recent price training run.
mpg = config.model_package_group_name()
packages = sm.list_model_packages(
    ModelPackageGroupName=mpg,
    SortBy="CreationTime",
    SortOrder="Descending",
    MaxResults=1,
)
if not packages["ModelPackageSummaryList"]:
    raise SystemExit(
        "No price model package found. Run 02_launch_sft_training.py first."
    )

model_package_arn = packages["ModelPackageSummaryList"][0]["ModelPackageArn"]
print(f"Fine-tuned model: {model_package_arn}")

try:
    # Reusing the registered scorer makes repeated evaluations idempotent.
    scorer = Evaluator.get(name="llama32-price-scorer")
    print("Reusing registered price scorer")
except Exception:
    if not config.LAMBDA_ROLE_ARN:
        raise SystemExit(
            "Set LAMBDA_ROLE_ARN to register the custom reward function."
        )
    scorer = Evaluator.create(
        name="llama32-price-scorer",
        type=REWARD_FUNCTION,
        source=str(pathlib.Path(__file__).resolve().with_name("price_scorer.py")),
        role=config.LAMBDA_ROLE_ARN,
        sagemaker_session=session,
        wait=True,
    )
    print("Registered price scorer")

test_dataset = DataSet.get(name=f"{config.DATASET_PREFIX}-test")

# CustomScorerEvaluator can evaluate the fine-tuned package and optionally the base model.
evaluator = CustomScorerEvaluator(
    evaluator=scorer,
    mlflow_resource_arn=config.MLFLOW_TRACKING_SERVER_ARN,
    dataset=test_dataset,
    model=model_package_arn,
    model_package_group=mpg,
    s3_output_path=f"s3://{config.BUCKET}/llama32-price-scorer-eval",
    evaluate_base_model=True,
    sagemaker_session=session,
    role=config.ROLE_ARN,
)
evaluator.hyperparameters.max_new_tokens = 128
evaluator.hyperparameters.max_model_len = 2048

execution = evaluator.evaluate()
print(f"Launched: {execution.arn}")

while True:
    status = sm.describe_pipeline_execution(
        PipelineExecutionArn=execution.arn
    )["PipelineExecutionStatus"]
    print(f"{time.strftime('%H:%M:%S')}  {status}")
    if status != "Executing":
        break
    time.sleep(60)

print("EVALUATION DONE:", status)
