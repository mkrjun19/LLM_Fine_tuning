import hashlib
import os
from pathlib import Path

from sagemaker.core.helper.session_helper import Session, get_execution_role


SESSION = Session()

AWS_REGION = os.environ.get("AWS_REGION") or SESSION.boto_region_name
BUCKET = os.environ.get("SAGEMAKER_DEFAULT_BUCKET") or SESSION.default_bucket()

try:
    ROLE_ARN = os.environ.get("ROLE_ARN") or get_execution_role()
except ValueError:
    ROLE_ARN = os.environ.get("ROLE_ARN")
    if not ROLE_ARN:
        raise SystemExit(
            "Set ROLE_ARN in the environment. Inside SageMaker Studio "
 "ROLE_ARN is detected automatically."
        )

MLFLOW_TRACKING_SERVER_ARN = os.environ.get("MLFLOW_TRACKING_SERVER_ARN", "")
LAMBDA_ROLE_ARN = os.environ.get("LAMBDA_ROLE_ARN", "")

BASE_MODEL_ID = os.environ.get(
    "PRICE_BASE_MODEL_ID",
    "meta-textgeneration-llama-3-2-3b-instruct",
)
DATASET_PREFIX = os.environ.get("PRICE_DATASET_PREFIX", "llama32-price-sft")

ROOT_DIR = Path(__file__).resolve().parent
TEST_DATASET_PATH = ROOT_DIR / "guide" / "price-sft-data" / "test" / "dataset.jsonl"
if not TEST_DATASET_PATH.is_file():
    TEST_DATASET_PATH = ROOT_DIR / "price-sft-data" / "test" / "dataset.jsonl"


def model_package_group_name() -> str:
    suffix = "-price-sft-mpg"
    candidate = f"{BASE_MODEL_ID}{suffix}"
    if len(candidate) <= 63:
        return candidate

    digest = hashlib.sha1(BASE_MODEL_ID.encode()).hexdigest()[:6]
    keep = 63 - len(suffix) - len(digest) - 1
    return f"{BASE_MODEL_ID[:keep].rstrip('-')}-{digest}{suffix}"
