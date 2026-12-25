"""Deploy the untouched Llama 3.2 3B Instruct model for A/B comparison.

Modes:
  deploy    Deploy the base model on an ml.g5.xlarge endpoint.
  test      Invoke the base endpoint with a small price prompt.
  teardown  Delete the endpoint and its endpoint/model resources.
  all       Deploy, test, wait, and teardown (default).

Keep this endpoint separate from the fine-tuned endpoint so results are comparable.
"""
import sys
import time

import boto3

import price_sft_config as config


MODE = sys.argv[1] if len(sys.argv) > 1 else "all"

stem = f"{config.BASE_MODEL_ID}-price"


def rname(base, suffix):
    # Keep resource names deterministic and within SageMaker's 63-character limit.
    candidate = f"{base}{suffix}"
    if len(candidate) <= 63:
        return candidate
    import hashlib
    digest = hashlib.sha1(base.encode()).hexdigest()[:6]
    keep = 63 - len(suffix) - len(digest) - 1
    return f"{base[:keep].rstrip('-')}-{digest}{suffix}"


endpoint_name = rname(stem, "-base-ep")

sm = boto3.client("sagemaker", region_name=config.AWS_REGION)

if MODE in ("all", "deploy"):
    # Accept the model EULA explicitly before JumpStart deployment begins.
    try:
        from sagemaker.jumpstart.model import JumpStartModel

        model = JumpStartModel(
            model_id=config.BASE_MODEL_ID,
            role=config.ROLE_ARN,
            sagemaker_session=config.SESSION,
        )
        predictor = model.deploy(
            instance_type="ml.g5.xlarge",
            initial_instance_count=1,
            accept_eula=True,
            endpoint_name=endpoint_name,
        )
        print(f"Base endpoint ready: {predictor.endpoint_name}")
    except Exception as error:
        raise SystemExit(
            "Could not deploy the base JumpStart model. "
            f"SDK/model error: {error}"
        ) from error

if MODE in ("all", "test"):
    # This small test prompt verifies the endpoint before the full A/B run.
    runtime = boto3.client(
        "sagemaker-runtime",
        region_name=config.AWS_REGION,
    )
    prompt = (
        "What does this cost to the nearest dollar?\n\n"
        "Title: Mini Electric Air Duster Fan\n"
        "Category: Electronics\n"
        "Brand: Kica\n"
        "Description: Compact electric air duster.\n"
        "Details: Rechargeable, adjustable speed.\n\n"
        "Price is $"
    )
    payload = {
        "inputs": prompt,
        "parameters": {
            "max_new_tokens": 32,
            "temperature": 0.0,
            "return_full_text": False,
        },
    }
    import json
    response = runtime.invoke_endpoint(
        EndpointName=endpoint_name,
        ContentType="application/json",
        Accept="application/json",
        Body=json.dumps(payload),
    )
    print(json.loads(response["Body"].read()))

if MODE in ("all", "teardown"):
    # Read the endpoint config and model name first so every resource can be removed.
    time.sleep(30)
    try:
        description = sm.describe_endpoint(EndpointName=endpoint_name)
        config_name = description["EndpointConfigName"]
        endpoint_config = sm.describe_endpoint_config(
            EndpointConfigName=config_name
        )
        model_name = endpoint_config["ProductionVariants"][0]["ModelName"]
        sm.delete_endpoint(EndpointName=endpoint_name)
        print(f"Deleted base endpoint: {endpoint_name}")
        sm.delete_endpoint_config(EndpointConfigName=config_name)
        print(f"Deleted base endpoint config: {config_name}")
        sm.delete_model(ModelName=model_name)
        print(f"Deleted base model: {model_name}")
    except Exception as error:
        print(f"Skipped base endpoint: {error}")
