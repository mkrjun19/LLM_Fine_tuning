"""Deploy and test the fine-tuned Llama 3.2 price model.

Modes:
  deploy    Create/reuse the SageMaker model, endpoint config, endpoint, and IC.
  test      Invoke the deployed fine-tuned endpoint with one test record.
  teardown  Delete all resources created for this fine-tuned endpoint.
  all       Deploy, test, wait, and teardown in one run (default).

Deployment and endpoint uptime incur AWS charges. Always run teardown after testing.
"""
import json
import sys
import time

import boto3
from botocore.config import Config
from sagemaker.core import s3
from sagemaker.core.resources import (
    Endpoint,
    EndpointConfig,
    InferenceComponent,
    Model,
    ModelPackage,
)
from sagemaker.core.shapes import (
    ContainerDefinition,
    InferenceComponentComputeResourceRequirements,
    InferenceComponentRuntimeConfig,
    InferenceComponentSpecification,
    ModelDataSource,
    ProductionVariant,
    S3ModelDataSource,
)

import price_sft_config as config
from price_scorer import extract_price


MODE = sys.argv[1] if len(sys.argv) > 1 else "all"

stem = f"{config.BASE_MODEL_ID}-price"


def rname(base, suffix):
    # SageMaker resource names are limited to 63 characters.
    candidate = f"{base}{suffix}"
    if len(candidate) <= 63:
        return candidate
    import hashlib
    digest = hashlib.sha1(base.encode()).hexdigest()[:6]
    keep = 63 - len(suffix) - len(digest) - 1
    return f"{base[:keep].rstrip('-')}-{digest}{suffix}"


model_name = rname(stem, "-sft-m")
endpoint_config_name = rname(stem, "-sft-cfg")
endpoint_name = rname(stem, "-sft-ep")
ic_name = rname(stem, "-sft-ic")

sm = boto3.client("sagemaker", region_name=config.AWS_REGION)

if MODE in ("all", "deploy"):
    # Resolve the latest package before constructing any serving resources.
    packages = sm.list_model_packages(
        ModelPackageGroupName=config.model_package_group_name(),
        SortBy="CreationTime",
        SortOrder="Descending",
        MaxResults=1,
    )
    if not packages["ModelPackageSummaryList"]:
        raise SystemExit("No fine-tuned package found. Run training first.")

    package = ModelPackage.get(
        packages["ModelPackageSummaryList"][0]["ModelPackageArn"]
    )
    container = package.inference_specification.containers[0]
    # The fine-tuning package points to an adapter/model directory; hf_merged contains
    # the deployed checkpoint that combines the LoRA adapter with the base model.
    base_uri = container.model_data_source.s3_data_source.s3_uri
    merged_uri = s3.s3_path_join(base_uri, "checkpoints", "hf_merged") + "/"
    print(f"Merged model: {merged_uri}")

    image = (
        f"763104351884.dkr.ecr.{config.AWS_REGION}"
        ".amazonaws.com/djl-inference:0.36.0-lmi18.0.0-cu128"
    )
    env = {
        # vLLM/DJL settings use bf16 on the g5 GPU and a bounded 2048-token context.
        "HF_MODEL_ID": "/opt/ml/model",
        "OPTION_TRUST_REMOTE_CODE": "true",
        "OPTION_MODEL_LOADING_TIMEOUT": "3600",
        "OPTION_TENSOR_PARALLEL_DEGREE": "max",
        "SERVING_FAIL_FAST": "true",
        "OPTION_ROLLING_BATCH": "disable",
        "OPTION_ASYNC_MODE": "true",
        "OPTION_ENTRYPOINT": "djl_python.lmi_vllm.vllm_async_service",
        "OPTION_DTYPE": "bf16",
        "OPTION_MAX_MODEL_LEN": "2048",
    }

    try:
        # Reusing named resources makes reruns safer after a partial deployment.
        Model.get(model_name)
        print(f"Model exists: {model_name}")
    except Exception:
        Model.create(
            model_name=model_name,
            primary_container=ContainerDefinition(
                image=image,
                model_data_source=ModelDataSource(
                    s3_data_source=S3ModelDataSource(
                        s3_uri=merged_uri,
                        s3_data_type="S3Prefix",
                        compression_type="None",
                    )
                ),
                environment=env,
            ),
            execution_role_arn=config.ROLE_ARN,
        )
        print(f"Created model: {model_name}")

    try:
        EndpointConfig.get(endpoint_config_name)
        print(f"Endpoint config exists: {endpoint_config_name}")
    except Exception:
        EndpointConfig.create(
            endpoint_config_name=endpoint_config_name,
            execution_role_arn=config.ROLE_ARN,
            production_variants=[
                ProductionVariant(
                    variant_name="AllTraffic",
                    instance_type="ml.g5.xlarge",
                    initial_instance_count=1,
                    model_data_download_timeout_in_seconds=700,
                    container_startup_health_check_timeout_in_seconds=700,
                )
            ],
        )
        print(f"Created endpoint config: {endpoint_config_name}")

    try:
        Endpoint.get(endpoint_name)
    except Exception:
        Endpoint.create(
            endpoint_name=endpoint_name,
            endpoint_config_name=endpoint_config_name,
        )

    Endpoint.get(endpoint_name).wait_for_status("InService")
    print("Endpoint InService")

    try:
        InferenceComponent.get(ic_name)
    except Exception:
        InferenceComponent.create(
            inference_component_name=ic_name,
            endpoint_name=endpoint_name,
            variant_name="AllTraffic",
            specification=InferenceComponentSpecification(
                model_name=model_name,
                compute_resource_requirements=
                InferenceComponentComputeResourceRequirements(
                    min_memory_required_in_mb=1024,
                    number_of_accelerator_devices_required=1,
                ),
            ),
            runtime_config=InferenceComponentRuntimeConfig(copy_count=1),
            region=config.AWS_REGION,
        )
    InferenceComponent.get(ic_name).wait_for_status("InService")
    print(f"Ready: {endpoint_name}/{ic_name}")

if MODE in ("all", "test"):
    # Use the first test record as a deterministic smoke test.
    if not config.TEST_DATASET_PATH.is_file():
        raise SystemExit(
            f"Test dataset not found: {config.TEST_DATASET_PATH}"
        )

    with config.TEST_DATASET_PATH.open("r", encoding="utf-8") as source:
        record = json.loads(source.readline())

    runtime = boto3.client(
        "sagemaker-runtime",
        region_name=config.AWS_REGION,
        config=Config(read_timeout=300, retries={"total_max_attempts": 3}),
    )
    body = {
        "model_name": ic_name,
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": record["prompt"]}]}
        ],
        "max_tokens": 32,
        "temperature": 0.0,
        "stream": False,
    }
    started = time.time()
    response = runtime.invoke_endpoint(
        EndpointName=endpoint_name,
        InferenceComponentName=ic_name,
        ContentType="application/json",
        Body=json.dumps(body),
    )
    text = json.loads(response["Body"].read())["choices"][0]["message"]["content"]
    print(f"Response ({time.time() - started:.1f}s): {text}")
    print(f"Parsed price: {extract_price(text)}")
    print(f"Expected price: {extract_price(record['completion'])}")

if MODE in ("all", "teardown"):
    # Delete children before parent resources and allow the endpoint time to settle.
    time.sleep(30)
    for label, operation in [
        ("inference component", lambda: InferenceComponent.get(ic_name).delete()),
        ("endpoint", lambda: Endpoint.get(endpoint_name).delete()),
        ("endpoint config", lambda: EndpointConfig.get(endpoint_config_name).delete()),
        ("model", lambda: Model.get(model_name).delete()),
    ]:
        try:
            operation()
            print(f"Deleted {label}")
        except Exception as error:
            print(f"Skipped {label}: {error}")
