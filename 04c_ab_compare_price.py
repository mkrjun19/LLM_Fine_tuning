"""Run a local base-versus-fine-tuned price A/B comparison.

Usage:
  python 04c_ab_compare_price.py       Compare 10 test records.
  python 04c_ab_compare_price.py 100   Compare a custom number of records.

Both endpoints must already be deployed. This script uses the local price scorer
and does not require a managed evaluation server or evaluation quota.
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import boto3
from botocore.config import Config

import price_sft_config as config
import price_scorer as scorer


N_RECORDS = int(sys.argv[1]) if len(sys.argv) > 1 else 10

if not config.TEST_DATASET_PATH.is_file():
    raise SystemExit(f"Test dataset not found: {config.TEST_DATASET_PATH}")

with config.TEST_DATASET_PATH.open("r", encoding="utf-8") as source:
    # zip(..., source) limits the read to the requested record count.
    records = [json.loads(line) for _, line in zip(range(N_RECORDS), source)]

stem = f"{config.BASE_MODEL_ID}-price"


def rname(base, suffix):
    candidate = f"{base}{suffix}"
    if len(candidate) <= 63:
        return candidate
    import hashlib
    digest = hashlib.sha1(base.encode()).hexdigest()[:6]
    keep = 63 - len(suffix) - len(digest) - 1
    return f"{base[:keep].rstrip('-')}-{digest}{suffix}"


SFT_ENDPOINT = rname(stem, "-sft-ep")
SFT_IC = rname(stem, "-sft-ic")
BASE_ENDPOINT = rname(stem, "-base-ep")

runtime = boto3.client(
    "sagemaker-runtime",
    region_name=config.AWS_REGION,
    config=Config(read_timeout=300, retries={"total_max_attempts": 3}),
)


def invoke_base(record):
    # Base JumpStart endpoints commonly use the Hugging Face-style inputs payload.
    payload = {
        "inputs": record["prompt"],
        "parameters": {
            "max_new_tokens": 32,
            "temperature": 0.0,
            "return_full_text": False,
        },
    }
    started = time.time()
    response = runtime.invoke_endpoint(
        EndpointName=BASE_ENDPOINT,
        ContentType="application/json",
        Accept="application/json",
        Body=json.dumps(payload),
    )
    payload_response = json.loads(response["Body"].read())
    if isinstance(payload_response, list):
        text = payload_response[0].get("generated_text", "")
    elif isinstance(payload_response, dict):
        text = payload_response.get("generated_text", "")
        if not text and payload_response.get("choices"):
            text = payload_response["choices"][0]["message"]["content"]
    else:
        text = str(payload_response)
    return text, time.time() - started


def invoke_sft(record):
    # The fine-tuned endpoint uses the DJL/vLLM OpenAI-compatible message format.
    payload = {
        "model_name": SFT_IC,
        "messages": [
            {
                "role": "user",
                "content": [{"type": "text", "text": record["prompt"]}],
            }
        ],
        "max_tokens": 32,
        "temperature": 0.0,
        "stream": False,
    }
    started = time.time()
    response = runtime.invoke_endpoint(
        EndpointName=SFT_ENDPOINT,
        InferenceComponentName=SFT_IC,
        ContentType="application/json",
        Body=json.dumps(payload),
    )
    payload_response = json.loads(response["Body"].read())
    text = payload_response["choices"][0]["message"]["content"]
    return text, time.time() - started


def invoke(which, record):
    # Route each concurrent job to the correct endpoint payload and API shape.
    return invoke_base(record) if which == "base" else invoke_sft(record)


results = {"base": [], "sft": []}
jobs = [(which, index, record) for index, record in enumerate(records)
        for which in ("base", "sft")]

with ThreadPoolExecutor(max_workers=2) as pool:
    # Submit one base and one fine-tuned job for every test record.
    futures = {
        pool.submit(invoke, which, record): (which, index)
        for which, index, record in jobs
    }
    for future in as_completed(futures):
        which, index = futures[future]
        try:
            text, elapsed = future.result()
            score = scorer.score_record(
                {
                    "model_response": text,
                    "completion": records[index]["completion"],
                },
                index=index,
            )
            metrics = {
                item["name"]: item["value"]
                for item in score["metrics_list"]
            }
            row = {
                "valid_number": metrics["valid_number"],
                "exact_match": metrics["exact_match"],
                "within_one_dollar": metrics["within_one_dollar"],
                "absolute_error": metrics.get("absolute_error", 0.0),
                "reward": score["aggregate_reward_score"],
                "seconds": elapsed,
            }
        except Exception as error:
            print(f"[{which}] record {index}: FAILED {type(error).__name__}: {error}")
            row = {
                "valid_number": 0.0,
                "exact_match": 0.0,
                "within_one_dollar": 0.0,
                "absolute_error": 0.0,
                "reward": 0.0,
                "seconds": 0.0,
            }

        results[which].append((index, row))
        print(
            f"[{which}] record {index}: "
            f"exact={row['exact_match']:.0f} "
            f"within1={row['within_one_dollar']:.0f} "
            f"({row['seconds']:.1f}s)"
        )

print(f"\n=== Base vs Fine-Tuned Price SFT ({len(records)} records) ===")
for which in ("base", "sft"):
    rows = [row for _, row in sorted(results[which])]
    count = len(rows)
    average = lambda key: sum(row[key] for row in rows) / count
    print(
        f"{which.upper():>4}: "
        f"valid {average('valid_number'):.3f} | "
        f"exact {average('exact_match'):.3f} | "
        f"within $1 {average('within_one_dollar'):.3f} | "
        f"reward {average('reward'):.3f}"
    )
