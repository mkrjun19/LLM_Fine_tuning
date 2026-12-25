"""Monitor a SageMaker serverless SFT training job.

The job details are read from sagemaker_sft_run.json unless an explicit job name is
provided. This script is safe to stop and restart while the AWS training job continues.
"""
import argparse
import json
import time

from sagemaker.core.resources import TrainingJob


def parse_args():
    # --interval controls local polling only; it does not change SageMaker job settings.
    parser = argparse.ArgumentParser(
        description="Monitor a SageMaker serverless SFT training job"
    )
    parser.add_argument("--job-name")
    parser.add_argument(
        "--config",
        default="sagemaker_sft_run.json",
    )
    parser.add_argument("--interval", type=int, default=120)
    return parser.parse_args()


def main():
    # Prefer an explicit job name for monitoring an existing or historical run.
    args = parse_args()
    job_name = args.job_name

    if not job_name:
        with open(args.config, "r", encoding="utf-8") as source:
            job_name = json.load(source)["training_job_name"]

    terminal_states = {"Completed", "Failed", "Stopped"}
    region = None
    try:
        with open(args.config, "r", encoding="utf-8") as source:
            region = json.load(source).get("region")
    except FileNotFoundError:
        pass

    while True:
        # TrainingJob.get performs one read; no AWS resources are created or deleted here.
        job = TrainingJob.get(training_job_name=job_name)
        print(
            f"{time.strftime('%H:%M:%S')}  "
            f"{job.training_job_status} / {job.secondary_status}"
        )
        if job.training_job_status in terminal_states:
            if job.training_job_status != "Completed":
                failure_reason = getattr(job, "failure_reason", None)
                if failure_reason:
                    print(f"Failure reason: {failure_reason}")
                raise SystemExit(
                    f"Training ended with {job.training_job_status}"
                )
            break
        if region:
            print(
                "CloudWatch log command:"
                f" aws logs tail /aws/sagemaker/TrainingJobs "
                f"--region {region} --follow "
                f"--log-stream-name-prefix {job_name}"
            )
        time.sleep(args.interval)

    print("Training completed successfully.")


if __name__ == "__main__":
    main()
