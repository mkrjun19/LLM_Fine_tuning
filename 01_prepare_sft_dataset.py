"""Prepare the price JSONL dataset for SageMaker supervised fine-tuning.

This script validates the source file, creates a reproducible train/validation/test
split, and writes one JSON object per line in SageMaker's prompt/completion format.
It performs no AWS operations and is safe to run locally or in SageMaker Studio.
"""
import argparse
import json
import random
import shutil
from pathlib import Path


def parse_args():
    # Keep the CLI values here so this script can be rerun with custom splits.
    parser = argparse.ArgumentParser(
        description="Validate and split output.jsonl for SageMaker SFT"
    )
    parser.add_argument("--input", default="output.jsonl")
    parser.add_argument("--output-dir", default="price-sft-data")
    parser.add_argument("--train-count", type=int, default=18000)
    parser.add_argument("--validation-count", type=int, default=1000)
    parser.add_argument("--test-count", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    # Resolve input/output paths at runtime so the script works from the repository root.
    args = parse_args()
    input_path = Path(args.input)
    output_dir = Path(args.output_dir)

    if not input_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {input_path}")

    records = []
    # Read JSONL line by line to avoid loading the full 20,000-record dataset at once.
    with input_path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON on line {line_number}: {error}"
                ) from error

            if set(record) != {"prompt", "completion"}:
                raise ValueError(
                    f"Line {line_number} has fields {sorted(record.keys())}; "
                    "expected exactly prompt and completion"
                )
            if not isinstance(record["prompt"], str):
                raise TypeError(f"Line {line_number}: prompt must be a string")
            if not isinstance(record["completion"], str):
                raise TypeError(f"Line {line_number}: completion must be a string")
            if not record["prompt"].strip():
                raise ValueError(f"Line {line_number}: prompt is empty")
            if not record["completion"].strip():
                raise ValueError(f"Line {line_number}: completion is empty")

            records.append(record)

    # Fail before writing files if the requested split would be larger than the source.
    requested = args.train_count + args.validation_count + args.test_count
    if requested > len(records):
        raise ValueError(
            f"Requested {requested} rows, but the dataset contains {len(records)}"
        )

    # Shuffle once with a fixed seed so reruns create a reproducible split.
    random.Random(args.seed).shuffle(records)
    train_end = args.train_count
    validation_end = train_end + args.validation_count

    splits = {
        "train": records[:train_end],
        "validation": records[train_end:validation_end],
        "test": records[validation_end:validation_end + args.test_count],
    }

    # Replace only the generated split directory before writing fresh JSONL files.
    shutil.rmtree(output_dir, ignore_errors=True)
    for split_name, rows in splits.items():
        split_dir = output_dir / split_name
        split_dir.mkdir(parents=True)
        output_file = split_dir / "dataset.jsonl"

        with output_file.open("w", encoding="utf-8") as target:
            for record in rows:
                target.write(
                    json.dumps(record, ensure_ascii=False, allow_nan=False)
                    + "\n"
                )

    print(json.dumps({
        "input_rows": len(records),
        "train": len(splits["train"]),
        "validation": len(splits["validation"]),
        "test": len(splits["test"]),
        "output_dir": str(output_dir),
        "seed": args.seed,
    }, indent=2))

    print("\nFirst training record:")
    print(json.dumps(splits["train"][0], ensure_ascii=False)[:1500])


if __name__ == "__main__":
    main()
