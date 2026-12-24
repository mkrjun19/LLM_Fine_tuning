import argparse
import json
import math
from datetime import date, datetime, time
from decimal import Decimal
from pathlib import Path
from typing import Any, Iterable

import pyarrow.parquet as pq


def json_default(value: Any) -> str:
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value).hex()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def normalize(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: normalize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [normalize(item) for item in value]
    return value


def parquet_to_jsonl(
    input_path: str | Path,
    output_path: str | Path,
    batch_size: int = 10_000,
) -> int:
    input_path = Path(input_path)
    output_path = Path(output_path)

    if not input_path.is_file():
        raise FileNotFoundError(f"Parquet file not found: {input_path}")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    row_count = 0

    parquet_file = pq.ParquetFile(input_path)
    with output_path.open("w", encoding="utf-8") as output:
        for batch in parquet_file.iter_batches(batch_size=batch_size):
            for row in batch.to_pylist():
                output.write(
                    json.dumps(
                        normalize(row),
                        ensure_ascii=False,
                        default=json_default,
                        allow_nan=False,
                    )
                )
                output.write("\n")
                row_count += 1

    return row_count


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Convert a Parquet file into newline-delimited JSON."
    )
    parser.add_argument("input", help="Input .parquet file")
    parser.add_argument(
        "-o",
        "--output",
        help="Output .jsonl file (default: input file name with .jsonl suffix)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=10_000,
        help="Number of rows to read per batch (default: 10000)",
    )
    args = parser.parse_args(argv)

    input_path = Path(args.input)
    output_path = (
        Path(args.output)
        if args.output
        else input_path.with_name(f"{input_path.stem}.jsonl")
    )
    row_count = parquet_to_jsonl(input_path, output_path, args.batch_size)
    print(f"Wrote {row_count} rows to {output_path}")


if __name__ == "__main__":
    main()