from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from preflab.etl.generator import generate_synthetic_dataset
from preflab.pipeline import render_markdown_audit, run_curation_pipeline


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="preflab",
        description="Enterprise DPO/RLHF preference dataset engineering & statistical judge-bias auditing CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    bench = sub.add_parser("benchmark", help="Generate 500-pair noisy preference dataset and run full curation pipeline")
    bench.add_argument("--out", type=Path, default=Path("artifacts/benchmark"))
    bench.add_argument("--seed", type=int, default=42)

    curate = sub.add_parser("curate", help="Run full audit & curation pipeline on an existing JSONL or Parquet file")
    curate.add_argument("--input", type=Path, required=True)
    curate.add_argument("--out", type=Path, required=True)
    curate.add_argument("--name", type=str, default="custom-dpo")

    args = parser.parse_args(argv)

    if args.command == "benchmark":
        raw_path = args.out / "raw_noisy.jsonl"
        raw_df = generate_synthetic_dataset(n_base=420, seed=args.seed, out_jsonl=raw_path)
        manifest = run_curation_pipeline(raw_df, out_dir=args.out, dataset_name="synthetic-500-dpo")
        print(render_markdown_audit(manifest))
        return 0

    if args.command == "curate":
        df = pd.read_parquet(args.input) if args.input.suffix == ".parquet" else pd.read_json(args.input, lines=True)
        manifest = run_curation_pipeline(df, out_dir=args.out, dataset_name=args.name)
        print(render_markdown_audit(manifest))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
