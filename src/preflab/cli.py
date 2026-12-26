from __future__ import annotations

import argparse
import sys
from pathlib import Path

from preflab.etl.generator import generate_synthetic_dataset
from preflab.etl.loader import HF_ORCA_DPO_URL, download_hf_parquet, load_preference_dataset
from preflab.pipeline import render_markdown_audit, run_curation_pipeline


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="preflab",
        description="Enterprise DPO/RLHF preference data engineering, O(N) MinHash LSH deduplication, and statistical auditing CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    orca = sub.add_parser("run-orca", help="Run full enterprise pipeline on real HuggingFace Intel/orca_dpo_pairs (12,859 rows)")
    orca.add_argument("--raw", type=Path, default=Path("data/raw/orca_dpo_pairs.parquet"))
    orca.add_argument("--out", type=Path, default=Path("artifacts/orca_dpo"))
    orca.add_argument("--figures", type=Path, default=Path("docs/figures"))
    orca.add_argument("--max-rows", type=int, default=None)

    curate = sub.add_parser("curate", help="Run full audit & curation pipeline on any local Parquet or JSONL dataset")
    curate.add_argument("--input", type=Path, required=True)
    curate.add_argument("--out", type=Path, required=True)
    curate.add_argument("--figures", type=Path, default=None)
    curate.add_argument("--name", type=str, default="custom-dpo")

    bench = sub.add_parser("benchmark", help="Run fast synthetic smoke benchmark")
    bench.add_argument("--out", type=Path, default=Path("artifacts/benchmark"))
    bench.add_argument("--seed", type=int, default=42)

    args = parser.parse_args(argv)

    if args.command == "run-orca":
        raw_path = download_hf_parquet(HF_ORCA_DPO_URL, args.raw)
        df = load_preference_dataset(raw_path, max_rows=args.max_rows)
        manifest = run_curation_pipeline(
            df,
            out_dir=args.out,
            dataset_name="Intel/orca_dpo_pairs",
            source=f"HuggingFace ({raw_path.name})",
            fig_dir=args.figures,
        )
        print(render_markdown_audit(manifest))
        return 0

    if args.command == "curate":
        df = load_preference_dataset(args.input)
        manifest = run_curation_pipeline(
            df,
            out_dir=args.out,
            dataset_name=args.name,
            source=str(args.input),
            fig_dir=args.figures,
        )
        print(render_markdown_audit(manifest))
        return 0

    if args.command == "benchmark":
        raw_df = generate_synthetic_dataset(n_base=420, seed=args.seed)
        manifest = run_curation_pipeline(raw_df, out_dir=args.out, dataset_name="synthetic-smoke")
        print(render_markdown_audit(manifest))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
