from pathlib import Path

import pandas as pd

from preflab.audit.bias import audit_judge_bias
from preflab.etl.cleaner import clean_and_deduplicate
from preflab.etl.generator import generate_synthetic_dataset
from preflab.etl.minhash_lsh import MinHashLSHDeduplicator
from preflab.pipeline import run_curation_pipeline


def test_minhash_lsh_deduplicates_near_identical_prompts_in_linear_time():
    texts = [
        "Design a multi-region distributed rate limiter with Redis sharding and failover.",
        "Design a multi-region distributed rate limiter with Redis sharding and failover please.",
        "Write a PostgreSQL window function query for 30-day rolling cohort retention.",
    ]
    lsh = MinHashLSHDeduplicator(num_perm=128, num_bands=16, jaccard_threshold=0.70)
    keep, clusters, dropped = lsh.deduplicate(texts)
    assert dropped == 1
    assert keep.tolist() == [True, False, True]
    assert clusters[0] == clusters[1]
    assert clusters[0] != clusters[2]


def test_etl_cleaner_and_statistical_bias_audit():
    raw = generate_synthetic_dataset(n_base=140, seed=7)
    clean, summary = clean_and_deduplicate(raw, jaccard_threshold=0.80)
    assert summary.dropped_schema_or_empty == 10
    assert summary.dropped_identical_pairs == 10
    assert summary.dropped_exact_dups == 30
    assert summary.dropped_lsh_near_dups >= 20

    report = audit_judge_bias(raw[raw["chosen"].astype(str).str.len() > 0])
    assert report.verbosity_bias_detected is True
    assert report.position_bias_detected is True
    assert report.length_mannwhitney_p < 0.01


def test_full_pipeline_exports_hive_parquet_figures_and_zero_leakage(tmp_path: Path):
    raw = generate_synthetic_dataset(n_base=240, seed=42)
    fig_dir = tmp_path / "figs"
    manifest = run_curation_pipeline(raw, out_dir=tmp_path / "out", dataset_name="ci-test", fig_dir=fig_dir)

    assert manifest.cross_split_prompt_leakage == 0
    assert manifest.model_lift.curated_cv_auc >= manifest.model_lift.raw_cv_auc
    assert manifest.model_lift.raw_auc_ci_low <= manifest.model_lift.raw_cv_auc <= manifest.model_lift.raw_auc_ci_high
    assert len(manifest.stage_profiles) == 4
    assert len(manifest.figures) == 3
    assert (tmp_path / "out" / "parquet" / "split=train" / "part-000.parquet").exists()
    assert len(pd.read_parquet(tmp_path / "out" / "parquet" / "split=train" / "part-000.parquet")) == manifest.split_counts["train"]
