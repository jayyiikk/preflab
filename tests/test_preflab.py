from pathlib import Path

import pandas as pd

from preflab.audit.bias import audit_judge_bias
from preflab.etl.cleaner import clean_and_deduplicate
from preflab.etl.generator import generate_synthetic_dataset
from preflab.pipeline import run_curation_pipeline


def test_etl_cleaner_removes_corrupted_exact_and_semantic_dups():
    raw = generate_synthetic_dataset(n_base=120, seed=7)
    clean, summary = clean_and_deduplicate(raw, semantic_dup_threshold=0.85)
    assert summary.dropped_schema_or_empty == 10
    assert summary.dropped_identical_pairs == 10
    assert summary.dropped_exact_dups == 30
    assert summary.dropped_semantic_dups >= 20
    assert len(clean) == summary.valid_rows


def test_statistical_bias_auditor_detects_verbosity_and_position_bias():
    raw = generate_synthetic_dataset(n_base=200, seed=42)
    clean, _ = clean_and_deduplicate(raw)
    report = audit_judge_bias(clean)
    assert report.verbosity_bias_detected is True
    assert report.position_bias_detected is True
    assert report.length_mannwhitney_p < 0.01
    assert report.position_binomial_p < 0.01
    assert report.swap_flip_rate is not None and report.swap_flip_rate > 0.1


def test_full_curation_pipeline_lifts_auc_and_exports_zero_leakage_parquet(tmp_path: Path):
    raw = generate_synthetic_dataset(n_base=420, seed=42)
    manifest = run_curation_pipeline(raw, out_dir=tmp_path, dataset_name="test-dpo")

    assert manifest.cross_split_prompt_leakage == 0
    assert manifest.model_lift.suspected_label_flips_removed >= 10
    assert manifest.model_lift.curated_cv_auc > manifest.model_lift.raw_cv_auc
    assert manifest.bias_after.swap_flip_rate == 0.0

    # Verify exported Parquet & JSONL files are readable
    train_df = pd.read_parquet(tmp_path / "train.parquet")
    assert len(train_df) == manifest.split_counts["train"]
    assert (tmp_path / "dpo_train.jsonl").exists()
    assert (tmp_path / "manifest.json").exists()
    assert (tmp_path / "AUDIT_REPORT.md").exists()
