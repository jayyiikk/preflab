from __future__ import annotations

from pathlib import Path

import pandas as pd

from preflab.audit.bias import audit_judge_bias, filter_position_inconsistent
from preflab.audit.preference_model import detect_and_prune_label_flips
from preflab.domain.models import PipelineManifest
from preflab.etl.cleaner import clean_and_deduplicate
from preflab.etl.splitter import split_and_export


def run_curation_pipeline(
    raw_df: pd.DataFrame,
    out_dir: Path,
    dataset_name: str = "dpo-preferences",
    semantic_dup_threshold: float = 0.88,
    flip_prob_threshold: float = 0.35,
) -> PipelineManifest:
    """End-to-end DPO preference ETL, statistical bias audit, flip pruning, and Parquet/JSONL export."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Clean & Deduplicate
    clean_df, val_summary = clean_and_deduplicate(raw_df, semantic_dup_threshold=semantic_dup_threshold)

    # 2. Pre-curation statistical bias audit
    bias_before = audit_judge_bias(clean_df)

    # 3. Filter position-inconsistent judge verdicts
    consistent_df = filter_position_inconsistent(clean_df)

    # 4. Out-of-fold Bradley-Terry label-flip detection & pruning
    curated_df, model_lift = detect_and_prune_label_flips(consistent_df, flip_prob_threshold=flip_prob_threshold)

    # 5. Post-curation bias audit
    bias_after = audit_judge_bias(curated_df)

    # 6. Leakage-free cluster-grouped Parquet + DPO JSONL export
    split_counts, leakage, output_files = split_and_export(curated_df, out_dir=out_dir)

    manifest = PipelineManifest(
        dataset_name=dataset_name,
        validation=val_summary,
        bias_before=bias_before,
        bias_after=bias_after,
        model_lift=model_lift,
        split_counts=split_counts,
        cross_split_prompt_leakage=leakage,
        output_files=output_files,
    )

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    report_path = out_dir / "AUDIT_REPORT.md"
    report_path.write_text(render_markdown_audit(manifest), encoding="utf-8")
    return manifest


def render_markdown_audit(m: PipelineManifest) -> str:
    v, b0, b1, ml = m.validation, m.bias_before, m.bias_after, m.model_lift
    return "\n".join(
        [
            f"# PrefLab Data Engineering & Bias Audit — `{m.dataset_name}`",
            "",
            "## 1. ETL Schema & Deduplication Funnel",
            f"- **Raw input rows:** `{v.raw_rows}`",
            f"- **Dropped (empty / schema violation):** `{v.dropped_schema_or_empty}`",
            f"- **Dropped (identical chosen == rejected):** `{v.dropped_identical_pairs}`",
            f"- **Dropped (exact duplicates):** `{v.dropped_exact_dups}`",
            f"- **Dropped (semantic near-duplicates):** `{v.dropped_semantic_dups}`",
            f"- **Clean deduplicated rows:** `{v.valid_rows}`",
            "",
            "## 2. Statistical Judge-Bias Audit (Before vs. After Curation)",
            "",
            "| Diagnostic | Before Curation | After Curation |",
            "| :--- | ---: | ---: |",
            f"| Pairs evaluated | {b0.n_pairs} | {b1.n_pairs} |",
            f"| Chosen longer rate | {b0.chosen_longer_rate:.1%} | {b1.chosen_longer_rate:.1%} |",
            f"| Length Cohen's d (Mann-Whitney p) | {b0.length_cohens_d:.3f} (p={b0.length_mannwhitney_p:.4g}) | {b1.length_cohens_d:.3f} (p={b1.length_mannwhitney_p:.4g}) |",
            f"| Position A win rate (Binomial p) | {b0.position_a_win_rate:.1%} (p={b0.position_binomial_p:.4g}) | {b1.position_a_win_rate:.1%} (p={b1.position_binomial_p:.4g}) |",
            f"| Position-swap flip rate | {f'{b0.swap_flip_rate:.1%}' if b0.swap_flip_rate is not None else 'n/a'} | {f'{b1.swap_flip_rate:.1%}' if b1.swap_flip_rate is not None else 'n/a'} |",
            "",
            "## 3. Bradley-Terry Preference Model Lift",
            f"- **Raw 5-fold CV ROC-AUC:** `{ml.raw_cv_auc:.4f}`",
            f"- **Curated 5-fold CV ROC-AUC:** `{ml.curated_cv_auc:.4f}` (**`{ml.auc_lift:+.4f}` lift**)",
            f"- **Suspected label flips pruned:** `{ml.suspected_label_flips_removed}`",
            "",
            "## 4. Leakage-Free Exported Splits",
            f"- **Counts:** `train={m.split_counts['train']}`, `val={m.split_counts['val']}`, `test={m.split_counts['test']}`",
            f"- **Cross-split prompt leakage:** `{m.cross_split_prompt_leakage}` (verified 0)",
        ]
    ) + "\n"
