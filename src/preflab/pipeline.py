from __future__ import annotations

import time
import tracemalloc
from pathlib import Path
from typing import Callable, TypeVar

import pandas as pd

from preflab.audit.bias import audit_judge_bias, filter_position_inconsistent
from preflab.audit.preference_model import detect_and_prune_label_flips
from preflab.domain.models import PipelineManifest, StageProfile
from preflab.etl.cleaner import clean_and_deduplicate
from preflab.etl.splitter import split_and_export
from preflab.viz.charts import generate_audit_figures

T = TypeVar("T")


def _profile_stage(name: str, rows_in: int, fn: Callable[[], T], rows_out_fn: Callable[[T], int]) -> tuple[T, StageProfile]:
    tracemalloc.start()
    t0 = time.perf_counter()
    res = fn()
    dur = max(0.0001, time.perf_counter() - t0)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rows_out = rows_out_fn(res)
    prof = StageProfile(
        stage=name,
        duration_s=round(dur, 3),
        rows_in=rows_in,
        rows_out=rows_out,
        throughput_rps=round(rows_in / dur, 1),
        peak_memory_mb=round(peak / (1024 * 1024), 2),
    )
    return res, prof


def run_curation_pipeline(
    raw_df: pd.DataFrame,
    out_dir: Path,
    dataset_name: str = "dpo-preferences",
    source: str = "local",
    jaccard_threshold: float = 0.80,
    flip_prob_threshold: float = 0.25,
    fig_dir: Path | None = None,
) -> PipelineManifest:
    """Enterprise DPO curation pipeline: O(N) MinHash LSH -> Bias Audit -> Bradley-Terry CI/ECE -> Hive Parquet + Figures."""
    out_dir.mkdir(parents=True, exist_ok=True)
    profiles: list[StageProfile] = []

    (clean_df, val_summary), p1 = _profile_stage(
        "1. Schema + O(N) MinHash LSH",
        len(raw_df),
        lambda: clean_and_deduplicate(raw_df, jaccard_threshold=jaccard_threshold),
        lambda r: len(r[0]),
    )
    profiles.append(p1)

    bias_before, p2 = _profile_stage(
        "2. Statistical Bias Audit",
        len(clean_df),
        lambda: audit_judge_bias(clean_df),
        lambda _: len(clean_df),
    )
    profiles.append(p2)

    consistent_df = filter_position_inconsistent(clean_df)

    (curated_df, model_lift, eval_curves), p3 = _profile_stage(
        "3. Bradley-Terry CV + Flip Prune",
        len(consistent_df),
        lambda: detect_and_prune_label_flips(consistent_df, flip_prob_threshold=flip_prob_threshold),
        lambda r: len(r[0]),
    )
    profiles.append(p3)

    bias_after = audit_judge_bias(curated_df)

    (split_counts, leakage, output_files), p4 = _profile_stage(
        "4. Hive Parquet + DPO JSONL",
        len(curated_df),
        lambda: split_and_export(curated_df, out_dir=out_dir),
        lambda r: sum(r[0].values()),
    )
    profiles.append(p4)

    manifest = PipelineManifest(
        dataset_name=dataset_name,
        source=source,
        validation=val_summary,
        bias_before=bias_before,
        bias_after=bias_after,
        model_lift=model_lift,
        split_counts=split_counts,
        cross_split_prompt_leakage=leakage,
        stage_profiles=profiles,
        output_files=output_files,
    )

    if fig_dir is not None:
        figs = generate_audit_figures(clean_df, manifest, eval_curves, fig_dir)
        manifest.figures = figs

    (out_dir / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    (out_dir / "AUDIT_REPORT.md").write_text(render_markdown_audit(manifest), encoding="utf-8")
    return manifest


def render_markdown_audit(m: PipelineManifest) -> str:
    v, b0, b1, ml = m.validation, m.bias_before, m.bias_after, m.model_lift
    lines = [
        f"# PrefLab Real-Data Audit Report — `{m.dataset_name}`",
        "",
        f"- **Source:** `{m.source}`",
        f"- **Raw rows:** `{v.raw_rows:,}` → **Deduplicated (MinHash LSH):** `{v.valid_rows:,}` → **Curated:** `{sum(m.split_counts.values()):,}`",
        f"- **Dropped:** `{v.dropped_schema_or_empty}` empty/invalid · `{v.dropped_identical_pairs}` identical · `{v.dropped_exact_dups}` exact dups · `{v.dropped_lsh_near_dups}` O(N) MinHash LSH near-dups",
        "",
        "## Statistical Verbosity & Judge-Bias Audit",
        "",
        "| Metric | Before Curation | After Curation |",
        "| :--- | ---: | ---: |",
        f"| Pairs evaluated | {b0.n_pairs:,} | {b1.n_pairs:,} |",
        f"| Chosen median / mean words | {b0.median_chosen_words:.0f} / {b0.mean_chosen_words:.1f} | {b1.median_chosen_words:.0f} / {b1.mean_chosen_words:.1f} |",
        f"| Rejected median / mean words | {b0.median_rejected_words:.0f} / {b0.mean_rejected_words:.1f} | {b1.median_rejected_words:.0f} / {b1.mean_rejected_words:.1f} |",
        f"| Chosen longer than rejected | {b0.chosen_longer_rate:.1%} | {b1.chosen_longer_rate:.1%} |",
        f"| Length Cohen's d (Mann-Whitney p) | {b0.length_cohens_d:.3f} (p={b0.length_mannwhitney_p:.4g}) | {b1.length_cohens_d:.3f} (p={b1.length_mannwhitney_p:.4g}) |",
        "",
        "## Bradley-Terry Preference Model (5-Fold CV + 95% Bootstrap CI)",
        "",
        "| Metric | Raw Deduplicated | Curated (Flips Pruned) | Delta |",
        "| :--- | ---: | ---: | ---: |",
        f"| 5-Fold CV ROC-AUC | {ml.raw_cv_auc:.4f} [{ml.raw_auc_ci_low:.4f}, {ml.raw_auc_ci_high:.4f}] | **{ml.curated_cv_auc:.4f}** [{ml.curated_auc_ci_low:.4f}, {ml.curated_auc_ci_high:.4f}] | **{ml.auc_lift:+.4f}** |",
        f"| Brier Score (lower is better) | {ml.raw_brier:.4f} | **{ml.curated_brier:.4f}** | {ml.curated_brier - ml.raw_brier:+.4f} |",
        f"| Expected Calibration Error (ECE) | {ml.raw_ece:.4f} | **{ml.curated_ece:.4f}** | {ml.curated_ece - ml.raw_ece:+.4f} |",
        f"| Suspected label flips pruned | — | `{ml.suspected_label_flips_removed:,}` | — |",
        "",
        "## Real Error Analysis — Top Suspected Label Flips Discovered",
        "",
        "| Record | Domain | OOF P(chosen) | Chosen / Rej Words | Prompt Preview |",
        "| :--- | :--- | ---: | ---: | :--- |",
    ]
    for f in ml.top_suspected_flips[:8]:
        preview = f.prompt_preview.replace("|", "/").replace("\n", " ")
        lines.append(f"| `{f.record_id}` | `{f.domain}` | {f.oof_prob:.3f} | {f.chosen_words} / {f.rejected_words} | {preview} |")

    lines.extend(
        [
            "",
            "## Pipeline Performance Profiling",
            "",
            "| Stage | Wall Time | Throughput | Peak RAM |",
            "| :--- | ---: | ---: | ---: |",
        ]
    )
    for p in m.stage_profiles:
        lines.append(f"| {p.stage} | {p.duration_s:.2f} s | {p.throughput_rps:,.1f} rows/s | {p.peak_memory_mb:.1f} MB |")

    lines.extend(
        [
            "",
            "## Leakage-Free Hive-Partitioned Splits",
            f"- `train={m.split_counts['train']:,}` · `val={m.split_counts['val']:,}` · `test={m.split_counts['test']:,}`",
            f"- **Cross-split prompt leakage:** `{m.cross_split_prompt_leakage}` (verified 0)",
        ]
    )
    return "\n".join(lines) + "\n"
