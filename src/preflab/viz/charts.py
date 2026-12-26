from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve

from preflab.domain.models import PipelineManifest

PALETTE = {"canvas": "#faf8f4", "ink": "#161614", "muted": "#6f6d65", "forest": "#1b6b4f", "clay": "#c86442", "slate": "#2b4c7e"}


def _style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor(PALETTE["canvas"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#c9c5bc")
    ax.spines["bottom"].set_color("#c9c5bc")
    ax.tick_params(colors=PALETTE["muted"], labelsize=9.5)
    ax.grid(True, linestyle="--", alpha=0.35, color="#b8b3a8")


def generate_audit_figures(
    clean_df: pd.DataFrame,
    manifest: PipelineManifest,
    eval_curves: dict[str, object],
    fig_dir: Path,
) -> list[str]:
    """Generate 3 publication-grade 300-DPI Matplotlib figures for README and audit review."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []

    # 1. Verbosity Bias Distribution
    c_len = np.clip(clean_df["chosen"].astype(str).str.split().str.len().to_numpy(), 1, 600)
    r_len = np.clip(clean_df["rejected"].astype(str).str.split().str.len().to_numpy(), 1, 600)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), facecolor=PALETTE["canvas"])
    _style_ax(ax1)
    _style_ax(ax2)

    ax1.hist(c_len, bins=35, alpha=0.65, color=PALETTE["forest"], label=f"Chosen (med={manifest.bias_before.median_chosen_words:.0f}w)")
    ax1.hist(r_len, bins=35, alpha=0.55, color=PALETTE["clay"], label=f"Rejected (med={manifest.bias_before.median_rejected_words:.0f}w)")
    ax1.set_title("Response Length Distribution (Words, Capped @ 600)", fontsize=11, fontweight="bold", color=PALETTE["ink"])
    ax1.set_xlabel("Word Count", color=PALETTE["ink"])
    ax1.set_ylabel("Pairs", color=PALETTE["ink"])
    ax1.legend(frameon=False, fontsize=9)

    diff = c_len - r_len
    ax2.hist(diff, bins=40, color=PALETTE["slate"], alpha=0.78)
    ax2.axvline(0, color=PALETTE["clay"], linestyle="--", linewidth=1.6, label="Equal length (0)")
    ax2.set_title(f"Length Delta (Chosen − Rejected) · Cohen's d = {manifest.bias_before.length_cohens_d:.3f}", fontsize=11, fontweight="bold", color=PALETTE["ink"])
    ax2.set_xlabel("Word Difference", color=PALETTE["ink"])
    ax2.legend(frameon=False, fontsize=9)

    fig.tight_layout()
    p1 = fig_dir / "01_verbosity_bias.png"
    fig.savefig(p1, dpi=220, facecolor=PALETTE["canvas"])
    plt.close(fig)
    paths.append(str(p1))

    # 2. ROC Curve + Calibration Curve (Before vs After Curation)
    raw_ev = eval_curves["raw"]
    cur_ev = eval_curves["curated"]
    ml = manifest.model_lift
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), facecolor=PALETTE["canvas"])
    _style_ax(ax1)
    _style_ax(ax2)

    ax1.plot(raw_ev["fpr"], raw_ev["tpr"], color=PALETTE["clay"], lw=2.0, label=f"Raw AUC={ml.raw_cv_auc:.3f} [{ml.raw_auc_ci_low:.3f}, {ml.raw_auc_ci_high:.3f}]")
    ax1.plot(cur_ev["fpr"], cur_ev["tpr"], color=PALETTE["forest"], lw=2.4, label=f"Curated AUC={ml.curated_cv_auc:.3f} [{ml.curated_auc_ci_low:.3f}, {ml.curated_auc_ci_high:.3f}]")
    ax1.plot([0, 1], [0, 1], "--", color="#9c988e", lw=1.1)
    ax1.set_title("5-Fold CV Bradley-Terry ROC Curve (95% Bootstrap CI)", fontsize=10.5, fontweight="bold", color=PALETTE["ink"])
    ax1.set_xlabel("False Positive Rate", color=PALETTE["ink"])
    ax1.set_ylabel("True Positive Rate", color=PALETTE["ink"])
    ax1.legend(frameon=False, fontsize=8.5, loc="lower right")

    prob_true_r, prob_pred_r = calibration_curve(raw_ev["y"], raw_ev["oof_raw"], n_bins=10)
    prob_true_c, prob_pred_c = calibration_curve(cur_ev["y"], cur_ev["oof_raw"], n_bins=10)
    ax2.plot([0, 1], [0, 1], "--", color="#9c988e", lw=1.1, label="Perfect calibration")
    ax2.plot(prob_pred_r, prob_true_r, "o-", color=PALETTE["clay"], lw=1.8, label=f"Raw (ECE={ml.raw_ece:.3f}, Brier={ml.raw_brier:.3f})")
    ax2.plot(prob_pred_c, prob_true_c, "s-", color=PALETTE["forest"], lw=2.0, label=f"Curated (ECE={ml.curated_ece:.3f}, Brier={ml.curated_brier:.3f})")
    ax2.set_title("Reliability / Probability Calibration Curve", fontsize=10.5, fontweight="bold", color=PALETTE["ink"])
    ax2.set_xlabel("Mean Predicted Probability", color=PALETTE["ink"])
    ax2.set_ylabel("Observed Fraction Positive", color=PALETTE["ink"])
    ax2.legend(frameon=False, fontsize=8.5, loc="lower right")

    fig.tight_layout()
    p2 = fig_dir / "02_roc_and_calibration.png"
    fig.savefig(p2, dpi=220, facecolor=PALETTE["canvas"])
    plt.close(fig)
    paths.append(str(p2))

    # 3. ETL Funnel & Stage Profiling
    v = manifest.validation
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), facecolor=PALETTE["canvas"])
    _style_ax(ax1)
    _style_ax(ax2)

    stages = ["Raw Parquet", "Valid Schema", "Exact Dedup", "LSH Dedup", "Flip-Pruned"]
    counts = [
        v.raw_rows,
        v.raw_rows - v.dropped_schema_or_empty - v.dropped_identical_pairs,
        v.raw_rows - v.dropped_schema_or_empty - v.dropped_identical_pairs - v.dropped_exact_dups,
        v.valid_rows,
        sum(manifest.split_counts.values()),
    ]
    bars = ax1.barh(stages[::-1], counts[::-1], color=[PALETTE["forest"], PALETTE["slate"], PALETTE["slate"], PALETTE["clay"], "#8c8980"])
    ax1.set_title("Enterprise Data Curation Funnel", fontsize=11, fontweight="bold", color=PALETTE["ink"])
    ax1.set_xlabel("Preference Pairs", color=PALETTE["ink"])
    for bar, val in zip(bars, counts[::-1]):
        ax1.text(val + max(counts) * 0.012, bar.get_y() + bar.get_height() / 2, f"{val:,}", va="center", fontsize=9, color=PALETTE["ink"])

    if manifest.stage_profiles:
        p_names = [s.stage for s in manifest.stage_profiles]
        p_durs = [s.duration_s for s in manifest.stage_profiles]
        ax2.barh(p_names[::-1], p_durs[::-1], color=PALETTE["forest"], alpha=0.85)
        ax2.set_title("Stage Wall-Clock Runtime (Seconds)", fontsize=11, fontweight="bold", color=PALETTE["ink"])
        ax2.set_xlabel("Seconds", color=PALETTE["ink"])

    fig.tight_layout()
    p3 = fig_dir / "03_etl_funnel_and_profiling.png"
    fig.savefig(p3, dpi=220, facecolor=PALETTE["canvas"])
    plt.close(fig)
    paths.append(str(p3))

    return paths
