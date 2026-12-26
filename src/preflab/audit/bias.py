from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from preflab.domain.models import BiasAuditReport


def audit_judge_bias(df: pd.DataFrame) -> BiasAuditReport:
    """Statistical audit of verbosity bias (Mann-Whitney U, Cohen's d, length deciles) & position bias."""
    n = len(df)
    if n == 0:
        return BiasAuditReport(
            n_pairs=0,
            mean_chosen_words=0.0,
            mean_rejected_words=0.0,
            median_chosen_words=0.0,
            median_rejected_words=0.0,
            chosen_longer_rate=0.0,
            length_cohens_d=0.0,
            length_mannwhitney_p=1.0,
            verbosity_bias_detected=False,
        )

    c_len = df["chosen"].astype(str).str.split().str.len().to_numpy(dtype=np.float64)
    r_len = df["rejected"].astype(str).str.split().str.len().to_numpy(dtype=np.float64)

    mean_c, mean_r = float(np.mean(c_len)), float(np.mean(r_len))
    med_c, med_r = float(np.median(c_len)), float(np.median(r_len))
    chosen_longer = float(np.mean(c_len > r_len))

    pooled_std = float(np.sqrt((np.var(c_len, ddof=1) + np.var(r_len, ddof=1)) / 2.0)) if n > 1 else 1.0
    cohens_d = (mean_c - mean_r) / pooled_std if pooled_std > 1e-9 else 0.0
    mw_p = float(stats.mannwhitneyu(c_len, r_len, alternative="two-sided").pvalue) if n > 1 else 1.0
    verbosity_flag = bool(mw_p < 0.01 and abs(cohens_d) >= 0.25)

    # Length-difference decile analysis
    diff = c_len - r_len
    deciles = []
    edges = np.quantile(diff, np.linspace(0, 1, 11))
    for i in range(10):
        lo, hi = float(edges[i]), float(edges[i + 1])
        mask = (diff >= lo) & (diff <= hi if i == 9 else diff < hi)
        cnt = int(mask.sum())
        deciles.append({"decile": i + 1, "min_diff": round(lo, 1), "max_diff": round(hi, 1), "count": cnt})

    # Position bias (only when position column exists)
    pos_a_rate: float | None = None
    binom_p: float | None = None
    pos_flag = False
    if "chosen_position" in df.columns and df["chosen_position"].notna().any():
        pos_series = df["chosen_position"].dropna().astype(str).str.upper()
        n_pos = len(pos_series)
        n_pos_a = int((pos_series == "A").sum())
        pos_a_rate = round(n_pos_a / max(n_pos, 1), 4)
        binom_p = round(float(stats.binomtest(n_pos_a, n_pos, p=0.5, alternative="two-sided").pvalue), 6)
        pos_flag = bool(binom_p < 0.01 and abs(pos_a_rate - 0.5) >= 0.08)

    swap_flip_rate: float | None = None
    if "swapped_agreement" in df.columns and df["swapped_agreement"].notna().any():
        valid_swaps = df["swapped_agreement"].dropna().astype(bool)
        swap_flip_rate = round(float((~valid_swaps).mean()), 4)

    return BiasAuditReport(
        n_pairs=n,
        mean_chosen_words=round(mean_c, 2),
        mean_rejected_words=round(mean_r, 2),
        median_chosen_words=round(med_c, 1),
        median_rejected_words=round(med_r, 1),
        chosen_longer_rate=round(chosen_longer, 4),
        length_cohens_d=round(cohens_d, 3),
        length_mannwhitney_p=float(f"{mw_p:.4g}"),
        verbosity_bias_detected=verbosity_flag,
        position_a_win_rate=pos_a_rate,
        position_binomial_p=binom_p,
        position_bias_detected=pos_flag,
        swap_flip_rate=swap_flip_rate,
        decile_win_rates=deciles,
    )


def filter_position_inconsistent(df: pd.DataFrame) -> pd.DataFrame:
    if "swapped_agreement" not in df.columns:
        return df.copy()
    mask = df["swapped_agreement"].fillna(True).astype(bool)
    return df[mask].reset_index(drop=True)
