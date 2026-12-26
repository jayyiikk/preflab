from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from preflab.domain.models import BiasAuditReport


def audit_judge_bias(df: pd.DataFrame) -> BiasAuditReport:
    """Statistical audit of verbosity bias (Mann-Whitney U + Cohen's d) and position bias (Binomial test)."""
    n = len(df)
    if n == 0:
        return BiasAuditReport(
            n_pairs=0,
            mean_chosen_words=0.0,
            mean_rejected_words=0.0,
            chosen_longer_rate=0.0,
            length_cohens_d=0.0,
            length_mannwhitney_p=1.0,
            verbosity_bias_detected=False,
            position_a_win_rate=0.5,
            position_binomial_p=1.0,
            position_bias_detected=False,
            swap_flip_rate=None,
        )

    c_len = df["chosen"].astype(str).str.split().str.len().to_numpy(dtype=np.float64)
    r_len = df["rejected"].astype(str).str.split().str.len().to_numpy(dtype=np.float64)

    mean_c = float(np.mean(c_len))
    mean_r = float(np.mean(r_len))
    chosen_longer = float(np.mean(c_len > r_len))

    pooled_std = float(np.sqrt((np.var(c_len, ddof=1) + np.var(r_len, ddof=1)) / 2.0)) if n > 1 else 1.0
    cohens_d = (mean_c - mean_r) / pooled_std if pooled_std > 1e-9 else 0.0
    mw_p = float(stats.mannwhitneyu(c_len, r_len, alternative="two-sided").pvalue) if n > 1 else 1.0
    verbosity_flag = bool(mw_p < 0.01 and abs(cohens_d) >= 0.5)

    # Position bias (two-sided exact binomial test against H0: p = 0.5)
    pos_series = df.get("chosen_position", pd.Series(["A"] * n)).astype(str).str.upper()
    n_pos_a = int((pos_series == "A").sum())
    pos_a_rate = n_pos_a / n
    binom_p = float(stats.binomtest(n_pos_a, n, p=0.5, alternative="two-sided").pvalue)
    position_flag = bool(binom_p < 0.01 and abs(pos_a_rate - 0.5) >= 0.08)

    swap_flip_rate: float | None = None
    if "swapped_agreement" in df.columns and df["swapped_agreement"].notna().any():
        valid_swaps = df["swapped_agreement"].dropna().astype(bool)
        swap_flip_rate = round(float((~valid_swaps).mean()), 4)

    return BiasAuditReport(
        n_pairs=n,
        mean_chosen_words=round(mean_c, 2),
        mean_rejected_words=round(mean_r, 2),
        chosen_longer_rate=round(chosen_longer, 4),
        length_cohens_d=round(cohens_d, 3),
        length_mannwhitney_p=round(mw_p, 6),
        verbosity_bias_detected=verbosity_flag,
        position_a_win_rate=round(pos_a_rate, 4),
        position_binomial_p=round(binom_p, 6),
        position_bias_detected=position_flag,
        swap_flip_rate=swap_flip_rate,
    )


def filter_position_inconsistent(df: pd.DataFrame) -> pd.DataFrame:
    """Drop pairs where the judge flipped its verdict under A/B position swap."""
    if "swapped_agreement" not in df.columns:
        return df.copy()
    mask = df["swapped_agreement"].fillna(True).astype(bool)
    return df[mask].reset_index(drop=True)
