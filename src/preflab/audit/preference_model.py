from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold

from preflab.domain.models import ModelLiftReport, SuspectedFlip


def _structural_diff(chosen: list[str], rejected: list[str]) -> csr_matrix:
    rows = []
    for c, r in zip(chosen, rejected):
        cw = max(1, len(c.split()))
        rw = max(1, len(r.split()))
        log_len_ratio = np.log(cw / rw)
        c_lines, r_lines = c.count("\n"), r.count("\n")
        c_code, r_code = int("```" in c), int("```" in r)
        c_bullets = c.count("\n- ") + c.count("\n1.")
        r_bullets = r.count("\n- ") + r.count("\n1.")
        rows.append([log_len_ratio, (c_lines - r_lines) / 10.0, float(c_code - r_code), (c_bullets - r_bullets) / 5.0])
    return csr_matrix(np.asarray(rows, dtype=np.float64))


def _build_pairwise_features(df: pd.DataFrame) -> tuple[csr_matrix, np.ndarray]:
    chosen = df["chosen"].tolist()
    rejected = df["rejected"].tolist()
    vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True, max_features=6000)
    mat = vec.fit_transform(chosen + rejected)
    n = len(df)
    tfidf_diff = mat[:n] - mat[n:]
    struct_diff = _structural_diff(chosen, rejected)
    full_diff = hstack([tfidf_diff, struct_diff]).tocsr()

    signs = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
    X_signed = full_diff.multiply(signs[:, None]).tocsr()
    y = (signs > 0).astype(np.int32)
    return X_signed, y


def _bootstrap_auc_ci(y: np.ndarray, probs: np.ndarray, n_boot: int = 200, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(y)
    aucs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y[idx])) < 2:
            continue
        aucs.append(float(roc_auc_score(y[idx], probs[idx])))
    return round(float(np.percentile(aucs, 2.5)), 4), round(float(np.percentile(aucs, 97.5)), 4)


def _expected_calibration_error(y: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for i in range(n_bins):
        mask = (probs >= bins[i]) & (probs <= bins[i + 1] if i == n_bins - 1 else probs < bins[i + 1])
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        ece += (cnt / n) * abs(float(np.mean(y[mask])) - float(np.mean(probs[mask])))
    return round(ece, 4)


def _oof_eval(df: pd.DataFrame, n_splits: int = 5) -> dict[str, object]:
    X, y = _build_pairwise_features(df)
    n = len(df)
    skf = StratifiedKFold(n_splits=min(n_splits, max(2, n // 2)), shuffle=True, random_state=42)
    oof_raw = np.zeros(n, dtype=np.float64)
    for tr, va in skf.split(X, y):
        clf = LogisticRegression(C=1.5, max_iter=500, random_state=42)
        clf.fit(X[tr], y[tr])
        oof_raw[va] = clf.predict_proba(X[va])[:, 1]

    auc = round(float(roc_auc_score(y, oof_raw)), 4)
    ci_lo, ci_hi = _bootstrap_auc_ci(y, oof_raw)
    brier = round(float(brier_score_loss(y, oof_raw)), 4)
    ece = _expected_calibration_error(y, oof_raw)
    fpr, tpr, _ = roc_curve(y, oof_raw)
    p_chosen_wins = np.where(y == 1, oof_raw, 1.0 - oof_raw)
    return {
        "y": y,
        "oof_raw": oof_raw,
        "p_chosen_wins": p_chosen_wins,
        "auc": auc,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "brier": brier,
        "ece": ece,
        "fpr": fpr,
        "tpr": tpr,
    }


def detect_and_prune_label_flips(
    df: pd.DataFrame,
    flip_prob_threshold: float = 0.25,
) -> tuple[pd.DataFrame, ModelLiftReport, dict[str, object]]:
    """Confident-learning style OOF Bradley-Terry flip pruning with Bootstrap 95% CI, Brier & ECE."""
    raw_ev = _oof_eval(df)
    work = df.copy()
    work["oof_pref_prob"] = np.round(raw_ev["p_chosen_wins"], 4)

    # Capture top 10 lowest-confidence suspected mislabeled pairs for real Error Analysis
    flips_df = work.sort_values("oof_pref_prob", ascending=True).head(10)
    top_flips = [
        SuspectedFlip(
            record_id=str(r.record_id),
            domain=str(r.domain),
            oof_prob=float(r.oof_pref_prob),
            chosen_words=len(str(r.chosen).split()),
            rejected_words=len(str(r.rejected).split()),
            prompt_preview=" ".join(str(r.prompt).split())[:110],
        )
        for r in flips_df.itertuples(index=False)
    ]

    keep_mask = work["oof_pref_prob"] >= flip_prob_threshold
    removed = int((~keep_mask).sum())
    curated = work[keep_mask].reset_index(drop=True)
    cur_ev = _oof_eval(curated)

    report = ModelLiftReport(
        raw_cv_auc=raw_ev["auc"],
        raw_auc_ci_low=raw_ev["ci_lo"],
        raw_auc_ci_high=raw_ev["ci_hi"],
        raw_brier=raw_ev["brier"],
        raw_ece=raw_ev["ece"],
        curated_cv_auc=cur_ev["auc"],
        curated_auc_ci_low=cur_ev["ci_lo"],
        curated_auc_ci_high=cur_ev["ci_hi"],
        curated_brier=cur_ev["brier"],
        curated_ece=cur_ev["ece"],
        auc_lift=round(float(cur_ev["auc"]) - float(raw_ev["auc"]), 4),
        suspected_label_flips_removed=removed,
        top_suspected_flips=top_flips,
    )
    return curated, report, {"raw": raw_ev, "curated": cur_ev}
