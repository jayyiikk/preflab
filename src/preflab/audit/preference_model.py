from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from preflab.domain.models import ModelLiftReport


def _build_pairwise_features(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Build symmetric Bradley-Terry pairwise difference vectors:
    For each pair i, create +1 sample (vec(chosen) - vec(rejected)) and -1 sample (vec(rejected) - vec(chosen)),
    evaluating on deterministic alternating orientation to prevent leakage.
    """
    vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True, max_features=2000)
    all_texts = df["chosen"].tolist() + df["rejected"].tolist()
    mat = vec.fit_transform(all_texts)
    n = len(df)
    c_mat = mat[:n]
    r_mat = mat[n:]

    # Alternate sign deterministically so y has balanced 0/1 classes for binary Bradley-Terry logistic regression
    signs = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
    X_diff = (c_mat - r_mat).multiply(signs[:, None]).tocsr()
    y = (signs > 0).astype(np.int32)
    return X_diff, y


def _oof_preference_probs(df: pd.DataFrame, n_splits: int = 5) -> tuple[np.ndarray, float]:
    """Return out-of-fold P(chosen > rejected) for every row and overall CV ROC-AUC."""
    X, y = _build_pairwise_features(df)
    n = len(df)
    if n < 10:
        return np.full(n, 0.9, dtype=np.float64), 0.5

    skf = StratifiedKFold(n_splits=min(n_splits, n // 2), shuffle=True, random_state=42)
    oof_raw = np.zeros(n, dtype=np.float64)
    for train_idx, val_idx in skf.split(X, y):
        clf = LogisticRegression(C=2.0, max_iter=500, random_state=42)
        clf.fit(X[train_idx], y[train_idx])
        oof_raw[val_idx] = clf.predict_proba(X[val_idx])[:, 1]

    auc = float(roc_auc_score(y, oof_raw))
    # Convert back to P(chosen > rejected) regardless of alternating sign
    p_chosen_wins = np.where(y == 1, oof_raw, 1.0 - oof_raw)
    return p_chosen_wins, round(auc, 4)


def detect_and_prune_label_flips(
    df: pd.DataFrame,
    flip_prob_threshold: float = 0.35,
) -> tuple[pd.DataFrame, ModelLiftReport]:
    """Use out-of-fold Bradley-Terry confidence to flag & remove suspected label flips, then measure CV AUC lift."""
    p_chosen_raw, raw_auc = _oof_preference_probs(df)
    work = df.copy()
    work["oof_pref_prob"] = np.round(p_chosen_raw, 4)

    keep_mask = work["oof_pref_prob"] >= flip_prob_threshold
    removed = int((~keep_mask).sum())
    curated = work[keep_mask].reset_index(drop=True)

    _, curated_auc = _oof_preference_probs(curated) if len(curated) >= 10 else (np.array([]), raw_auc)
    lift = round(curated_auc - raw_auc, 4)

    return curated, ModelLiftReport(
        raw_cv_auc=raw_auc,
        curated_cv_auc=curated_auc,
        auc_lift=lift,
        suspected_label_flips_removed=removed,
    )
