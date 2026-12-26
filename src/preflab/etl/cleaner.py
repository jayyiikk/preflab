from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from preflab.domain.models import ValidationSummary
from preflab.etl.generator import stable_prompt_hash


def clean_and_deduplicate(
    df: pd.DataFrame,
    semantic_dup_threshold: float = 0.88,
) -> tuple[pd.DataFrame, ValidationSummary]:
    """Validate schema contracts, drop empty/identical pairs, and remove exact + TF-IDF semantic near-duplicates."""
    raw_rows = len(df)
    work = df.copy()

    # 1. Schema & non-empty contract
    for col in ("prompt", "chosen", "rejected"):
        work[col] = work[col].fillna("").astype(str).str.strip()
    non_empty_mask = (work["prompt"] != "") & (work["chosen"] != "") & (work["rejected"] != "")
    dropped_empty = int((~non_empty_mask).sum())
    work = work[non_empty_mask].copy()

    # 2. Identical chosen == rejected pairs (zero preference signal)
    ident_mask = work["chosen"].str.lower() == work["rejected"].str.lower()
    dropped_ident = int(ident_mask.sum())
    work = work[~ident_mask].copy()

    # 3. Exact normalized prompt + chosen/rejected deduplication
    work["_exact_key"] = (
        work["prompt"].map(stable_prompt_hash)
        + "|"
        + work["chosen"].map(stable_prompt_hash)
        + "|"
        + work["rejected"].map(stable_prompt_hash)
    )
    before_exact = len(work)
    work = work.drop_duplicates(subset=["_exact_key"], keep="first").drop(columns=["_exact_key"]).reset_index(drop=True)
    dropped_exact = before_exact - len(work)

    # 4. Semantic prompt near-duplicate clustering (vectorized TF-IDF cosine matrix)
    dropped_sem = 0
    if len(work) > 1:
        vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True, max_features=3000)
        mat = vec.fit_transform(work["prompt"].tolist())
        sim_mat = (mat @ mat.T).toarray()
        np.fill_diagonal(sim_mat, 0.0)

        keep_mask = np.ones(len(work), dtype=bool)
        cluster_ids = np.arange(len(work), dtype=np.int32)
        for i in range(len(work)):
            if not keep_mask[i]:
                continue
            dups = np.where(sim_mat[i, i + 1 :] >= semantic_dup_threshold)[0] + (i + 1)
            for j in dups:
                if keep_mask[j]:
                    keep_mask[j] = False
                    cluster_ids[j] = cluster_ids[i]
                    dropped_sem += 1
        work["prompt_cluster"] = cluster_ids
        work = work[keep_mask].reset_index(drop=True)
    else:
        work["prompt_cluster"] = np.arange(len(work), dtype=np.int32)

    summary = ValidationSummary(
        raw_rows=raw_rows,
        valid_rows=len(work),
        dropped_schema_or_empty=dropped_empty,
        dropped_identical_pairs=dropped_ident,
        dropped_exact_dups=dropped_exact,
        dropped_semantic_dups=dropped_sem,
    )
    return work, summary
