from __future__ import annotations

import pandas as pd

from preflab.domain.models import ValidationSummary
from preflab.etl.generator import stable_prompt_hash
from preflab.etl.minhash_lsh import MinHashLSHDeduplicator


def clean_and_deduplicate(
    df: pd.DataFrame,
    jaccard_threshold: float = 0.80,
) -> tuple[pd.DataFrame, ValidationSummary]:
    """Validate schema contracts, drop empty/identical pairs, and run O(N) MinHash LSH deduplication."""
    raw_rows = len(df)
    work = df.copy()

    for col in ("prompt", "chosen", "rejected"):
        work[col] = work[col].fillna("").astype(str).str.strip()
    non_empty_mask = (work["prompt"] != "") & (work["chosen"] != "") & (work["rejected"] != "")
    dropped_empty = int((~non_empty_mask).sum())
    work = work[non_empty_mask].copy()

    ident_mask = work["chosen"].str.lower() == work["rejected"].str.lower()
    dropped_ident = int(ident_mask.sum())
    work = work[~ident_mask].copy()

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

    # O(N) MinHash + LSH Banding near-duplicate prompt deduplication
    lsh = MinHashLSHDeduplicator(num_perm=128, num_bands=16, jaccard_threshold=jaccard_threshold)
    keep_mask, cluster_ids, dropped_lsh = lsh.deduplicate(work["prompt"].tolist())
    work["prompt_cluster"] = cluster_ids
    work = work[keep_mask].reset_index(drop=True)

    summary = ValidationSummary(
        raw_rows=raw_rows,
        valid_rows=len(work),
        dropped_schema_or_empty=dropped_empty,
        dropped_identical_pairs=dropped_ident,
        dropped_exact_dups=dropped_exact,
        dropped_lsh_near_dups=dropped_lsh,
    )
    return work, summary
