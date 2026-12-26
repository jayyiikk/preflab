from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from preflab.etl.generator import stable_prompt_hash


def split_and_export(
    df: pd.DataFrame,
    out_dir: Path,
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 42,
) -> tuple[dict[str, int], int, list[str]]:
    """Leakage-free cluster-grouped train/val/test split exported to Parquet + DPO-ready JSONL."""
    out_dir.mkdir(parents=True, exist_ok=True)
    groups = df["prompt_cluster"] if "prompt_cluster" in df.columns else df["prompt"].map(stable_prompt_hash)

    gss1 = GroupShuffleSplit(n_splits=1, test_size=val_size + test_size, random_state=seed)
    train_idx, temp_idx = next(gss1.split(df, groups=groups))
    train_df = df.iloc[train_idx].reset_index(drop=True)
    temp_df = df.iloc[temp_idx].reset_index(drop=True)

    rel_test = test_size / (val_size + test_size)
    temp_groups = temp_df["prompt_cluster"] if "prompt_cluster" in temp_df.columns else temp_df["prompt"].map(stable_prompt_hash)
    gss2 = GroupShuffleSplit(n_splits=1, test_size=rel_test, random_state=seed)
    val_idx, test_idx = next(gss2.split(temp_df, groups=temp_groups))
    val_df = temp_df.iloc[val_idx].reset_index(drop=True)
    test_df = temp_df.iloc[test_idx].reset_index(drop=True)

    # Explicit cross-split prompt-hash leakage check
    tr_h = set(train_df["prompt"].map(stable_prompt_hash))
    va_h = set(val_df["prompt"].map(stable_prompt_hash))
    te_h = set(test_df["prompt"].map(stable_prompt_hash))
    leakage = len((tr_h & va_h) | (tr_h & te_h) | (va_h & te_h))

    files: list[str] = []
    for name, part in (("train", train_df), ("val", val_df), ("test", test_df)):
        pq = out_dir / f"{name}.parquet"
        part.to_parquet(pq, index=False)
        files.append(str(pq))

        # Standard TRL / Axolotl / OpenRLHF DPO JSONL format
        jl = out_dir / f"dpo_{name}.jsonl"
        with jl.open("w", encoding="utf-8") as fh:
            for row in part.itertuples(index=False):
                fh.write(
                    json.dumps(
                        {"prompt": row.prompt, "chosen": row.chosen, "rejected": row.rejected, "domain": row.domain},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        files.append(str(jl))

    counts = {"train": len(train_df), "val": len(val_df), "test": len(test_df)}
    return counts, leakage, files
