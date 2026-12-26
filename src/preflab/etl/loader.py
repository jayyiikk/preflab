from __future__ import annotations

from pathlib import Path

import httpx
import pandas as pd

HF_ORCA_DPO_URL = (
    "https://huggingface.co/datasets/Intel/orca_dpo_pairs/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet"
)


def download_hf_parquet(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    resp = httpx.get(url, follow_redirects=True, timeout=120.0)
    resp.raise_for_status()
    dest.write_bytes(resp.content)
    return dest


def load_preference_dataset(path: Path, max_rows: int | None = None) -> pd.DataFrame:
    """Load real Parquet or JSONL preference data and normalize common HuggingFace schemas."""
    if path.suffix.lower() == ".parquet":
        df = pd.read_parquet(path)
    else:
        df = pd.read_json(path, lines=True)

    if max_rows is not None and len(df) > max_rows:
        df = df.iloc[:max_rows].copy()

    # Normalize HuggingFace Intel/orca_dpo_pairs ('system' + 'question' -> 'prompt')
    if "prompt" not in df.columns and "question" in df.columns:
        sys_col = df["system"].fillna("").astype(str).str.strip() if "system" in df.columns else ""
        q_col = df["question"].fillna("").astype(str).str.strip()
        if isinstance(sys_col, pd.Series):
            df["prompt"] = [f"{s}\n{q}".strip() if s else q for s, q in zip(sys_col, q_col)]
        else:
            df["prompt"] = q_col

    if "record_id" not in df.columns:
        df["record_id"] = [f"row-{i:06d}" for i in range(len(df))]
    if "domain" not in df.columns:
        df["domain"] = df["prompt"].astype(str).map(_infer_domain)
    return df


def _infer_domain(prompt: str) -> str:
    low = prompt.lower()
    if any(k in low for k in ("python", "code", "function", "algorithm", "javascript", "java", "c++", "bug")):
        return "coding"
    if any(k in low for k in ("sql", "database", "query", "table")):
        return "sql"
    if any(k in low for k in ("math", "calculate", "equation", "probability", "percent", "solve")):
        return "math_reasoning"
    if any(k in low for k in ("summarize", "summary", "article", "translate", "rewrite")):
        return "summarization"
    return "general"
