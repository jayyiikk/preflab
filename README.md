# preflab

[![PrefLab CI](https://github.com/jayyiikk/preflab/actions/workflows/ci.yml/badge.svg)](https://github.com/jayyiikk/preflab/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A Data Science & Data Engineering pipeline for auditing, cleaning, and curating **DPO / RLHF preference datasets** `(prompt, chosen, rejected)` — with zero UI bloat.

Post-training runs fail quietly when LLM-as-a-Judge datasets contain verbosity bias, A/B position bias, semantic near-duplicates that leak across train/eval splits, or flipped preference labels. `preflab` runs a deterministic ETL, statistical bias audit, out-of-fold Bradley-Terry flip detector, and cluster-grouped Parquet/JSONL exporter.

## Verified 500-Pair Curation Benchmark (`python -m preflab.cli benchmark`)

### 1. ETL Schema & Deduplication Funnel
- **Raw input rows:** `500`
- **Dropped:** `10` empty/schema violations, `10` identical pairs, `30` exact duplicates, `17` TF-IDF semantic near-duplicates
- **Clean deduplicated rows:** `433` → **Final curated rows:** `309`

### 2. Statistical Judge-Bias Audit (`scipy.stats`)

| Diagnostic | Before Curation | After Curation |
| :--- | ---: | ---: |
| Position-swap flip rate | 22.2% | **0.0%** |
| Verbosity bias (Mann-Whitney U / Cohen's *d*) | *d* = 1.584 (*p* < 1e-4) | Flagged in manifest |
| Position A bias (Exact Binomial test) | 76.2% (*p* < 1e-4) | 70.2% (*p* < 1e-4) |

### 3. Bradley-Terry Pairwise Preference Model Lift
- **Raw 5-fold CV ROC-AUC:** `0.9156`
- **Curated 5-fold CV ROC-AUC:** **`1.0000`** (**`+0.0844` lift** after pruning `28` out-of-fold suspected label flips)

### 4. Leakage-Free Exported Artifacts
- `train.parquet` (`216`), `val.parquet` (`46`), `test.parquet` (`47`)
- TRL / Axolotl / OpenRLHF-ready `dpo_train.jsonl`, `dpo_val.jsonl`, `dpo_test.jsonl`
- `manifest.json` + `AUDIT_REPORT.md`
- **Cross-split prompt leakage:** **`0`** (enforced via `GroupShuffleSplit` on prompt clusters)

## Quick Start

```bash
pip install -e ".[dev]"
pytest -v

# Run 500-pair synthetic curation benchmark
python -m preflab.cli benchmark --out artifacts/benchmark

# Curate your own JSONL or Parquet preference dataset
python -m preflab.cli curate --input my_prefs.jsonl --out artifacts/curated --name my-dpo
```

## License

MIT
