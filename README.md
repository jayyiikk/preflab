# preflab

[![PrefLab CI](https://github.com/jayyiikk/preflab/actions/workflows/ci.yml/badge.svg)](https://github.com/jayyiikk/preflab/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A Data Science & Data Engineering pipeline for auditing, deduplicating, and curating **real-world DPO / RLHF preference datasets** (`prompt`, `chosen`, `rejected`) at scale.

Built around **`O(N)` MinHash + LSH banding**, **PyArrow Hive-partitioned Parquet**, **non-parametric statistical bias auditing (`scipy.stats`)**, **5-fold CV Bradley-Terry preference modeling with 95% Bootstrap CIs & ECE calibration**, and stage-by-stage wall-clock & peak-RAM profiling.

---

## Real-World Audit Findings: `Intel/orca_dpo_pairs` (12,859 Real Pairs)

Running `python -m preflab.cli run-orca` on the complete **12,859-row** HuggingFace `Intel/orca_dpo_pairs` dataset (19.1 MB Parquet) uncovers three concrete, non-obvious data quality findings:

### 1. Real Near-Duplicates & Identical Pairs Found in the Wild
- **Raw rows:** `12,859` → **Deduplicated (`O(N)` MinHash LSH, 128 perm / 16 bands):** `12,176` → **Final curated:** `12,123`
- **Removed:** **`681`** near-duplicate prompt clusters (`5.3%` of the public dataset) + **`2`** identical `chosen == rejected` pairs.
- **Cross-split prompt leakage:** **`0`** across `train` (`8,486`), `val` (`1,818`), and `test` (`1,819`) via cluster-grouped `GroupShuffleSplit`.

![ETL Curation Funnel and Stage Profiling](docs/figures/03_etl_funnel_and_profiling.png)

### 2. Significant Reverse-Verbosity Bias (*Cohen's d = -0.534, p < 1e-300*)
Contrary to the common assumption that `chosen` completions are always longer, `Intel/orca_dpo_pairs` exhibits strong **brevity bias** (`chosen` median = **73 words** vs. `rejected` median = **151 words**; `chosen` is longer in only **18.8%** of pairs).

![Response Length Distribution and Verbosity Bias](docs/figures/01_verbosity_bias.png)

### 3. Bradley-Terry Preference Model, Calibration & Honest Error Analysis
| Metric | Raw Deduplicated (12,176) | Curated (12,123) | Delta |
| :--- | ---: | ---: | ---: |
| **5-Fold CV ROC-AUC (95% Bootstrap CI)** | `0.9975` `[0.9969, 0.9979]` | **`0.9985`** `[0.9982, 0.9989]` | **`+0.0010`** |
| **Brier Score** *(lower is better)* | `0.0226` | **`0.0205`** | `-0.0021` |
| **Expected Calibration Error (ECE)** | `0.0449` | **`0.0446`** | `-0.0003` |
| **Low-Confidence Outliers Flagged** | — | `53` | — |

![ROC Curve and Reliability Calibration Diagram](docs/figures/02_roc_and_calibration.png)

> **Critical Data Science Insight (Spurious Length Shortcut):**  
> Inspecting the top flagged outliers (`row-007342`: 405 vs. 19 words; `row-011447`: 365 vs. 37 words) reveals that many low-OOF-probability pairs occur when the prompt explicitly requests *"generate a detailed and long answer"*. Because the dataset has strong brevity bias (`d = -0.534`), a naive length-aware reward model exploits brevity as a shortcut and mis-scores legitimate long answers. **Takeaway:** DPO training on `Intel/orca_dpo_pairs` requires length-controlled reward modeling or length-stratified sampling—not blind flip deletion.

---

## V3 Multi-Dataset Cross-Transfer Audit (`173,659` Real Preference Pairs)

Running `python -m preflab.cli cross-audit` streams the full **160,800-row `Anthropic/hh-rlhf`** human preference corpus alongside **12,859 `Intel/orca_dpo_pairs`** rows (`173,659` pairs total in `13.1s`) for full-corpus bias/duplicate auditing, then evaluates linear bag-of-words Bradley-Terry transfer (using a 20,000-row sample of HH-RLHF for fast modeling) to show how **opposing directional length biases degrade zero-shot linear transfer**.

| Dataset | Rows Audited | Exact Dups | Identical Pairs | Chosen vs. Rejected Median | Chosen Longer | Cohen's *d* |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Anthropic/hh-rlhf`** | `160,800` | `1,159` | `740` | `40w` vs. `36w` | `50.9%` | **`+0.0559`** |
| **`Intel/orca_dpo_pairs`** | `12,859` | `307` | `0` | `74w` vs. `152w` | `19.4%` | **`-0.5230`** *(pre-dedup; `-0.534` post-dedup)* |

**Zero-Shot Bradley-Terry Transfer Matrix (ROC-AUC):**
- `Train HH-RLHF → Test HH-RLHF`: `0.5580` (in-domain) · `Train HH-RLHF → Test Orca-DPO`: **`0.4524`** *(worse than random due to opposing length bias)*
- `Train Orca-DPO → Test Orca-DPO`: `0.9957` (in-domain) · `Train Orca-DPO → Test HH-RLHF`: **`0.4914`** *(complete collapse to random — proving the `0.9957` in-domain score is largely dataset-specific style/brevity shortcuts)*

![Multi-Dataset Length Bias and Zero-Shot Transfer Collapse](docs/figures/04_cross_dataset_bias_and_transfer.png)

Auto-generated HuggingFace-ready Dataset Card: [docs/DATASET_CARD.md](docs/DATASET_CARD.md).

---

## Pipeline Performance Profiling (12,859 Real Rows, Single Machine)

| Stage | Wall Time | Throughput | Peak Traced RAM |
| :--- | ---: | ---: | ---: |
| 1. Schema + `O(N)` MinHash LSH | 26.69 s | 481.8 rows/s | 60.5 MB |
| 2. Statistical Bias Audit | 2.28 s | 5,348.0 rows/s | 127.6 MB |
| 3. Bradley-Terry 5-Fold CV + Bootstrap CI | 45.52 s | 267.5 rows/s | 309.9 MB |
| 4. Hive-Partitioned Parquet + DPO JSONL | 2.63 s | 4,603.6 rows/s | 12.1 MB |

## Quick Start

```bash
pip install -e ".[dev]"
pytest -v

# Download and audit the complete 12,859-row Intel/orca_dpo_pairs dataset from HuggingFace
python -m preflab.cli run-orca --out artifacts/orca_dpo --figures docs/figures

# Or run on any local Parquet / JSONL preference dataset
python -m preflab.cli curate --input my_data.parquet --out artifacts/curated --figures docs/figures
```

Outputs Hive-partitioned Parquet (`parquet/split=train|val|test/part-000.parquet`), TRL/Axolotl-ready DPO JSONL (`dpo_train.jsonl`), `manifest.json`, `AUDIT_REPORT.md`, and 3 analytical figures.

## License

MIT
