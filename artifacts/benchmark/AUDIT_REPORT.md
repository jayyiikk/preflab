# PrefLab Data Engineering & Bias Audit — `synthetic-500-dpo`

## 1. ETL Schema & Deduplication Funnel
- **Raw input rows:** `500`
- **Dropped (empty / schema violation):** `10`
- **Dropped (identical chosen == rejected):** `10`
- **Dropped (exact duplicates):** `30`
- **Dropped (semantic near-duplicates):** `17`
- **Clean deduplicated rows:** `433`

## 2. Statistical Judge-Bias Audit (Before vs. After Curation)

| Diagnostic | Before Curation | After Curation |
| :--- | ---: | ---: |
| Pairs evaluated | 433 | 309 |
| Chosen longer rate | 69.0% | 73.1% |
| Length Cohen's d (Mann-Whitney p) | 1.584 (p=0) | 2.233 (p=0) |
| Position A win rate (Binomial p) | 76.2% (p=0) | 70.2% (p=0) |
| Position-swap flip rate | 22.2% | 0.0% |

## 3. Bradley-Terry Preference Model Lift
- **Raw 5-fold CV ROC-AUC:** `0.9156`
- **Curated 5-fold CV ROC-AUC:** `1.0000` (**`+0.0844` lift**)
- **Suspected label flips pruned:** `28`

## 4. Leakage-Free Exported Splits
- **Counts:** `train=216`, `val=46`, `test=47`
- **Cross-split prompt leakage:** `0` (verified 0)
