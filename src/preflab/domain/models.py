from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field


class StageProfile(BaseModel):
    stage: str
    duration_s: float
    rows_in: int
    rows_out: int
    throughput_rps: float
    peak_memory_mb: float


class ValidationSummary(BaseModel):
    raw_rows: int
    valid_rows: int
    dropped_schema_or_empty: int
    dropped_identical_pairs: int
    dropped_exact_dups: int
    dropped_lsh_near_dups: int


class BiasAuditReport(BaseModel):
    n_pairs: int
    mean_chosen_words: float
    mean_rejected_words: float
    median_chosen_words: float
    median_rejected_words: float
    chosen_longer_rate: float
    length_cohens_d: float
    length_mannwhitney_p: float
    verbosity_bias_detected: bool
    position_a_win_rate: float | None = None
    position_binomial_p: float | None = None
    position_bias_detected: bool = False
    swap_flip_rate: float | None = None
    decile_win_rates: list[dict[str, Any]] = Field(default_factory=list)


class SuspectedFlip(BaseModel):
    record_id: str
    domain: str
    oof_prob: float
    chosen_words: int
    rejected_words: int
    prompt_preview: str


class ModelLiftReport(BaseModel):
    raw_cv_auc: float
    raw_auc_ci_low: float
    raw_auc_ci_high: float
    raw_brier: float
    raw_ece: float
    curated_cv_auc: float
    curated_auc_ci_low: float
    curated_auc_ci_high: float
    curated_brier: float
    curated_ece: float
    auc_lift: float
    suspected_label_flips_removed: int
    top_suspected_flips: list[SuspectedFlip] = Field(default_factory=list)


class PipelineManifest(BaseModel):
    dataset_name: str
    source: str = "local"
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    validation: ValidationSummary
    bias_before: BiasAuditReport
    bias_after: BiasAuditReport
    model_lift: ModelLiftReport
    split_counts: dict[str, int]
    cross_split_prompt_leakage: int
    stage_profiles: list[StageProfile] = Field(default_factory=list)
    output_files: list[str] = Field(default_factory=list)
    figures: list[str] = Field(default_factory=list)
