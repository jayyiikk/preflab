from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field


class PreferenceRecord(BaseModel):
    record_id: str
    prompt: str
    chosen: str
    rejected: str
    domain: str = "general"
    judge_model: str = "unknown"
    chosen_position: str = "A"  # "A" or "B" in pairwise judge presentation
    swapped_agreement: bool | None = None  # Did judge agree when A/B swapped?
    metadata: dict[str, Any] = Field(default_factory=dict)


class ValidationSummary(BaseModel):
    raw_rows: int
    valid_rows: int
    dropped_schema_or_empty: int
    dropped_identical_pairs: int
    dropped_exact_dups: int
    dropped_semantic_dups: int


class BiasAuditReport(BaseModel):
    n_pairs: int
    # Verbosity / length bias
    mean_chosen_words: float
    mean_rejected_words: float
    chosen_longer_rate: float
    length_cohens_d: float
    length_mannwhitney_p: float
    verbosity_bias_detected: bool
    # Position bias
    position_a_win_rate: float
    position_binomial_p: float
    position_bias_detected: bool
    swap_flip_rate: float | None = None


class ModelLiftReport(BaseModel):
    raw_cv_auc: float
    curated_cv_auc: float
    auc_lift: float
    suspected_label_flips_removed: int


class PipelineManifest(BaseModel):
    dataset_name: str
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    validation: ValidationSummary
    bias_before: BiasAuditReport
    bias_after: BiasAuditReport
    model_lift: ModelLiftReport
    split_counts: dict[str, int]
    cross_split_prompt_leakage: int
    output_files: list[str] = Field(default_factory=list)
