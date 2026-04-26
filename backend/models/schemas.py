"""Pydantic models for request/response validation."""

from pydantic import BaseModel
from typing import Optional


class DatasetInfo(BaseModel):
    """Basic dataset information returned after upload."""
    id: str
    filename: str
    rows: int
    columns: int
    column_names: list[str]
    column_types: dict[str, str]
    protected_attributes: list[str]


class ColumnDistribution(BaseModel):
    """Distribution data for a single column."""
    column: str
    dtype: str
    unique_count: int
    missing_count: int
    missing_pct: float
    values: Optional[dict] = None        # For categorical: {value: count}
    stats: Optional[dict] = None         # For numerical: {mean, std, min, max, median}
    histogram: Optional[dict] = None     # For numerical: {bins: [], counts: []}


class EDAResult(BaseModel):
    """Exploratory Data Analysis results."""
    dataset_id: str
    row_count: int
    column_count: int
    distributions: list[ColumnDistribution]
    correlations: Optional[dict] = None
    protected_attribute_analysis: Optional[dict] = None


class GroupMetrics(BaseModel):
    """Metrics for a single group."""
    group: str
    count: int
    selection_rate: float
    tpr: float
    fpr: float
    tnr: float
    fnr: float
    precision: float
    accuracy: float


class FairnessMetrics(BaseModel):
    """Full fairness audit results."""
    dataset_id: str
    target_variable: str
    protected_attribute: str
    privileged_group: str
    unprivileged_groups: list[str]
    overall_accuracy: float
    disparate_impact: float
    demographic_parity_diff: float
    equal_opportunity_diff: float
    equalized_odds_diff: float
    group_metrics: list[GroupMetrics]
    severity: dict[str, str]  # metric_name -> "green" | "yellow" | "red"
    summary: str  # Plain-language bias summary


class MitigationRequest(BaseModel):
    """Request to apply a mitigation strategy."""
    dataset_id: str
    target_variable: str
    protected_attribute: str
    privileged_group: str
    strategy: str  # "reweighing" | "constrained" | "threshold"


class MitigationResult(BaseModel):
    """Before/after comparison from mitigation."""
    strategy: str
    strategy_name: str
    strategy_description: str
    before: FairnessMetrics
    after: FairnessMetrics
    accuracy_tradeoff: float  # How much accuracy changed
    fairness_improvement: dict[str, float]  # metric -> improvement %


class AuditRequest(BaseModel):
    """Request to run a fairness audit."""
    dataset_id: str
    target_variable: str
    protected_attribute: str
    privileged_group: str


class ReportData(BaseModel):
    """Complete audit report data."""
    dataset_info: DatasetInfo
    eda: Optional[EDAResult] = None
    audit: Optional[FairnessMetrics] = None
    mitigation: Optional[MitigationResult] = None
    timestamp: str
    recommendations: list[str]
