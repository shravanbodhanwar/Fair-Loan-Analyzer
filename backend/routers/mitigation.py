"""Mitigation router — bias mitigation endpoints."""

from fastapi import APIRouter
from pydantic import BaseModel
from services.mitigation_engine import apply_mitigation, recommend_strategy

router = APIRouter(prefix="/api/mitigation", tags=["mitigation"])


class MitigationRequest(BaseModel):
    dataset_id: str
    target_variable: str
    protected_attribute: str
    privileged_group: str
    strategy: str  # "reweighing" | "constrained" | "threshold"


@router.post("/apply")
async def run_mitigation(req: MitigationRequest):
    """Apply a bias mitigation strategy and return before/after comparison."""
    result = apply_mitigation(
        dataset_id=req.dataset_id,
        target=req.target_variable,
        protected=req.protected_attribute,
        privileged_group=req.privileged_group,
        strategy=req.strategy,
    )
    return result


@router.get("/recommend/{dataset_id}")
async def get_recommendation(dataset_id: str):
    """Get a recommended mitigation strategy based on audit results."""
    strategy = recommend_strategy(dataset_id)
    return {"dataset_id": dataset_id, "recommended_strategy": strategy}
