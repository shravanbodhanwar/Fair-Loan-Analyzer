"""Fairness router — bias audit endpoints."""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from routers.upload import get_dataset_df
from services.fairness_engine import train_and_audit

router = APIRouter(prefix="/api/fairness", tags=["fairness"])


class AuditRequest(BaseModel):
    dataset_id: str
    target_variable: str
    protected_attribute: str
    privileged_group: str


@router.post("/audit")
async def run_audit(req: AuditRequest):
    """Run a full fairness audit on a dataset.

    Trains a baseline LogisticRegression model and computes fairness metrics
    including Disparate Impact, Demographic Parity, Equal Opportunity,
    and Equalized Odds.
    """
    df = get_dataset_df(req.dataset_id)
    try:
        result = train_and_audit(
            df,
            target=req.target_variable,
            protected=req.protected_attribute,
            privileged_group=req.privileged_group,
            dataset_id=req.dataset_id,
        )
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Audit failed: {str(e)}")
