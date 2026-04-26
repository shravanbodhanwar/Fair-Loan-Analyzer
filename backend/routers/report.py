"""Report router — report generation endpoints."""

from fastapi import APIRouter
from pydantic import BaseModel
from typing import Optional
from routers.upload import get_dataset_info
from services.report_generator import generate_report

router = APIRouter(prefix="/api/report", tags=["report"])


class ReportRequest(BaseModel):
    dataset_id: str
    audit: Optional[dict] = None
    mitigation: Optional[dict] = None


@router.post("/generate")
async def create_report(req: ReportRequest):
    """Generate a full fairness audit report."""
    info = get_dataset_info(req.dataset_id)
    report = generate_report(
        dataset_info=info,
        audit=req.audit,
        mitigation=req.mitigation,
    )
    return report
