"""Analysis router — EDA and data profiling endpoints."""

from fastapi import APIRouter
from pydantic import BaseModel
from routers.upload import get_dataset_df, get_dataset_info
from services.data_inspector import (
    run_full_eda, analyze_protected_attribute, detect_proxy_variables,
)

router = APIRouter(prefix="/api/analysis", tags=["analysis"])


class EDARequest(BaseModel):
    dataset_id: str
    target_variable: str | None = None


class ProxyRequest(BaseModel):
    dataset_id: str
    protected_attribute: str


@router.post("/eda")
async def run_eda(req: EDARequest):
    """Run exploratory data analysis on a dataset."""
    df = get_dataset_df(req.dataset_id)
    info = get_dataset_info(req.dataset_id)
    result = run_full_eda(df, info.get("protected_attributes"))
    result["dataset_id"] = req.dataset_id

    # If target variable specified, analyze protected attrs against it
    if req.target_variable and req.target_variable in df.columns:
        pa_analysis = {}
        for attr in info.get("protected_attributes", []):
            pa_analysis[attr] = analyze_protected_attribute(df, req.target_variable, attr)
        result["protected_attribute_analysis"] = pa_analysis

    return result


@router.post("/detect-protected")
async def detect_protected(req: EDARequest):
    """Auto-detect likely protected attributes in a dataset."""
    info = get_dataset_info(req.dataset_id)
    return {"dataset_id": req.dataset_id, "protected_attributes": info["protected_attributes"]}


@router.post("/proxy-variables")
async def find_proxies(req: ProxyRequest):
    """Detect proxy variables that correlate with a protected attribute."""
    df = get_dataset_df(req.dataset_id)
    proxies = detect_proxy_variables(df, req.protected_attribute)
    return {"dataset_id": req.dataset_id, "protected_attribute": req.protected_attribute, "proxies": proxies}
