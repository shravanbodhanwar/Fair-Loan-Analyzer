"""Upload router — file upload and dataset management endpoints."""

import os
import uuid
import pandas as pd
from fastapi import APIRouter, UploadFile, File, HTTPException

router = APIRouter(prefix="/api", tags=["upload"])

UPLOAD_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "uploads")
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
os.makedirs(UPLOAD_DIR, exist_ok=True)

# In-memory dataset registry
_datasets = {}


def _register_dataset(filepath: str, filename: str) -> dict:
    """Read a CSV and register it in the dataset registry."""
    df = pd.read_csv(filepath)
    # Clean column names
    df.columns = df.columns.str.strip()
    # Detect column types
    col_types = {}
    for col in df.columns:
        if df[col].dtype in ["object", "category"]:
            col_types[col] = "categorical"
        elif df[col].dtype in ["int64", "int32", "float64", "float32"]:
            col_types[col] = "numerical"
        else:
            col_types[col] = str(df[col].dtype)

    # Auto-detect protected attributes
    from services.data_inspector import detect_protected_attributes
    protected = detect_protected_attributes(df)

    dataset_id = str(uuid.uuid4())[:8]
    info = {
        "id": dataset_id,
        "filename": filename,
        "filepath": filepath,
        "rows": len(df),
        "columns": len(df.columns),
        "column_names": df.columns.tolist(),
        "column_types": col_types,
        "protected_attributes": protected,
    }
    _datasets[dataset_id] = info
    return info


def get_dataset_df(dataset_id: str) -> pd.DataFrame:
    """Load a dataset as a DataFrame by ID."""
    if dataset_id not in _datasets:
        raise HTTPException(status_code=404, detail=f"Dataset '{dataset_id}' not found")
    df = pd.read_csv(_datasets[dataset_id]["filepath"])
    df.columns = df.columns.str.strip()
    return df


def get_dataset_info(dataset_id: str) -> dict:
    """Get dataset metadata by ID."""
    if dataset_id not in _datasets:
        raise HTTPException(status_code=404, detail=f"Dataset '{dataset_id}' not found")
    return _datasets[dataset_id]


# Register demo dataset on import
demo_path = os.path.join(DATA_DIR, "adult.csv")
if os.path.exists(demo_path):
    demo_info = _register_dataset(demo_path, "adult.csv (Demo)")
    print(f"Demo dataset registered: {demo_info['id']}")


@router.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    """Upload a CSV file for analysis."""
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are supported")

    filepath = os.path.join(UPLOAD_DIR, f"{uuid.uuid4()[:8]}_{file.filename}")
    content = await file.read()
    with open(filepath, "wb") as f:
        f.write(content)

    try:
        info = _register_dataset(filepath, file.filename)
    except Exception as e:
        os.remove(filepath)
        raise HTTPException(status_code=400, detail=f"Failed to parse CSV: {str(e)}")

    return info


@router.get("/datasets")
async def list_datasets():
    """List all available datasets."""
    return [
        {k: v for k, v in ds.items() if k != "filepath"}
        for ds in _datasets.values()
    ]


@router.get("/datasets/{dataset_id}/preview")
async def preview_dataset(dataset_id: str):
    """Get first 50 rows of a dataset as JSON."""
    df = get_dataset_df(dataset_id)
    preview = df.head(50).fillna("").to_dict(orient="records")
    return {"dataset_id": dataset_id, "rows": preview, "total_rows": len(df)}
