"""FairLoan Analyzer — FastAPI Backend Entry Point.

Main application that mounts all API routers and configures CORS
for frontend communication. Also serves the static frontend SPA.
"""

import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from routers import upload, analysis, fairness, mitigation, report

app = FastAPI(
    title="FairLoan Analyzer API",
    description="AI Bias Detection & Fairness Auditing Platform",
    version="1.0.0",
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount routers
app.include_router(upload.router)
app.include_router(analysis.router)
app.include_router(fairness.router)
app.include_router(mitigation.router)
app.include_router(report.router)

# Serve static files (CSS, JS)
STATIC_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "frontend")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
async def root():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/health")
async def health():
    return {"status": "ok"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
