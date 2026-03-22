"""
FastAPI REST API for Clinical Pathway Deviation Archaeology.
Provides endpoints for async analysis, result retrieval, and cluster details.
"""
import os
import uuid
import tempfile
import shutil
from pathlib import Path
from typing import Optional
from datetime import datetime
from enum import Enum

from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks, Query
from fastapi.responses import JSONResponse, FileResponse
from pydantic import BaseModel, Field
import pandas as pd

# Import pipeline components
import sys
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path.parent))

from src.pipeline import AnalysisPipeline, run_pipeline, PipelineResult
from src.config import load_config


# ============ Enums ============

class AnalysisStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class ReportFormat(str, Enum):
    TEXT = "text"
    JSON = "json"
    HTML = "html"


# ============ Pydantic Models ============

class JobStatusResponse(BaseModel):
    job_id: str
    status: AnalysisStatus
    created_at: str
    message: Optional[str] = None


class ClusterDetailResponse(BaseModel):
    cluster_id: int
    size: int
    dominant_deviation_type: str
    dominant_severity: str
    deviation_type_distribution: dict
    severity_distribution: dict
    pathway_breakdown: dict
    insight: Optional[dict] = None


class AnalysisResultResponse(BaseModel):
    job_id: str
    status: AnalysisStatus
    success: bool
    num_records: int
    num_clusters: int
    n_outliers: int
    silhouette_score: Optional[float]
    davies_bouldin_score: Optional[float]
    outlier_ratio: float
    cluster_details: list[ClusterDetailResponse]
    report_files: dict[str, str]
    error: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    version: str
    timestamp: str


# ============ Job Store ============

class JobStore:
    """In-memory store for analysis jobs."""

    def __init__(self):
        self._jobs: dict[str, dict] = {}

    def create_job(self, job_id: str, data_path: str, output_dir: str, algorithm: str, run_llm: bool, formats: list[str]):
        self._jobs[job_id] = {
            "job_id": job_id,
            "status": AnalysisStatus.PENDING,
            "created_at": datetime.now().isoformat(),
            "data_path": data_path,
            "output_dir": output_dir,
            "algorithm": algorithm,
            "run_llm": run_llm,
            "formats": formats,
            "result": None,
            "error": None,
        }

    def get_job(self, job_id: str) -> Optional[dict]:
        return self._jobs.get(job_id)

    def update_status(self, job_id: str, status: AnalysisStatus, message: Optional[str] = None):
        if job_id in self._jobs:
            self._jobs[job_id]["status"] = status
            if message:
                self._jobs[job_id]["message"] = message

    def store_result(self, job_id: str, result: PipelineResult):
        if job_id in self._jobs:
            self._jobs[job_id]["result"] = result
            if result.success:
                self._jobs[job_id]["status"] = AnalysisStatus.COMPLETED
            else:
                self._jobs[job_id]["status"] = AnalysisStatus.FAILED
                self._jobs[job_id]["error"] = result.error

    def get_result(self, job_id: str) -> Optional[PipelineResult]:
        job = self._jobs.get(job_id)
        if job:
            return job.get("result")
        return None

    def list_jobs(self) -> list[dict]:
        return list(self._jobs.values())


# Global job store instance
job_store = JobStore()


# ============ Analysis Runner ============

def run_analysis_task(job_id: str, data_path: str, output_dir: str, algorithm: str, run_llm: bool, formats: list[str]):
    """Background task to run the analysis pipeline."""
    try:
        job_store.update_status(job_id, AnalysisStatus.RUNNING, "Running analysis pipeline...")

        # Run the pipeline
        result = run_pipeline(
            data_path=data_path,
            output_dir=output_dir,
            algorithm=algorithm,
            run_llm=run_llm,
            report_formats=formats,
        )

        job_store.store_result(job_id, result)

    except Exception as e:
        job_store.update_status(job_id, AnalysisStatus.FAILED, str(e))
        # Store a minimal failed result
        from src.pipeline import PipelineResult
        failed_result = PipelineResult(
            success=False,
            stages_completed=[],
            error=str(e),
        )
        job_store.store_result(job_id, failed_result)


# ============ FastAPI App ============

app = FastAPI(
    title="Clinical Pathway Deviation Archaeology API",
    description="REST API for analyzing clinical pathway deviations and generating insights from deviation clusters.",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# Load config at startup
config = load_config()


# ============ Helper Functions ============

def _serialize_cluster_insight(insight) -> dict:
    """Serialize a ClusterInsight object to dict."""
    if insight is None:
        return None
    return {
        "cluster_id": insight.cluster_id,
        "cluster_name": insight.cluster_name,
        "clinical_insight": insight.clinical_insight,
        "pathway_gap_description": insight.pathway_gap_description,
        "recommendation_for_pathway_update": insight.recommendation_for_pathway_update,
        "confidence_score": insight.confidence_score,
    }


def _serialize_pipeline_result(job_id: str, result: PipelineResult) -> AnalysisResultResponse:
    """Serialize a PipelineResult to AnalysisResultResponse."""
    cluster_details = []

    if result.cluster_summaries:
        insights = result.cluster_insights or {}

        for cluster_id_str, summary in result.cluster_summaries.items():
            cluster_id = int(cluster_id_str)
            insight = insights.get(cluster_id)

            cluster_details.append(ClusterDetailResponse(
                cluster_id=cluster_id,
                size=summary.get("size", 0),
                dominant_deviation_type=summary.get("dominant_deviation_type", ""),
                dominant_severity=summary.get("dominant_severity", ""),
                deviation_type_distribution=summary.get("deviation_type_distribution", {}),
                severity_distribution=summary.get("severity_distribution", {}),
                pathway_breakdown=summary.get("pathway_breakdown", {}),
                insight=_serialize_cluster_insight(insight) if insight else None,
            ))

    evaluation = result.evaluation_metrics or {}

    return AnalysisResultResponse(
        job_id=job_id,
        status=AnalysisStatus.COMPLETED if result.success else AnalysisStatus.FAILED,
        success=result.success,
        num_records=result.load_result.data.shape[0] if result.load_result and result.load_result.data is not None else 0,
        num_clusters=result.cluster_result.n_clusters if result.cluster_result else 0,
        n_outliers=result.cluster_result.n_outliers if result.cluster_result else 0,
        silhouette_score=evaluation.get("silhouette_score"),
        davies_bouldin_score=evaluation.get("davies_bouldin_score"),
        outlier_ratio=evaluation.get("outlier_ratio", 0.0),
        cluster_details=cluster_details,
        report_files=result.report_files or {},
        error=result.error,
    )


# ============ API Endpoints ============

@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        timestamp=datetime.now().isoformat(),
    )


@app.post("/analyze", response_model=JobStatusResponse, tags=["Analysis"])
async def analyze(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="CSV file containing deviation data"),
    algorithm: str = Query("dbscan", description="Clustering algorithm: 'dbscan' or 'kmeans'"),
    run_llm: bool = Query(True, description="Whether to run LLM analysis"),
    format: ReportFormat = Query(ReportFormat.JSON, description="Report format"),
):
    """
    Upload deviation data and start an async analysis job.

    Returns a job_id that can be used to poll for results via GET /results/{job_id}.
    """
    # Validate algorithm
    if algorithm.lower() not in ("dbscan", "kmeans"):
        raise HTTPException(
            status_code=400,
            detail="Invalid algorithm. Must be 'dbscan' or 'kmeans'."
        )

    # Validate file type
    if not file.filename.endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Only CSV files are supported."
        )

    # Generate job ID and create temp directory
    job_id = str(uuid.uuid4())[:8]

    # Create temp directory for this job
    job_dir = Path(tempfile.gettempdir()) / "pathway_archaeology" / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    data_path = job_dir / "deviations.csv"
    output_dir = job_dir / "output"

    # Save uploaded file
    try:
        with open(data_path, "wb") as f:
            shutil.copyfileobj(file.file, f)
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to save uploaded file: {str(e)}"
        )
    finally:
        await file.close()

    # Create job in store
    formats = [format.value]
    job_store.create_job(job_id, str(data_path), str(output_dir), algorithm, run_llm, formats)

    # Schedule background task
    background_tasks.add_task(
        run_analysis_task,
        job_id,
        str(data_path),
        str(output_dir),
        algorithm,
        run_llm,
        formats,
    )

    return JobStatusResponse(
        job_id=job_id,
        status=AnalysisStatus.PENDING,
        created_at=job_store.get_job(job_id)["created_at"],
        message="Analysis job queued. Poll /results/{job_id} for status.",
    )


@app.get("/results/{job_id}", response_model=AnalysisResultResponse, tags=["Results"])
async def get_results(job_id: str):
    """
    Get analysis results for a completed job.

    If the job is still running, returns the current status.
    If the job failed, returns the error message.
    """
    job = job_store.get_job(job_id)

    if job is None:
        raise HTTPException(
            status_code=404,
            detail=f"Job {job_id} not found."
        )

    status = job["status"]

    if status == AnalysisStatus.PENDING or status == AnalysisStatus.RUNNING:
        # Job still in progress
        return AnalysisResultResponse(
            job_id=job_id,
            status=status,
            success=False,
            num_records=0,
            num_clusters=0,
            n_outliers=0,
            silhouette_score=None,
            davies_bouldin_score=None,
            outlier_ratio=0.0,
            cluster_details=[],
            report_files={},
            error=job.get("message"),
        )

    if status == AnalysisStatus.FAILED:
        return AnalysisResultResponse(
            job_id=job_id,
            status=status,
            success=False,
            num_records=0,
            num_clusters=0,
            n_outliers=0,
            silhouette_score=None,
            davies_bouldin_score=None,
            outlier_ratio=0.0,
            cluster_details=[],
            report_files={},
            error=job.get("error") or "Analysis failed with unknown error.",
        )

    # Job completed - serialize result
    result = job_store.get_result(job_id)
    if result is None:
        raise HTTPException(
            status_code=500,
            detail="Job marked as completed but result not found."
        )

    return _serialize_pipeline_result(job_id, result)


@app.get("/results/{job_id}/status", response_model=JobStatusResponse, tags=["Results"])
async def get_job_status(job_id: str):
    """
    Get the current status of an analysis job.
    """
    job = job_store.get_job(job_id)

    if job is None:
        raise HTTPException(
            status_code=404,
            detail=f"Job {job_id} not found."
        )

    return JobStatusResponse(
        job_id=job_id,
        status=job["status"],
        created_at=job["created_at"],
        message=job.get("message"),
    )


@app.get("/clusters/{cluster_id}", response_model=ClusterDetailResponse, tags=["Clusters"])
async def get_cluster_details(
    cluster_id: int,
    job_id: Optional[str] = Query(None, description="Job ID to search. If not provided, searches all recent jobs."),
):
    """
    Get detailed information about a specific cluster, including LLM insights if available.

    If job_id is not provided, searches through recent completed jobs.
    """
    if job_id:
        # Look for cluster in specific job
        job = job_store.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job {job_id} not found.")

        result = job_store.get_result(job_id)
        if result and result.cluster_summaries:
            summary = result.cluster_summaries.get(str(cluster_id))
            if summary:
                insights = result.cluster_insights or {}
                insight = insights.get(cluster_id)

                return ClusterDetailResponse(
                    cluster_id=cluster_id,
                    size=summary.get("size", 0),
                    dominant_deviation_type=summary.get("dominant_deviation_type", ""),
                    dominant_severity=summary.get("dominant_severity", ""),
                    deviation_type_distribution=summary.get("deviation_type_distribution", {}),
                    severity_distribution=summary.get("severity_distribution", {}),
                    pathway_breakdown=summary.get("pathway_breakdown", {}),
                    insight=_serialize_cluster_insight(insight) if insight else None,
                )

        raise HTTPException(
            status_code=404,
            detail=f"Cluster {cluster_id} not found in job {job_id}."
        )

    # Search through all recent jobs
    for job in job_store.list_jobs():
        if job["status"] != AnalysisStatus.COMPLETED:
            continue

        result = job_store.get_result(job["job_id"])
        if result and result.cluster_summaries:
            summary = result.cluster_summaries.get(str(cluster_id))
            if summary:
                insights = result.cluster_insights or {}
                insight = insights.get(cluster_id)

                return ClusterDetailResponse(
                    cluster_id=cluster_id,
                    size=summary.get("size", 0),
                    dominant_deviation_type=summary.get("dominant_deviation_type", ""),
                    dominant_severity=summary.get("dominant_severity", ""),
                    deviation_type_distribution=summary.get("deviation_type_distribution", {}),
                    severity_distribution=summary.get("severity_distribution", {}),
                    pathway_breakdown=summary.get("pathway_breakdown", {}),
                    insight=_serialize_cluster_insight(insight) if insight else None,
                )

    raise HTTPException(
        status_code=404,
        detail=f"Cluster {cluster_id} not found in any completed job."
    )


@app.get("/reports/{job_id}/{format}", tags=["Reports"])
async def get_report_file(job_id: str, format: ReportFormat):
    """
    Download a specific report file for a completed job.

    Format can be: text, json, or html
    """
    job = job_store.get_job(job_id)

    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found.")

    if job["status"] != AnalysisStatus.COMPLETED:
        raise HTTPException(
            status_code=400,
            detail=f"Job {job_id} is not completed yet. Current status: {job['status']}"
        )

    result = job_store.get_result(job_id)
    if result is None or result.report_files is None:
        raise HTTPException(
            status_code=404,
            detail=f"No report files found for job {job_id}"
        )

    report_path = result.report_files.get(format.value)
    if report_path is None:
        raise HTTPException(
            status_code=404,
            detail=f"Report in format '{format.value}' not found for job {job_id}"
        )

    path = Path(report_path)
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Report file not found on disk: {report_path}"
        )

    # Return appropriate media type
    media_types = {
        "text": "text/plain",
        "json": "application/json",
        "html": "text/html",
    }

    return FileResponse(
        path=report_path,
        filename=f"report.{format.value}",
        media_type=media_types.get(format.value, "application/octet-stream"),
    )


# ============ Entry Point ============

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
