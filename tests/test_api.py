"""
Integration tests for FastAPI REST API.
"""
import pytest
from fastapi.testclient import TestClient
from pathlib import Path
import sys

# Add src to path
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path.parent))

from api.main import app


client = TestClient(app)


class TestHealthEndpoint:
    """Tests for /health endpoint."""

    def test_health_returns_200(self):
        """Health endpoint should return 200 with healthy status."""
        response = client.get("/health")
        assert response.status_code == 200

    def test_health_response_format(self):
        """Health response should have correct format."""
        response = client.get("/health")
        data = response.json()

        assert data["status"] == "healthy"
        assert "version" in data
        assert "timestamp" in data


class TestAnalyzeEndpoint:
    """Tests for /analyze endpoint."""

    def test_analyze_requires_file(self):
        """POST /analyze should require a file."""
        response = client.post("/analyze")
        assert response.status_code == 422  # Validation error

    def test_analyze_rejects_non_csv(self):
        """POST /analyze should reject non-CSV files."""
        from io import BytesIO

        response = client.post(
            "/analyze",
            files={"file": ("test.txt", BytesIO(b"not a csv"), "text/plain")}
        )
        assert response.status_code == 400
        assert "Only CSV files" in response.json()["detail"]

    def test_analyze_invalid_algorithm(self):
        """POST /analyze should reject invalid algorithm."""
        from io import BytesIO

        csv_content = b"patient_id,pathway_id,pathway_name,deviation_type,deviation_step,deviation_reason_free_text,severity,outcome\n"
        csv_content += b"1,1,community_acquired_pneumonia,skip,step_3,patient_refused,medium,recovered\n"

        response = client.post(
            "/analyze?algorithm=invalid",
            files={"file": ("test.csv", BytesIO(csv_content), "text/csv")}
        )
        assert response.status_code == 400
        assert "Invalid algorithm" in response.json()["detail"]


class TestClusterEndpoint:
    """Tests for /clusters/{cluster_id} endpoint."""

    def test_clusters_requires_job_id_or_returns_404(self):
        """GET /clusters/0 should return 404 when no jobs exist."""
        response = client.get("/clusters/0")
        # Will be 404 since no completed jobs exist
        assert response.status_code == 404

    def test_clusters_invalid_id_format(self):
        """GET /clusters/invalid should return 422."""
        response = client.get("/clusters/invalid")
        assert response.status_code == 422


class TestResultsEndpoint:
    """Tests for /results/{job_id} endpoint."""

    def test_results_nonexistent_job(self):
        """GET /results/invalid should return 404."""
        response = client.get("/results/invalid-job-id")
        assert response.status_code == 404

    def test_results_job_not_started(self):
        """GET /results/status with non-existent job returns 404."""
        response = client.get("/results/nonexistent/status")
        assert response.status_code == 404
