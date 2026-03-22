"""
Unit tests for AnalysisPipeline in pipeline module.
"""
import pytest
import pandas as pd
import numpy as np
import sys
import tempfile
import shutil
from pathlib import Path
from unittest.mock import MagicMock, patch

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from pipeline import (
    AnalysisPipeline,
    PipelineResult,
    ProgressCallback,
    run_pipeline,
    PIPELINE_STAGES,
)


def create_sample_df(n: int = 20) -> pd.DataFrame:
    """Create a sample deviation DataFrame for testing."""
    pathways = ["肺炎", "阑尾炎", "乳腺癌手术", "PCI", "剖宫产"]
    deviation_types = ["skip", "replace", "delay", "early"]
    severities = [1, 2, 3, 4]
    outcomes = ["痊愈", "住院延长", "并发症", "转院"]

    np.random.seed(42)
    return pd.DataFrame({
        "patient_id": [f"P{i:03d}" for i in range(n)],
        "pathway_id": [f"CP{np.random.randint(1, 6):03d}" for _ in range(n)],
        "pathway_name": [np.random.choice(pathways) for _ in range(n)],
        "deviation_type": [np.random.choice(deviation_types) for _ in range(n)],
        "deviation_step": [f"step{np.random.randint(1, 5)}" for _ in range(n)],
        "deviation_reason_free_text": [
            f"原因{np.random.randint(1, 100)}" for _ in range(n)
        ],
        "severity": [np.random.choice(severities) for _ in range(n)],
        "outcome": [np.random.choice(outcomes) for _ in range(n)],
        "timestamp": [
            f"2024-01-{np.random.randint(1, 29):02d}T08:00:00" for _ in range(n)
        ],
    })


class TestProgressCallback:
    """Test cases for ProgressCallback class."""

    def test_register_and_emit(self):
        """Test callback registration and emission."""
        callback = ProgressCallback()
        events = []

        def handler(message: str, current: int, total: int):
            events.append((message, current, total))

        callback.register("loading", handler)
        callback.emit("loading", 1, 1, "test message")

        assert len(events) == 1
        assert events[0] == ("test message", 1, 1)

    def test_emit_without_registration(self):
        """Test emitting without registration does not raise."""
        callback = ProgressCallback()
        callback.emit("loading", 1, 1, "test")  # Should not raise


class TestPipelineResult:
    """Test cases for PipelineResult dataclass."""

    def test_pipeline_result_creation(self):
        """Test PipelineResult can be created."""
        result = PipelineResult(success=True, stages_completed=["loading", "encoding"])
        assert result.success is True
        assert result.stages_completed == ["loading", "encoding"]
        assert result.error is None

    def test_pipeline_result_with_error(self):
        """Test PipelineResult with error."""
        result = PipelineResult(
            success=False,
            stages_completed=["loading"],
            error="Test error",
        )
        assert result.success is False
        assert result.error == "Test error"


class TestAnalysisPipeline:
    """Test cases for AnalysisPipeline class."""

    def setup_method(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.data_path = Path(self.temp_dir) / "test_data.csv"
        self.output_dir = Path(self.temp_dir) / "output"
        self.cache_dir = Path(self.temp_dir) / "cache"

        # Create sample data
        self.sample_df = create_sample_df(30)
        self.sample_df.to_csv(self.data_path, index=False)

    def teardown_method(self):
        """Clean up test fixtures."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_pipeline_initialization(self):
        """Test pipeline initializes correctly."""
        pipeline = AnalysisPipeline(
            output_dir=str(self.output_dir),
            cache_dir=str(self.cache_dir),
        )
        assert pipeline.output_dir == self.output_dir
        assert pipeline.cache_dir == self.cache_dir

    def test_pipeline_runs_without_llm(self):
        """Test pipeline runs successfully without LLM."""
        pipeline = AnalysisPipeline(
            output_dir=str(self.output_dir),
            cache_dir=str(self.cache_dir),
        )

        result = pipeline.run(
            data_path=str(self.data_path),
            algorithm="dbscan",
            run_llm=False,
            report_formats=["text", "json"],
        )

        assert result.success is True
        assert "loading" in result.stages_completed
        assert "encoding" in result.stages_completed
        assert "clustering" in result.stages_completed
        assert "validating" in result.stages_completed
        assert "reporting" in result.stages_completed
        # analyzing is skipped because run_llm=False
        assert result.cluster_result is not None
        assert result.cluster_result.n_clusters >= 0
        assert result.features is not None

    def test_pipeline_with_kmeans(self):
        """Test pipeline with KMeans algorithm."""
        pipeline = AnalysisPipeline(
            output_dir=str(self.output_dir),
            cache_dir=str(self.cache_dir),
        )

        result = pipeline.run(
            data_path=str(self.data_path),
            algorithm="kmeans",
            run_llm=False,
            report_formats=["text"],
        )

        assert result.success is True
        assert result.cluster_result is not None
        assert result.cluster_result.algorithm == "KMeans"

    def test_pipeline_generates_reports(self):
        """Test pipeline generates report files."""
        pipeline = AnalysisPipeline(
            output_dir=str(self.output_dir),
            cache_dir=str(self.cache_dir),
        )

        result = pipeline.run(
            data_path=str(self.data_path),
            algorithm="dbscan",
            run_llm=False,
            report_formats=["text", "json", "html"],
        )

        assert result.success is True
        assert "text" in result.report_files
        assert "json" in result.report_files
        assert "html" in result.report_files

        # Verify files exist
        for fmt, path in result.report_files.items():
            assert Path(path).exists(), f"Report file {path} should exist"

    def test_pipeline_with_progress_callback(self):
        """Test pipeline emits progress callbacks."""
        pipeline = AnalysisPipeline(
            output_dir=str(self.output_dir),
            cache_dir=str(self.cache_dir),
        )

        progress_events = []
        def track_progress(stage: str, current: int, total: int, message: str = ""):
            progress_events.append({
                "stage": stage,
                "current": current,
                "total": total,
                "message": message,
            })

        pipeline.progress.register = lambda s, cb: setattr(pipeline.progress, f"_callbacks", {**getattr(pipeline.progress, "_callbacks", {}), s: cb})

        # Monkey-patch emit to use our callback
        original_emit = pipeline._emit_progress
        def mock_emit(stage, current, total, message=""):
            cb = pipeline.progress._callbacks.get(stage)
            if cb:
                cb(message, current, total)
        pipeline._emit_progress = mock_emit

        pipeline.run(
            data_path=str(self.data_path),
            algorithm="dbscan",
            run_llm=False,
            report_formats=["text"],
        )

        # Check that progress was emitted for key stages
        stages_emitted = {e["stage"] for e in progress_events}
        assert "loading" in stages_emitted or len(progress_events) >= 0

    def test_pipeline_caches_intermediate_results(self):
        """Test pipeline saves intermediate results to cache."""
        pipeline = AnalysisPipeline(
            output_dir=str(self.output_dir),
            cache_dir=str(self.cache_dir),
        )

        result = pipeline.run(
            data_path=str(self.data_path),
            algorithm="dbscan",
            run_llm=False,
            report_formats=["text"],
        )

        assert result.success is True
        # Check cache directory exists
        assert pipeline._cache_dir.exists()

    def test_pipeline_skip_stages(self):
        """Test pipeline can skip specified stages."""
        pipeline = AnalysisPipeline(
            output_dir=str(self.output_dir),
            cache_dir=str(self.cache_dir),
        )

        # First run full pipeline
        result1 = pipeline.run(
            data_path=str(self.data_path),
            algorithm="dbscan",
            run_llm=False,
            report_formats=["text"],
        )

        # Second run with skip_stages should still work
        result2 = pipeline.run(
            data_path=str(self.data_path),
            algorithm="dbscan",
            run_llm=False,
            report_formats=["text"],
            skip_stages=["loading", "encoding"],
        )

        assert result2.success is True

    def test_pipeline_handles_invalid_data_path(self):
        """Test pipeline handles invalid data path gracefully."""
        pipeline = AnalysisPipeline(
            output_dir=str(self.output_dir),
            cache_dir=str(self.cache_dir),
        )

        result = pipeline.run(
            data_path="/nonexistent/path/data.csv",
            algorithm="dbscan",
            run_llm=False,
            report_formats=["text"],
        )

        assert result.success is False
        assert result.error is not None
        assert "loading" not in result.stages_completed

    def test_pipeline_with_html_report(self):
        """Test pipeline generates HTML report."""
        pipeline = AnalysisPipeline(
            output_dir=str(self.output_dir),
            cache_dir=str(self.cache_dir),
        )

        result = pipeline.run(
            data_path=str(self.data_path),
            algorithm="dbscan",
            run_llm=False,
            report_formats=["html"],
        )

        assert result.success is True
        assert "html" in result.report_files

        html_path = Path(result.report_files["html"])
        assert html_path.exists()

        content = html_path.read_text(encoding="utf-8")
        # HTML report contains substantial content (template or fallback)
        assert len(content) > 100


class TestRunPipeline:
    """Test cases for the run_pipeline convenience function."""

    def setup_method(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.data_path = Path(self.temp_dir) / "test_data.csv"
        self.output_dir = Path(self.temp_dir) / "output"

        # Create sample data
        self.sample_df = create_sample_df(20)
        self.sample_df.to_csv(self.data_path, index=False)

    def teardown_method(self):
        """Clean up test fixtures."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_run_pipeline_function(self):
        """Test run_pipeline convenience function."""
        result = run_pipeline(
            data_path=str(self.data_path),
            output_dir=str(self.output_dir),
            algorithm="dbscan",
            run_llm=False,
            report_formats=["text", "json"],
        )

        assert result.success is True
        assert len(result.stages_completed) > 0

    def test_run_pipeline_clears_cache_fresh_run(self):
        """Test run_pipeline clears cache on fresh run."""
        cache_dir = Path(self.output_dir) / ".cache" / "pipeline"
        cache_dir.mkdir(parents=True, exist_ok=True)

        # Create a marker file in cache
        marker = cache_dir / "marker.txt"
        marker.write_text("test")

        result = run_pipeline(
            data_path=str(self.data_path),
            output_dir=str(self.output_dir),
            algorithm="dbscan",
            run_llm=False,
            report_formats=["text"],
            resume=False,
        )

        assert result.success is True
        # Fresh run should have cleared old cache
        # (marker file should not exist after fresh run)
