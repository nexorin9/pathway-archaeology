"""
Integration tests for report generation.
Tests text, JSON, and HTML report outputs.
"""
import pytest
import sys
import tempfile
import shutil
import json
import pandas as pd
import numpy as np
from pathlib import Path

# Add src to path
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path.parent))

from src.reporter import (
    TextReporter,
    JSONReporter,
    HTMLReporter,
    Reporter,
    ReportMetadata,
)


def create_sample_cluster_summaries():
    """Create sample cluster summaries for testing."""
    return {
        0: {
            "size": 10,
            "dominant_deviation_type": "delay",
            "dominant_severity": "3",
            "deviation_type_distribution": {"delay": 6, "skip": 4},
            "severity_distribution": {"3": 5, "4": 5},
            "pathway_breakdown": {"肺炎": 7, "阑尾炎": 3},
        },
        1: {
            "size": 8,
            "dominant_deviation_type": "skip",
            "dominant_severity": "2",
            "deviation_type_distribution": {"skip": 5, "replace": 3},
            "severity_distribution": {"2": 4, "1": 4},
            "pathway_breakdown": {"乳腺癌手术": 5, "PCI": 3},
        },
        2: {
            "size": 5,
            "dominant_deviation_type": "early",
            "dominant_severity": "1",
            "deviation_type_distribution": {"early": 5},
            "severity_distribution": {"1": 5},
            "pathway_breakdown": {"剖宫产": 5},
        },
        -1: {  # Outliers
            "size": 7,
            "dominant_deviation_type": "replace",
            "dominant_severity": "4",
            "deviation_type_distribution": {"replace": 7},
            "severity_distribution": {"4": 7},
            "pathway_breakdown": {},
        },
    }


def create_sample_evaluation_results():
    """Create sample evaluation results for testing."""
    return {
        "silhouette_score": 0.42,
        "davies_bouldin_score": 1.23,
        "outlier_ratio": 0.23,
        "outlier_count": 7,
        "algorithm": "DBSCAN",
        "eps": 0.5,
        "n_clusters": 3,
        "n_outliers": 7,
    }


class MockClusterInsight:
    """Mock cluster insight for testing."""

    def __init__(self, cluster_id: int):
        self.cluster_id = cluster_id
        self.cluster_name = f"Cluster {cluster_id} Insight"
        self.clinical_insight = f"Clinical insight for cluster {cluster_id}"
        self.pathway_gap_description = f"Pathway gap in cluster {cluster_id}"
        self.recommendation_for_pathway_update = f"Recommendation for cluster {cluster_id}"
        self.confidence_score = 0.75 + (cluster_id * 0.05)


def create_sample_cluster_insights():
    """Create sample cluster insights for testing."""
    return {
        0: MockClusterInsight(0),
        1: MockClusterInsight(1),
        2: MockClusterInsight(2),
    }


def create_metadata():
    """Create sample ReportMetadata for testing."""
    return ReportMetadata(
        timestamp="2024-01-15T10:30:00",
        data_source="test_sample_data.csv",
        num_records=30,
        num_clusters=3,
        parameters={
            "LLM_MODEL": "gpt-4o-mini",
            "LLM_TEMPERATURE": 0.3,
            "DBSCAN_MIN_SAMPLES": 5,
        },
    )


class TestTextReporter:
    """Tests for TextReporter class."""

    def setup_method(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.metadata = create_metadata()
        self.cluster_summaries = create_sample_cluster_summaries()
        self.cluster_insights = create_sample_cluster_insights()
        self.evaluation_results = create_sample_evaluation_results()

    def teardown_method(self):
        """Clean up test fixtures."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_generate_text_report(self):
        """TextReporter should generate a text report string."""
        reporter = TextReporter(self.metadata)
        content = reporter.generate(
            self.cluster_summaries,
            self.cluster_insights,
            self.evaluation_results,
        )

        # Check that report contains expected sections
        assert "CLINICAL PATHWAY DEVIATION ANALYSIS REPORT" in content
        assert "Timestamp:" in content
        assert "Data Source:" in content
        assert "Total Records:" in content
        assert "Clusters Found:" in content
        assert "CLUSTERING EVALUATION" in content
        assert "Silhouette Score:" in content
        assert "CLUSTER SUMMARIES" in content

    def test_text_report_contains_cluster_info(self):
        """Text report should contain cluster information."""
        reporter = TextReporter(self.metadata)
        content = reporter.generate(
            self.cluster_summaries,
            self.cluster_insights,
            self.evaluation_results,
        )

        # Check cluster 0 info
        assert "Cluster 0" in content
        assert "delay" in content  # dominant deviation type

    def test_text_report_contains_insights(self):
        """Text report should contain LLM insights."""
        reporter = TextReporter(self.metadata)
        content = reporter.generate(
            self.cluster_summaries,
            self.cluster_insights,
            self.evaluation_results,
        )

        # Check insight fields are present
        assert "Insight Name:" in content
        assert "Clinical Insight:" in content
        assert "Pathway Gap:" in content
        assert "Recommendation:" in content
        assert "Confidence:" in content

    def test_text_report_handles_missing_insights(self):
        """Text reporter should handle missing insights gracefully."""
        reporter = TextReporter(self.metadata)
        content = reporter.generate(
            self.cluster_summaries,
            {},  # No insights
            self.evaluation_results,
        )

        # Should still generate report without crashing
        assert "CLINICAL PATHWAY DEVIATION ANALYSIS REPORT" in content

    def test_save_text_report(self):
        """TextReporter.save should save report to file."""
        reporter = TextReporter(self.metadata)
        content = reporter.generate(
            self.cluster_summaries,
            self.cluster_insights,
            self.evaluation_results,
        )

        output_path = Path(self.temp_dir) / "report.txt"
        reporter.save(content, str(output_path))

        assert output_path.exists()
        saved_content = output_path.read_text(encoding="utf-8")
        assert saved_content == content


class TestJSONReporter:
    """Tests for JSONReporter class."""

    def setup_method(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.metadata = create_metadata()
        self.cluster_summaries = create_sample_cluster_summaries()
        self.cluster_insights = create_sample_cluster_insights()
        self.evaluation_results = create_sample_evaluation_results()

    def teardown_method(self):
        """Clean up test fixtures."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_generate_json_report(self):
        """JSONReporter should generate a JSON report dict."""
        reporter = JSONReporter(self.metadata)
        data = reporter.generate(
            self.cluster_summaries,
            self.cluster_insights,
            self.evaluation_results,
        )

        # Check structure
        assert "metadata" in data
        assert "evaluation" in data
        assert "clusters" in data

    def test_json_metadata_fields(self):
        """JSON report should contain correct metadata."""
        reporter = JSONReporter(self.metadata)
        data = reporter.generate(
            self.cluster_summaries,
            self.cluster_insights,
            self.evaluation_results,
        )

        metadata = data["metadata"]
        assert metadata["timestamp"] == "2024-01-15T10:30:00"
        assert metadata["data_source"] == "test_sample_data.csv"
        assert metadata["num_records"] == 30
        assert metadata["num_clusters"] == 3

    def test_json_evaluation_fields(self):
        """JSON report should contain evaluation results."""
        reporter = JSONReporter(self.metadata)
        data = reporter.generate(
            self.cluster_summaries,
            self.cluster_insights,
            self.evaluation_results,
        )

        evaluation = data["evaluation"]
        assert "silhouette_score" in evaluation
        assert "davies_bouldin_score" in evaluation
        assert "outlier_ratio" in evaluation

    def test_json_cluster_data(self):
        """JSON report should contain cluster summaries and insights."""
        reporter = JSONReporter(self.metadata)
        data = reporter.generate(
            self.cluster_summaries,
            self.cluster_insights,
            self.evaluation_results,
        )

        clusters = data["clusters"]
        # Should not include outliers (cluster -1)
        assert "-1" not in clusters
        # Should include valid clusters
        assert "0" in clusters
        assert "1" in clusters
        assert "2" in clusters

        # Check cluster 0 has summary and insight
        cluster_0 = clusters["0"]
        assert "summary" in cluster_0
        assert "insight" in cluster_0

    def test_json_insight_fields(self):
        """JSON report insight should have correct fields."""
        reporter = JSONReporter(self.metadata)
        data = reporter.generate(
            self.cluster_summaries,
            self.cluster_insights,
            self.evaluation_results,
        )

        insight = data["clusters"]["0"]["insight"]
        assert insight["cluster_name"] == "Cluster 0 Insight"
        assert insight["clinical_insight"] == "Clinical insight for cluster 0"
        assert "pathway_gap_description" in insight
        assert "recommendation_for_pathway_update" in insight
        assert "confidence_score" in insight

    def test_json_handles_missing_insights(self):
        """JSON reporter should handle missing insights gracefully."""
        reporter = JSONReporter(self.metadata)
        data = reporter.generate(
            self.cluster_summaries,
            {},  # No insights
            self.evaluation_results,
        )

        # Should still generate report without crashing
        assert "clusters" in data
        for cluster_id, cluster_data in data["clusters"].items():
            assert cluster_data["insight"] is None

    def test_save_json_report(self):
        """JSONReporter.save should save report to JSON file."""
        reporter = JSONReporter(self.metadata)
        data = reporter.generate(
            self.cluster_summaries,
            self.cluster_insights,
            self.evaluation_results,
        )

        output_path = Path(self.temp_dir) / "report.json"
        reporter.save(data, str(output_path))

        assert output_path.exists()

        # Verify it's valid JSON
        with open(output_path, "r", encoding="utf-8") as f:
            saved_data = json.load(f)

        assert saved_data["metadata"]["num_records"] == 30


class TestHTMLReporter:
    """Tests for HTMLReporter class."""

    def setup_method(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.metadata = create_metadata()
        self.cluster_summaries = create_sample_cluster_summaries()
        self.cluster_insights = create_sample_cluster_insights()
        self.evaluation_results = create_sample_evaluation_results()

    def teardown_method(self):
        """Clean up test fixtures."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_generate_html_report(self):
        """HTMLReporter should generate an HTML report string."""
        reporter = HTMLReporter(self.metadata)
        content = reporter.generate(
            self.cluster_summaries,
            self.cluster_insights,
            self.evaluation_results,
            {},
        )

        # When Jinja2 template exists, it generates markdown; fallback generates HTML
        # Check that we get substantial content
        assert len(content) > 100
        # Should contain report content (either markdown or HTML)
        assert "2024-01-15" in content or "临床路径" in content or "Deviation" in content

    def test_html_contains_cluster_sections(self):
        """HTML report should contain cluster sections."""
        reporter = HTMLReporter(self.metadata)
        content = reporter.generate(
            self.cluster_summaries,
            self.cluster_insights,
            self.evaluation_results,
            {},
        )

        # Should contain cluster information
        assert "Cluster 0" in content or "cluster" in content.lower()

    def test_html_contains_metadata(self):
        """HTML report should contain metadata sections."""
        reporter = HTMLReporter(self.metadata)
        content = reporter.generate(
            self.cluster_summaries,
            self.cluster_insights,
            self.evaluation_results,
            {},
        )

        # Should have some metadata display
        assert "2024-01-15" in content or "timestamp" in content.lower()

    def test_html_with_exploratory_results(self):
        """HTML reporter should handle exploratory results."""
        exploratory_results = {
            "pathway_rates": pd.DataFrame({
                "pathway": ["肺炎", "阑尾炎"],
                "deviations": [15, 10],
                "rate_pct": ["50%", "33%"],
            }),
            "outliers": pd.DataFrame({
                "patient_id": ["P001"],
                "deviations": [5],
                "high_severity": [2],
                "risk": ["high"],
                "pathways": ["肺炎"],
            }),
        }

        reporter = HTMLReporter(self.metadata)
        content = reporter.generate(
            self.cluster_summaries,
            self.cluster_insights,
            self.evaluation_results,
            {},
            exploratory_results,
        )

        # Should generate without error
        assert len(content) > 0

    def test_save_html_report(self):
        """HTMLReporter.save should save report to file."""
        reporter = HTMLReporter(self.metadata)
        content = reporter.generate(
            self.cluster_summaries,
            self.cluster_insights,
            self.evaluation_results,
            {},
        )

        output_path = Path(self.temp_dir) / "report.html"
        reporter.save(content, str(output_path))

        assert output_path.exists()
        saved_content = output_path.read_text(encoding="utf-8")
        assert saved_content == content


class TestReporter:
    """Tests for the unified Reporter class."""

    def setup_method(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.metadata = create_metadata()
        self.cluster_summaries = create_sample_cluster_summaries()
        self.cluster_insights = create_sample_cluster_insights()
        self.evaluation_results = create_sample_evaluation_results()
        self.output_dir = Path(self.temp_dir) / "reports"

    def teardown_method(self):
        """Clean up test fixtures."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_reporter_generates_all_formats(self):
        """Reporter.generate_all should generate all report formats."""
        reporter = Reporter(self.metadata)
        output_files = reporter.generate_all(
            self.cluster_summaries,
            self.cluster_insights,
            self.evaluation_results,
            str(self.output_dir),
            ["text", "json", "html"],
        )

        assert "text" in output_files
        assert "json" in output_files
        assert "html" in output_files

    def test_reporter_saves_text_report(self):
        """Reporter should save text report file."""
        reporter = Reporter(self.metadata)
        output_files = reporter.generate_all(
            self.cluster_summaries,
            self.cluster_insights,
            self.evaluation_results,
            str(self.output_dir),
            ["text"],
        )

        text_path = Path(output_files["text"])
        assert text_path.exists()
        content = text_path.read_text(encoding="utf-8")
        assert "CLINICAL PATHWAY DEVIATION ANALYSIS REPORT" in content

    def test_reporter_saves_json_report(self):
        """Reporter should save JSON report file."""
        reporter = Reporter(self.metadata)
        output_files = reporter.generate_all(
            self.cluster_summaries,
            self.cluster_insights,
            self.evaluation_results,
            str(self.output_dir),
            ["json"],
        )

        json_path = Path(output_files["json"])
        assert json_path.exists()

        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        assert "metadata" in data
        assert "clusters" in data

    def test_reporter_saves_html_report(self):
        """Reporter should save HTML report file."""
        reporter = Reporter(self.metadata)
        output_files = reporter.generate_all(
            self.cluster_summaries,
            self.cluster_insights,
            self.evaluation_results,
            str(self.output_dir),
            ["html"],
        )

        html_path = Path(output_files["html"])
        assert html_path.exists()
        content = html_path.read_text(encoding="utf-8")
        # Template generates markdown or HTML - check for substantial content
        assert len(content) > 100

    def test_reporter_creates_output_directory(self):
        """Reporter should create output directory if it doesn't exist."""
        reporter = Reporter(self.metadata)
        output_files = reporter.generate_all(
            self.cluster_summaries,
            self.cluster_insights,
            self.evaluation_results,
            str(self.output_dir),
            ["text"],
        )

        assert self.output_dir.exists()

    def test_reporter_handles_empty_clusters(self):
        """Reporter should handle empty cluster summaries gracefully."""
        reporter = Reporter(self.metadata)
        output_files = reporter.generate_all(
            {},  # Empty clusters
            {},
            self.evaluation_results,
            str(self.output_dir),
            ["text", "json", "html"],
        )

        assert "text" in output_files
        assert "json" in output_files
        assert "html" in output_files


class TestReportIntegration:
    """Integration tests for report generation from pipeline results."""

    def setup_method(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.output_dir = Path(self.temp_dir) / "output"

    def teardown_method(self):
        """Clean up test fixtures."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_report_from_pipeline_output(self):
        """Test generating reports matches what pipeline produces."""
        from src.pipeline import AnalysisPipeline, ProgressCallback

        # Create sample data
        data_path = Path(self.temp_dir) / "data.csv"
        pathways = ["肺炎", "阑尾炎", "乳腺癌手术", "PCI", "剖宫产"]
        deviation_types = ["skip", "replace", "delay", "early"]
        severities = [1, 2, 3, 4]

        np.random.seed(42)
        df = pd.DataFrame({
            "patient_id": [f"P{i:03d}" for i in range(30)],
            "pathway_id": [f"CP{np.random.randint(1, 6):03d}" for _ in range(30)],
            "pathway_name": [np.random.choice(pathways) for _ in range(30)],
            "deviation_type": [np.random.choice(deviation_types) for _ in range(30)],
            "deviation_step": [f"step{np.random.randint(1, 5)}" for _ in range(30)],
            "deviation_reason_free_text": [
                f"原因{np.random.randint(1, 100)}" for _ in range(30)
            ],
            "severity": [np.random.choice(severities) for _ in range(30)],
            "outcome": ["痊愈"] * 30,
            "timestamp": ["2024-01-15T08:00:00"] * 30,
        })
        df.to_csv(data_path, index=False)

        # Run pipeline
        pipeline = AnalysisPipeline(
            output_dir=str(self.output_dir),
            cache_dir=str(Path(self.temp_dir) / "cache"),
        )

        result = pipeline.run(
            data_path=str(data_path),
            algorithm="dbscan",
            run_llm=False,
            report_formats=["text", "json", "html"],
        )

        assert result.success is True
        assert result.report_files is not None

        # Verify all report files exist
        for fmt in ["text", "json", "html"]:
            assert fmt in result.report_files
            report_path = Path(result.report_files[fmt])
            assert report_path.exists(), f"Report file {fmt} should exist"

        # Verify text report content
        text_path = Path(result.report_files["text"])
        text_content = text_path.read_text(encoding="utf-8")
        assert "CLINICAL PATHWAY DEVIATION ANALYSIS REPORT" in text_content

        # Verify JSON report is valid
        json_path = Path(result.report_files["json"])
        with open(json_path, "r", encoding="utf-8") as f:
            json_data = json.load(f)
        assert "metadata" in json_data
        assert "clusters" in json_data

        # Verify HTML report content (Jinja2 template generates markdown)
        html_path = Path(result.report_files["html"])
        html_content = html_path.read_text(encoding="utf-8")
        assert len(html_content) > 100
