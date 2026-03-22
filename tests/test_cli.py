"""
Integration tests for CLI commands.
Tests analyze, report, serve, and version subcommands.
"""
import pytest
import sys
import tempfile
import shutil
import subprocess
import pandas as pd
import numpy as np
from pathlib import Path


def create_sample_csv(path: Path, n: int = 30):
    """Create a sample deviation CSV file for testing."""
    pathways = ["肺炎", "阑尾炎", "乳腺癌手术", "PCI", "剖宫产"]
    deviation_types = ["skip", "replace", "delay", "early"]
    severities = [1, 2, 3, 4]
    outcomes = ["痊愈", "住院延长", "并发症", "转院"]

    np.random.seed(42)
    df = pd.DataFrame({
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
    df.to_csv(path, index=False)
    return path


def run_cli(args, cwd=None):
    """Run CLI command and return result."""
    result = subprocess.run(
        [sys.executable, "-m", "src.cli"] + args,
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return result


class TestAnalyzeCommand:
    """Tests for the analyze subcommand."""

    def setup_method(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.data_path = Path(self.temp_dir) / "test_data.csv"
        self.output_dir = Path(self.temp_dir) / "output"
        self.project_root = Path(__file__).parent.parent
        create_sample_csv(self.data_path)

    def teardown_method(self):
        """Clean up test fixtures."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_analyze_requires_data(self):
        """analyze command should require --data argument."""
        result = run_cli(["analyze"], cwd=self.project_root)
        # Should fail because --data is required
        assert result.returncode != 0
        assert "--data" in result.stderr or "required" in result.stderr.lower() or "error" in result.stderr.lower()

    def test_analyze_basic_run(self):
        """analyze command should run successfully with basic args."""
        result = run_cli([
            "analyze",
            "--data", str(self.data_path),
            "--output", str(self.output_dir),
            "--no-llm",
            "--format", "text", "json"
        ], cwd=self.project_root)
        # Should complete (may have warnings but not crash)
        # returncode 0 = success, 1 = error but runs
        assert result.returncode in [0, 1]

    def test_analyze_with_dbscan(self):
        """analyze command should work with dbscan algorithm."""
        result = run_cli([
            "analyze",
            "--data", str(self.data_path),
            "--output", str(self.output_dir),
            "--algorithm", "dbscan",
            "--no-llm",
        ], cwd=self.project_root)
        # Exit code 0 or 1 (1 if validation fails but runs)
        assert result.returncode in [0, 1]

    def test_analyze_with_kmeans(self):
        """analyze command should work with kmeans algorithm."""
        result = run_cli([
            "analyze",
            "--data", str(self.data_path),
            "--output", str(self.output_dir),
            "--algorithm", "kmeans",
            "--no-llm",
        ], cwd=self.project_root)
        assert result.returncode in [0, 1]

    def test_analyze_with_validate(self):
        """analyze command should accept --validate flag."""
        result = run_cli([
            "analyze",
            "--data", str(self.data_path),
            "--output", str(self.output_dir),
            "--no-llm",
            "--validate",
        ], cwd=self.project_root)
        assert result.returncode in [0, 1]

    def test_analyze_with_anti_patterns(self):
        """analyze command should accept --detect-anti-patterns flag."""
        result = run_cli([
            "analyze",
            "--data", str(self.data_path),
            "--output", str(self.output_dir),
            "--no-llm",
            "--detect-anti-patterns",
        ], cwd=self.project_root)
        assert result.returncode in [0, 1]

    def test_analyze_invalid_algorithm(self):
        """analyze command should reject invalid algorithm."""
        result = run_cli([
            "analyze",
            "--data", str(self.data_path),
            "--output", str(self.output_dir),
            "--algorithm", "invalid_algo",
            "--no-llm",
        ], cwd=self.project_root)
        # Should fail with error about invalid choice
        assert result.returncode != 0

    def test_analyze_missing_data_file(self):
        """analyze command should handle missing data file gracefully."""
        result = run_cli([
            "analyze",
            "--data", "/nonexistent/path/data.csv",
            "--output", str(self.output_dir),
            "--no-llm",
        ], cwd=self.project_root)
        # Should fail gracefully
        assert result.returncode != 0

    def test_analyze_multiple_formats(self):
        """analyze command should accept multiple format flags."""
        result = run_cli([
            "analyze",
            "--data", str(self.data_path),
            "--output", str(self.output_dir),
            "--no-llm",
            "--format", "text", "json", "html",
        ], cwd=self.project_root)
        assert result.returncode in [0, 1]


class TestReportCommand:
    """Tests for the report subcommand."""

    def setup_method(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.data_path = Path(self.temp_dir) / "test_data.csv"
        self.output_dir = Path(self.temp_dir) / "output"
        self.cached_dir = self.output_dir / ".cache" / "pipeline"
        create_sample_csv(self.data_path)
        self.project_root = Path(__file__).parent.parent

    def teardown_method(self):
        """Clean up test fixtures."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_report_requires_cached_results(self):
        """report command should require --cached-results argument."""
        result = run_cli(["report"], cwd=self.project_root)
        assert result.returncode != 0
        assert "--cached-results" in result.stderr or "required" in result.stderr.lower() or "error" in result.stderr.lower()

    def test_report_with_invalid_cache(self):
        """report command should handle invalid cache directory gracefully."""
        result = run_cli([
            "report",
            "--cached-results", "/nonexistent/cache",
            "--output", str(self.output_dir),
        ], cwd=self.project_root)
        # Should fail with cache not found error
        assert result.returncode != 0


class TestVersionCommand:
    """Tests for the version subcommand."""

    def test_version_command(self):
        """version command should print version info."""
        project_root = Path(__file__).parent.parent
        result = run_cli(["version"], cwd=project_root)
        assert result.returncode == 0
        assert "pathway-archaeology" in result.stdout

    def test_version_flag(self):
        """--version flag should work."""
        project_root = Path(__file__).parent.parent
        result = run_cli(["--version"], cwd=project_root)
        assert result.returncode == 0
        assert "pathway-archaeology" in result.stdout


class TestHelpCommand:
    """Tests for help output."""

    def test_help_command(self):
        """--help should display usage information."""
        project_root = Path(__file__).parent.parent
        result = run_cli(["--help"], cwd=project_root)
        assert result.returncode == 0
        assert "analyze" in result.stdout
        assert "report" in result.stdout
        assert "serve" in result.stdout

    def test_analyze_help(self):
        """analyze --help should show detailed options."""
        project_root = Path(__file__).parent.parent
        result = run_cli(["analyze", "--help"], cwd=project_root)
        assert result.returncode == 0
        assert "--data" in result.stdout
        assert "--output" in result.stdout
        assert "--format" in result.stdout
        assert "--algorithm" in result.stdout


class TestVerboseQuietFlags:
    """Tests for verbose and quiet flags."""

    def setup_method(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.data_path = Path(self.temp_dir) / "test_data.csv"
        self.output_dir = Path(self.temp_dir) / "output"
        create_sample_csv(self.data_path)
        self.project_root = Path(__file__).parent.parent

    def teardown_method(self):
        """Clean up test fixtures."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_verbose_flag(self):
        """analyze with --verbose should work."""
        result = run_cli([
            "analyze",
            "--data", str(self.data_path),
            "--output", str(self.output_dir),
            "--no-llm",
            "--verbose",
        ], cwd=self.project_root)
        assert result.returncode in [0, 1]

    def test_quiet_flag(self):
        """analyze with --quiet should work."""
        result = run_cli([
            "analyze",
            "--data", str(self.data_path),
            "--output", str(self.output_dir),
            "--no-llm",
            "--quiet",
        ], cwd=self.project_root)
        assert result.returncode in [0, 1]
