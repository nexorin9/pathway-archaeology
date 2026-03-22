"""
Unit tests for DataValidator in data_loader module.
"""
import pytest
import pandas as pd
import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from data_loader import DataValidator, CSVLoader, DataLoader, LoadResult, REQUIRED_COLUMNS


class TestDataValidator:
    """Test cases for DataValidator class."""

    def setup_method(self):
        """Set up test fixtures."""
        self.validator = DataValidator()
        self.valid_df = pd.DataFrame({
            "patient_id": ["P001", "P002"],
            "pathway_id": ["CP001", "CP001"],
            "pathway_name": ["肺炎", "肺炎"],
            "deviation_type": ["delay", "skip"],
            "deviation_step": ["step1", "step2"],
            "deviation_reason_free_text": ["reason1", None],  # nullable
            "severity": [1, 2],  # numeric severity
            "outcome": ["痊愈", "痊愈但住院延长"],
            "timestamp": ["2024-01-01T08:00:00", "2024-01-02T09:00:00"],
        })

    def test_validate_valid_data(self):
        """Test validation passes for valid data."""
        validator = DataValidator()
        assert validator.validate(self.valid_df) is True
        assert len(validator.errors) == 0

    def test_missing_required_columns(self):
        """Test detection of missing required columns."""
        df = pd.DataFrame({
            "patient_id": ["P001"],
            "pathway_name": ["肺炎"],
            # missing other required columns
        })
        validator = DataValidator()
        result = validator.validate(df)
        assert result is False
        assert any("Missing required columns" in e for e in validator.errors)

    def test_invalid_deviation_type(self):
        """Test detection of invalid deviation types."""
        df = self.valid_df.copy()
        df.loc[0, "deviation_type"] = "invalid_type"
        validator = DataValidator()
        result = validator.validate(df)
        assert result is False
        assert any("Invalid deviation types" in e for e in validator.errors)

    def test_severity_numeric_validation(self):
        """Test numeric severity values are accepted."""
        df = self.valid_df.copy()
        # severity 1-4 should be valid
        df["severity"] = [1, 2]
        validator = DataValidator()
        # Should not raise error for numeric severity
        result = validator.validate(df)
        # No errors should be raised for numeric severity values 1-4
        assert result is True

    def test_null_in_critical_column(self):
        """Test detection of null values in critical columns."""
        df = self.valid_df.copy()
        df.loc[0, "patient_id"] = None
        validator = DataValidator()
        result = validator.validate(df)
        assert result is False
        assert any("patient_id" in e and "null" in e.lower() for e in validator.errors)

    def test_null_in_optional_column_allowed(self):
        """Test that null values in deviation_reason_free_text are allowed."""
        df = self.valid_df.copy()
        df.loc[0, "deviation_reason_free_text"] = None
        validator = DataValidator()
        result = validator.validate(df)
        assert result is True

    def test_get_report_no_errors(self):
        """Test validation report when no errors."""
        validator = DataValidator()
        validator.validate(self.valid_df)
        report = validator.get_report()
        assert "passed" in report.lower()

    def test_get_report_with_errors(self):
        """Test validation report with errors."""
        df = pd.DataFrame({"patient_id": []})  # empty, missing columns
        validator = DataValidator()
        validator.validate(df)
        report = validator.get_report()
        assert "failed" in report.lower() or "error" in report.lower()


class TestCSVLoader:
    """Test cases for CSVLoader class."""

    def test_load_existing_file(self):
        """Test loading an existing CSV file."""
        csv_path = Path(__file__).parent.parent / "data" / "sample_deviations.csv"
        if csv_path.exists():
            loader = CSVLoader(str(csv_path))
            df = loader.load()
            assert isinstance(df, pd.DataFrame)
            assert len(df) > 0

    def test_load_nonexistent_file_raises(self):
        """Test that loading nonexistent file raises FileNotFoundError."""
        loader = CSVLoader("/nonexistent/path/file.csv")
        with pytest.raises(FileNotFoundError):
            loader.load()

    def test_column_normalization(self):
        """Test that column names are normalized to lowercase."""
        csv_path = Path(__file__).parent.parent / "data" / "sample_deviations.csv"
        if csv_path.exists():
            loader = CSVLoader(str(csv_path))
            df = loader.load()
            # All columns should be lowercase
            for col in df.columns:
                assert col == col.lower() or col == col.replace(" ", "_")


class TestDataLoader:
    """Test cases for DataLoader unified interface."""

    def test_is_database_connection(self):
        """Test detection of database connection strings."""
        loader = DataLoader("postgresql://user:pass@localhost/db")
        assert loader._is_database_connection("postgresql://user:pass@localhost/db") is True

        loader = DataLoader("sqlite:///test.db")
        assert loader._is_database_connection("sqlite:///test.db") is True

        loader = DataLoader("mysql://user:pass@localhost/db")
        assert loader._is_database_connection("mysql://user:pass@localhost/db") is True

        loader = DataLoader("/path/to/file.csv")
        assert loader._is_database_connection("/path/to/file.csv") is False


class TestLoadResult:
    """Test cases for LoadResult dataclass."""

    def test_load_result_creation(self):
        """Test LoadResult dataclass creation."""
        df = pd.DataFrame({"a": [1, 2, 3]})
        result = LoadResult(
            data=df,
            source="test.csv",
            num_records=3,
            num_columns=1
        )
        assert result.num_records == 3
        assert result.num_columns == 1
        assert result.source == "test.csv"


class TestIntegration:
    """Integration tests for data loading flow."""

    def test_load_sample_deviations(self):
        """Test loading the sample deviations CSV."""
        csv_path = Path(__file__).parent.parent / "data" / "sample_deviations.csv"
        if csv_path.exists():
            loader = DataLoader(str(csv_path))
            result = loader.load()
            assert isinstance(result, LoadResult)
            assert result.num_records >= 50  # at least 50 records as per spec
            assert result.data is not None
