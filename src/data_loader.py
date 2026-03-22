"""
Data loader module for clinical pathway deviation data.
Supports CSV and database sources.
"""
import pandas as pd
from pathlib import Path
from typing import Optional
from dataclasses import dataclass


REQUIRED_COLUMNS = [
    "patient_id",
    "pathway_id",
    "pathway_name",
    "deviation_type",
    "deviation_step",
    "deviation_reason_free_text",
    "severity",
    "outcome",
    "timestamp",
]

DEVIATION_TYPES = {"skip", "replace", "delay", "early"}
SEVERITY_LEVELS = {1, 2, 3, 4}  # numeric severity: 1=low, 2=medium, 3=high, 4=critical
OUTCOMES = None  # outcomes are free-text, no fixed set


@dataclass
class LoadResult:
    data: pd.DataFrame
    source: str
    num_records: int
    num_columns: int


class DataValidator:
    """Validate deviation data against schema requirements."""

    def __init__(self):
        self.errors: list[str] = []

    def validate(self, df: pd.DataFrame) -> bool:
        """Validate DataFrame and return True if valid."""
        self.errors = []
        self._check_required_columns(df)
        self._check_deviation_types(df)
        self._check_severity_levels(df)
        self._check_outcomes(df)
        self._check_missing_values(df)
        return len(self.errors) == 0

    def _check_required_columns(self, df: pd.DataFrame):
        missing = set(REQUIRED_COLUMNS) - set(df.columns)
        if missing:
            self.errors.append(f"Missing required columns: {missing}")

    def _check_deviation_types(self, df: pd.DataFrame):
        if "deviation_type" in df.columns:
            invalid = set(df["deviation_type"].unique()) - DEVIATION_TYPES
            if invalid:
                self.errors.append(f"Invalid deviation types: {invalid}")

    def _check_severity_levels(self, df: pd.DataFrame):
        if "severity" in df.columns:
            invalid = set(df["severity"].unique()) - SEVERITY_LEVELS
            if invalid:
                self.errors.append(f"Invalid severity levels: {invalid}")

    def _check_outcomes(self, df: pd.DataFrame):
        # outcomes are free-text clinical descriptions, no fixed set to validate against
        pass

    def _check_missing_values(self, df: pd.DataFrame):
        # deviation_reason_free_text can be null
        critical_cols = ["patient_id", "pathway_name", "deviation_type", "severity"]
        for col in critical_cols:
            if col in df.columns and df[col].isnull().any():
                null_count = df[col].isnull().sum()
                self.errors.append(f"Column '{col}' has {null_count} null values")

    def get_report(self) -> str:
        """Return validation report as string."""
        if not self.errors:
            return "Validation passed: no errors found."
        return "Validation failed:\n" + "\n".join(f"  - {e}" for e in self.errors)


class CSVLoader:
    """Load deviation data from CSV files."""

    def __init__(self, file_path: str):
        self.file_path = Path(file_path)

    def load(self) -> pd.DataFrame:
        """Load and return DataFrame from CSV."""
        if not self.file_path.exists():
            raise FileNotFoundError(f"CSV file not found: {self.file_path}")

        df = pd.read_csv(self.file_path)
        df = self._normalize_columns(df)
        return df

    def _normalize_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Normalize column names to lowercase with underscores."""
        df.columns = df.columns.str.lower().str.strip().str.replace(" ", "_")
        return df


class DatabaseLoader:
    """Load deviation data from SQLAlchemy-supported databases."""

    def __init__(self, connection_string: str, table_name: str = "deviations"):
        self.connection_string = connection_string
        self.table_name = table_name

    def load(self) -> pd.DataFrame:
        """Load and return DataFrame from database."""
        from sqlalchemy import create_engine, text

        engine = create_engine(self.connection_string)
        with engine.connect() as conn:
            df = pd.read_sql(text(f"SELECT * FROM {self.table_name}"), conn)
        df = self._normalize_columns(df)
        return df

    def _normalize_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Normalize column names."""
        df.columns = df.columns.str.lower().str.strip().str.replace(" ", "_")
        return df


class DataLoader:
    """
    Unified data loader that dispatches to CSV or database loader.
    """

    def __init__(self, source: str):
        self.source = source
        self.validator = DataValidator()

    def load(self) -> LoadResult:
        """
        Load data from the given source (file path or database connection string).
        Returns LoadResult with data and metadata.
        """
        if self._is_database_connection(self.source):
            loader = DatabaseLoader(self.source)
        else:
            loader = CSVLoader(self.source)

        df = loader.load()

        if not self.validator.validate(df):
            raise ValueError(f"Data validation failed:\n{self.validator.get_report()}")

        return LoadResult(
            data=df,
            source=self.source,
            num_records=len(df),
            num_columns=len(df.columns),
        )

    def _is_database_connection(self, source: str) -> bool:
        """Detect if source is a database connection string."""
        db_prefixes = ("postgresql://", "mysql://", "sqlite://", "mssql://")
        return any(source.startswith(prefix) for prefix in db_prefixes)


def load_deviation_data(source: str) -> pd.DataFrame:
    """
    Convenience function to load deviation data.
    """
    loader = DataLoader(source)
    result = loader.load()
    return result.data
