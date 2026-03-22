"""
Exploratory analysis module for clinical pathway deviation data.
Provides pathway-level deviation rates, temporal analysis, severity heatmaps,
and outlier patient identification.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional
from dataclasses import dataclass
from collections import defaultdict

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


@dataclass
class PathwayDeviationRate:
    """Deviation rate for a single pathway."""
    pathway_name: str
    total_deviations: int
    total_cases: int
    deviation_rate: float


@dataclass
class TemporalTrend:
    """Temporal deviation trend."""
    period: str
    deviation_count: int
    deviation_rate: float
    dominant_type: str


@dataclass
class OutlierPatient:
    """Patient flagged as outlier."""
    patient_id: str
    deviation_count: int
    high_severity_count: int
    pathways: list[str]
    deviation_types: list[str]
    risk_level: str  # "high", "medium", "low"


class PathwayDeviationRater:
    """Rank pathways by deviation rate."""

    def __init__(self, df: pd.DataFrame):
        self.df = df

    def compute_rates(self) -> list[PathwayDeviationRate]:
        """
        Compute deviation rate per pathway.
        Deviation rate = total deviations / total cases for that pathway.
        Since we only have deviation records, we use deviation count as proxy.
        """
        # Count deviations per pathway
        pathway_deviations = self.df.groupby("pathway_name").size()
        # Total cases per pathway (from pathway_id unique count per pathway)
        # Using pathway_id count as proxy for total cases
        pathway_cases = self.df.groupby("pathway_name")["pathway_id"].nunique()

        # If we don't have true case counts, use deviation count as the rate base
        # and calculate relative rates
        total_devs = pathway_deviations.sum()
        total_cases_estimate = self.df["patient_id"].nunique()

        results = []
        for pathway in pathway_deviations.index:
            devs = pathway_deviations[pathway]
            # Use unique patients per pathway as case estimate
            cases = self.df[self.df["pathway_name"] == pathway]["patient_id"].nunique()
            rate = devs / cases if cases > 0 else 0
            results.append(PathwayDeviationRate(
                pathway_name=pathway,
                total_deviations=devs,
                total_cases=cases,
                deviation_rate=rate,
            ))

        # Sort by deviation rate descending
        results.sort(key=lambda x: x.deviation_rate, reverse=True)
        return results

    def get_summary_table(self) -> pd.DataFrame:
        """Return summary DataFrame sorted by deviation rate."""
        rates = self.compute_rates()
        return pd.DataFrame([
            {
                "pathway": r.pathway_name,
                "deviations": r.total_deviations,
                "cases": r.total_cases,
                "rate": r.deviation_rate,
                "rate_pct": f"{r.deviation_rate * 100:.1f}%",
            }
            for r in rates
        ])


class TemporalAnalyzer:
    """Analyze deviation patterns over time."""

    def __init__(self, df: pd.DataFrame):
        self.df = df
        self._parse_timestamps()

    def _parse_timestamps(self):
        """Parse timestamp column to datetime."""
        if "timestamp" in self.df.columns:
            self.df = self.df.copy()
            self.df["timestamp_dt"] = pd.to_datetime(self.df["timestamp"], errors="coerce")

    def compute_monthly_trends(self) -> list[TemporalTrend]:
        """Compute monthly deviation trends."""
        if "timestamp_dt" not in self.df.columns:
            return []

        self.df["year_month"] = self.df["timestamp_dt"].dt.to_period("M")
        monthly = self.df.groupby("year_month").agg(
            deviation_count=("patient_id", "count"),
            dominant_type=("deviation_type", lambda x: x.value_counts().index[0] if len(x) > 0 else "N/A"),
        ).reset_index()

        # Calculate monthly rates (deviations per unique patients that month)
        monthly["unique_patients"] = self.df.groupby("year_month")["patient_id"].nunique().values
        monthly["deviation_rate"] = monthly["deviation_count"] / monthly["unique_patients"]

        trends = []
        for _, row in monthly.iterrows():
            trends.append(TemporalTrend(
                period=str(row["year_month"]),
                deviation_count=row["deviation_count"],
                deviation_rate=row["deviation_rate"],
                dominant_type=row["dominant_type"],
            ))
        return trends

    def compute_quarterly_trends(self) -> list[TemporalTrend]:
        """Compute quarterly deviation trends."""
        if "timestamp_dt" not in self.df.columns:
            return []

        self.df["year_quarter"] = self.df["timestamp_dt"].dt.to_period("Q")
        quarterly = self.df.groupby("year_quarter").agg(
            deviation_count=("patient_id", "count"),
            dominant_type=("deviation_type", lambda x: x.value_counts().index[0] if len(x) > 0 else "N/A"),
        ).reset_index()

        quarterly["unique_patients"] = self.df.groupby("year_quarter")["patient_id"].nunique().values
        quarterly["deviation_rate"] = quarterly["deviation_count"] / quarterly["unique_patients"]

        trends = []
        for _, row in quarterly.iterrows():
            trends.append(TemporalTrend(
                period=str(row["year_quarter"]),
                deviation_count=row["deviation_count"],
                deviation_rate=row["deviation_rate"],
                dominant_type=row["dominant_type"],
            ))
        return trends

    def get_temporal_chart(self, output_dir: str, period: str = "monthly") -> Optional[str]:
        """Generate temporal trend chart."""
        if not HAS_MATPLOTLIB:
            return None

        trends = self.compute_monthly_trends() if period == "monthly" else self.compute_quarterly_trends()
        if not trends:
            return None

        fig, axes = plt.subplots(2, 1, figsize=(10, 8))

        periods = [t.period for t in trends]
        counts = [t.deviation_count for t in trends]
        rates = [t.deviation_rate for t in trends]

        # Deviation count bar chart
        axes[0].bar(periods, counts, color="steelblue", alpha=0.7)
        axes[0].set_title(f"Deviation Count by {period.capitalize()}")
        axes[0].set_ylabel("Count")
        axes[0].tick_params(axis="x", rotation=45)

        # Deviation rate line chart
        axes[1].plot(periods, rates, marker="o", color="coral", linewidth=2)
        axes[1].set_title(f"Deviation Rate by {period.capitalize()}")
        axes[1].set_ylabel("Rate (deviations per patient)")
        axes[1].tick_params(axis="x", rotation=45)

        plt.tight_layout()
        output_path = Path(output_dir) / f"temporal_trends_{period}.png"
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()
        return str(output_path)


class SeverityHeatmap:
    """Generate severity heatmap by pathway and deviation type."""

    def __init__(self, df: pd.DataFrame):
        self.df = df

    def compute_matrix(self) -> pd.DataFrame:
        """
        Compute severity x pathway matrix.
        Values are average severity per pathway x deviation_type combination.
        """
        pivot = self.df.pivot_table(
            values="severity",
            index="pathway_name",
            columns="deviation_type",
            aggfunc="mean",
        )
        return pivot

    def compute_count_matrix(self) -> pd.DataFrame:
        """Compute count matrix instead of severity."""
        pivot = self.df.pivot_table(
            values="severity",
            index="pathway_name",
            columns="deviation_type",
            aggfunc="count",
        )
        return pivot

    def get_heatmap(self, output_dir: str, metric: str = "severity") -> Optional[str]:
        """Generate heatmap chart."""
        if not HAS_MATPLOTLIB:
            return None

        matrix = self.compute_matrix() if metric == "severity" else self.compute_count_matrix()

        fig, ax = plt.subplots(figsize=(10, 6))
        sns.heatmap(
            matrix,
            annot=True,
            fmt=".1f" if metric == "severity" else "g",
            cmap="YlOrRd",
            ax=ax,
            linewidths=0.5,
            cbar_kws={"label": f"Avg {metric.capitalize()}" if metric == "severity" else "Count"},
        )
        ax.set_title(f"{metric.capitalize()} Heatmap: Pathway x Deviation Type")
        ax.set_xlabel("Deviation Type")
        ax.set_ylabel("Clinical Pathway")

        plt.tight_layout()
        output_path = Path(output_dir) / f"severity_heatmap_{metric}.png"
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()
        return str(output_path)


class OutlierPatientAnalyzer:
    """Identify outlier patients with unusual deviation patterns."""

    def __init__(self, df: pd.DataFrame, threshold_deviations: int = 3, high_severity_threshold: int = 3):
        self.df = df
        self.threshold_deviations = threshold_deviations
        self.high_severity_threshold = high_severity_threshold

    def identify_outliers(self) -> list[OutlierPatient]:
        """Identify patients with >N deviations or multiple high-severity deviations."""
        patient_stats = self.df.groupby("patient_id").agg(
            deviation_count=("deviation_type", "count"),
            high_severity_count=("severity", lambda x: (x >= self.high_severity_threshold).sum()),
            pathways=("pathway_name", lambda x: list(x.unique())),
            deviation_types=("deviation_type", lambda x: list(x.unique())),
        ).reset_index()

        outliers = []
        for _, row in patient_stats.iterrows():
            risk_level = "low"
            if row["deviation_count"] > self.threshold_deviations or row["high_severity_count"] >= 2:
                risk_level = "high"
            elif row["deviation_count"] > 2 or row["high_severity_count"] >= 1:
                risk_level = "medium"

            if risk_level != "low":
                outliers.append(OutlierPatient(
                    patient_id=row["patient_id"],
                    deviation_count=row["deviation_count"],
                    high_severity_count=row["high_severity_count"],
                    pathways=row["pathways"],
                    deviation_types=row["deviation_types"],
                    risk_level=risk_level,
                ))

        # Sort by risk level and deviation count
        risk_order = {"high": 0, "medium": 1, "low": 2}
        outliers.sort(key=lambda x: (risk_order[x.risk_level], -x.deviation_count))
        return outliers

    def get_summary_table(self) -> pd.DataFrame:
        """Return outlier summary as DataFrame."""
        outliers = self.identify_outliers()
        if not outliers:
            return pd.DataFrame(columns=["patient_id", "deviations", "high_severity", "risk", "pathways", "types"])

        return pd.DataFrame([
            {
                "patient_id": o.patient_id,
                "deviations": o.deviation_count,
                "high_severity": o.high_severity_count,
                "risk": o.risk_level,
                "pathways": ", ".join(o.pathways),
                "types": ", ".join(o.deviation_types),
            }
            for o in outliers
        ])


class ExploratoryAnalyzer:
    """Unified exploratory analysis coordinator."""

    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.pathway_rater = PathwayDeviationRater(df)
        self.temporal_analyzer = TemporalAnalyzer(df)
        self.severity_heatmap = SeverityHeatmap(df)
        self.outlier_analyzer = OutlierPatientAnalyzer(df)

    def run_all(self, output_dir: str) -> dict:
        """
        Run all exploratory analyses and save charts.
        Returns dict with analysis results and chart paths.
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        results = {}

        # Pathway deviation rates
        results["pathway_rates"] = self.pathway_rater.get_summary_table()

        # Temporal trends
        monthly_chart = self.temporal_analyzer.get_temporal_chart(output_dir, "monthly")
        quarterly_chart = self.temporal_analyzer.get_temporal_chart(output_dir, "quarterly")
        results["temporal_charts"] = {
            "monthly": monthly_chart,
            "quarterly": quarterly_chart,
        }
        results["monthly_trends"] = self.temporal_analyzer.compute_monthly_trends()
        results["quarterly_trends"] = self.temporal_analyzer.compute_quarterly_trends()

        # Severity heatmaps
        severity_chart = self.severity_heatmap.get_heatmap(output_dir, "severity")
        count_chart = self.severity_heatmap.get_heatmap(output_dir, "count")
        results["heatmap_charts"] = {
            "severity": severity_chart,
            "count": count_chart,
        }

        # Outlier patients
        results["outliers"] = self.outlier_analyzer.get_summary_table()

        return results
