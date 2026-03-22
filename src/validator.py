"""
Cluster validation module for clinical coherence.
Validates clustering results to ensure clusters make clinical sense.
"""
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Optional
import logging

logger = logging.getLogger(__name__)


@dataclass
class ValidationResult:
    """Result of cluster validation."""
    is_valid: bool
    min_cluster_size_ok: bool
    max_outlier_ratio_ok: bool
    all_cluster_purity_ok: bool
    warnings: list[str]
    suggestions: list[str]
    cluster_validations: dict[int, dict]


class ClusterValidator:
    """
    Validate clustering results for clinical coherence.

    Checks:
    - Minimum cluster size threshold (configurable, default >= 3)
    - Maximum outlier ratio (configurable, default <= 30%%)
    - Cluster purity: dominant deviation_type ratio per cluster
    """

    def __init__(
        self,
        min_cluster_size: int = 3,
        max_outlier_ratio: float = 0.30,
        min_purity_threshold: float = 0.5,
    ):
        """
        Initialize validator with thresholds.

        Args:
            min_cluster_size: Minimum required size for a valid cluster
            max_outlier_ratio: Maximum allowed ratio of outliers (0.0 to 1.0)
            min_purity_threshold: Minimum ratio of dominant deviation type in a cluster
        """
        self.min_cluster_size = min_cluster_size
        self.max_outlier_ratio = max_outlier_ratio
        self.min_purity_threshold = min_purity_threshold

    def validate(
        self,
        labels: np.ndarray,
        df: Optional[pd.DataFrame] = None,
    ) -> ValidationResult:
        """
        Validate clustering results.

        Args:
            labels: Cluster labels from clustering (includes -1 for outliers)
            df: Optional DataFrame with deviation data for purity calculation

        Returns:
            ValidationResult with validation status and details
        """
        warnings: list[str] = []
        suggestions: list[str] = []
        cluster_validations: dict[int, dict] = {}

        # Check 1: Minimum cluster size
        unique_labels = set(labels)
        non_outlier_labels = [l for l in unique_labels if l != -1]
        min_size_ok = True

        for label in non_outlier_labels:
            cluster_size = int(np.sum(labels == label))
            size_ok = cluster_size >= self.min_cluster_size
            cluster_validations[int(label)] = {
                "size": cluster_size,
                "size_ok": size_ok,
            }
            if not size_ok:
                min_size_ok = False
                warnings.append(
                    f"Cluster {label} has only {cluster_size} samples "
                    f"(min required: {self.min_cluster_size})"
                )
                suggestions.append(
                    f"Increase DBSCAN eps or decrease min_samples to merge "
                    f"small cluster {label} with nearby clusters"
                )

        # Check 2: Maximum outlier ratio
        n_total = len(labels)
        n_outliers = int(np.sum(labels == -1))
        outlier_ratio = n_outliers / n_total if n_total > 0 else 0.0
        max_outlier_ok = outlier_ratio <= self.max_outlier_ratio

        if not max_outlier_ok:
            warnings.append(
                f"Outlier ratio is {outlier_ratio:.1%} "
                f"(max allowed: {self.max_outlier_ratio:.1%})"
            )
            suggestions.append(
                f"Decrease DBSCAN eps to include more points in clusters, "
                f"or decrease min_samples to make clustering less strict"
            )

        # Check 3: Cluster purity (deviation type consistency)
        all_purity_ok = True
        if df is not None and "deviation_type" in df.columns:
            for label in non_outlier_labels:
                mask = labels == label
                cluster_df = df[mask]

                if len(cluster_df) == 0:
                    continue

                dev_type_counts = cluster_df["deviation_type"].value_counts()
                dominant_type = dev_type_counts.index[0]
                dominant_count = dev_type_counts.iloc[0]
                purity = dominant_count / len(cluster_df)

                cluster_validations[int(label)]["purity"] = round(purity, 3)
                cluster_validations[int(label)]["dominant_deviation_type"] = dominant_type

                if purity < self.min_purity_threshold:
                    all_purity_ok = False
                    warnings.append(
                        f"Cluster {label} has low purity ({purity:.1%}) - "
                        f"mixed deviation types: {dict(dev_type_counts)}"
                    )
                    suggestions.append(
                        f"Cluster {label} contains mixed deviation types. "
                        f"Consider adjusting features or increasing eps to "
                        f"separate different deviation patterns"
                    )
        else:
            # No DataFrame provided - mark purity as unknown
            for label in non_outlier_labels:
                if int(label) not in cluster_validations:
                    cluster_validations[int(label)]["purity"] = None
                    cluster_validations[int(label)]["dominant_deviation_type"] = None

        is_valid = min_size_ok and max_outlier_ok and all_purity_ok

        return ValidationResult(
            is_valid=is_valid,
            min_cluster_size_ok=min_size_ok,
            max_outlier_ratio_ok=max_outlier_ok,
            all_cluster_purity_ok=all_purity_ok,
            warnings=warnings,
            suggestions=suggestions,
            cluster_validations=cluster_validations,
        )

    def print_validation_report(self, result: ValidationResult) -> str:
        """
        Generate a human-readable validation report.

        Args:
            result: ValidationResult from validate()

        Returns:
            Formatted string report
        """
        lines = ["=" * 60]
        lines.append("CLINICAL CLUSTER VALIDATION REPORT")
        lines.append("=" * 60)

        # Overall status
        status = "PASSED" if result.is_valid else "FAILED"
        lines.append(f"\nOverall Status: {status}")
        lines.append("-" * 40)

        # Summary of checks
        lines.append("\nValidation Checks:")
        lines.append(
            f"  Min Cluster Size (>= {self.min_cluster_size}): "
            f"{'PASS' if result.min_cluster_size_ok else 'FAIL'}"
        )
        lines.append(
            f"  Max Outlier Ratio (<= {self.max_outlier_ratio:.1%}): "
            f"{'PASS' if result.max_outlier_ratio_ok else 'FAIL'}"
        )
        lines.append(
            f"  Cluster Purity (>= {self.min_purity_threshold:.1%}): "
            f"{'PASS' if result.all_cluster_purity_ok else 'FAIL'}"
        )

        # Per-cluster details
        if result.cluster_validations:
            lines.append("\nPer-Cluster Details:")
            lines.append("-" * 40)
            lines.append(
                f"{'Cluster':<10} {'Size':<8} {'Size OK':<10} {'Purity':<10} {'Dominant Type':<20}"
            )
            lines.append("-" * 60)

            for cluster_id in sorted(result.cluster_validations.keys()):
                cv = result.cluster_validations[cluster_id]
                size_ok_str = "PASS" if cv.get("size_ok", False) else "FAIL"
                purity = cv.get("purity")
                purity_str = f"{purity:.1%}" if purity is not None else "N/A"
                dom_type = cv.get("dominant_deviation_type", "N/A")
                if dom_type and len(str(dom_type)) > 18:
                    dom_type = str(dom_type)[:18] + "..."

                lines.append(
                    f"{cluster_id:<10} {cv['size']:<8} {size_ok_str:<10} "
                    f"{purity_str:<10} {str(dom_type):<20}"
                )

        # Warnings
        if result.warnings:
            lines.append("\nWarnings:")
            lines.append("-" * 40)
            for warning in result.warnings:
                lines.append(f"  ! {warning}")

        # Suggestions
        if result.suggestions:
            lines.append("\nSuggestions for Improvement:")
            lines.append("-" * 40)
            for i, suggestion in enumerate(result.suggestions, 1):
                lines.append(f"  {i}. {suggestion}")

        lines.append("=" * 60)

        return "\n".join(lines)


def validate_clusters_cli(
    labels: np.ndarray,
    df: Optional[pd.DataFrame] = None,
    min_cluster_size: int = 3,
    max_outlier_ratio: float = 0.30,
    min_purity_threshold: float = 0.5,
) -> ValidationResult:
    """
    Convenience function to validate clusters from CLI.

    Args:
        labels: Cluster labels
        df: Optional DataFrame with deviation data
        min_cluster_size: Minimum cluster size threshold
        max_outlier_ratio: Maximum outlier ratio
        min_purity_threshold: Minimum cluster purity

    Returns:
        ValidationResult
    """
    validator = ClusterValidator(
        min_cluster_size=min_cluster_size,
        max_outlier_ratio=max_outlier_ratio,
        min_purity_threshold=min_purity_threshold,
    )
    result = validator.validate(labels, df)
    report = validator.print_validation_report(result)
    print(report)
    return result
