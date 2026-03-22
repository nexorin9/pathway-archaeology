"""
Core analysis pipeline for clinical pathway deviation archaeology.
Orchestrates: load data -> encode -> cluster -> validate -> LLM analyze -> generate report.
"""
import os
import json
import pickle
from pathlib import Path
from typing import Optional, Callable
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

try:
    from .data_loader import DataLoader, LoadResult
    from .encoder import DeviationEncoder
    from .clusterer import DBSCANClusterer, KMeansClusterer, ClusterEvaluator, ClusterSummaryGenerator, ClusterResult
    from .validator import ClusterValidator, ValidationResult
    from .llm_analyzer import LLMWrapper, ClusterAnalyzer, ClusterInsight
    from .reporter import Reporter, ReportMetadata
    from .exploratory import ExploratoryAnalyzer
    from .config import load_config
except ImportError:
    # For direct execution or testing
    from data_loader import DataLoader, LoadResult
    from encoder import DeviationEncoder
    from clusterer import DBSCANClusterer, KMeansClusterer, ClusterEvaluator, ClusterSummaryGenerator, ClusterResult
    from validator import ClusterValidator, ValidationResult
    from llm_analyzer import LLMWrapper, ClusterAnalyzer, ClusterInsight
    from reporter import Reporter, ReportMetadata
    from exploratory import ExploratoryAnalyzer
    from config import load_config


PipelineStage = str

PIPELINE_STAGES = [
    "loading",
    "encoding",
    "clustering",
    "validating",
    "analyzing",
    "reporting",
]


@dataclass
class PipelineResult:
    """Container for pipeline execution results."""
    success: bool
    stages_completed: list[PipelineStage]
    load_result: Optional[LoadResult] = None
    features: Optional[np.ndarray] = None
    cluster_result: Optional[ClusterResult] = None
    validation_result: Optional[ValidationResult] = None
    cluster_insights: Optional[dict[int, ClusterInsight]] = None
    cluster_summaries: Optional[dict] = None
    evaluation_metrics: Optional[dict] = None
    exploratory_results: Optional[dict] = None
    report_files: Optional[dict] = None
    error: Optional[str] = None


class ProgressCallback:
    """Container for progress callbacks per stage."""

    def __init__(self):
        self._callbacks: dict[PipelineStage, Callable[[str, int, int], None]] = {}

    def register(self, stage: PipelineStage, callback: Callable[[str, int, int], None]):
        """Register a callback for a specific stage."""
        self._callbacks[stage] = callback

    def emit(self, stage: PipelineStage, current: int, total: int, message: str = ""):
        """Emit progress for a stage."""
        if stage in self._callbacks:
            self._callbacks[stage](message, current, total)


class AnalysisPipeline:
    """
    Orchestrates the full deviation analysis pipeline.

    Flow: load data -> encode -> cluster -> validate -> LLM analyze -> generate report
    Supports progress callbacks and interrupt/resume via cache files.
    """

    def __init__(
        self,
        config: Optional[dict] = None,
        output_dir: str = "output",
        cache_dir: str = "cache",
        progress_callback: Optional[ProgressCallback] = None,
    ):
        """
        Initialize the pipeline.

        Args:
            config: Configuration dict (uses load_config() if not provided)
            output_dir: Directory for final output files
            cache_dir: Directory for intermediate cache files
            progress_callback: Optional progress callback handler
        """
        self.config = config or load_config()
        self.output_dir = Path(output_dir)
        self.cache_dir = Path(cache_dir)
        self.progress = progress_callback or ProgressCallback()

        # Internal state
        self._df: Optional[pd.DataFrame] = None
        self._features: Optional[np.ndarray] = None
        self._encoder: Optional[DeviationEncoder] = None
        self._cluster_result: Optional[ClusterResult] = None
        self._summaries: list = []
        self._validation_result: Optional[ValidationResult] = None
        self._insights: dict[int, ClusterInsight] = {}

        # Cache file paths
        self._cache_dir = self.cache_dir / "pipeline"
        self._df_cache = self._cache_dir / "df.pkl"
        self._features_cache = self._cache_dir / "features.npy"
        self._encoder_cache = self._cache_dir / "encoder.pkl"
        self._cluster_cache = self._cache_dir / "cluster_result.pkl"
        self._summaries_cache = self._cache_dir / "summaries.pkl"
        self._state_file = self._cache_dir / "state.json"

    def _ensure_dirs(self):
        """Ensure output and cache directories exist."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._cache_dir.mkdir(parents=True, exist_ok=True)

    def _emit_progress(self, stage: PipelineStage, current: int, total: int, message: str = ""):
        """Emit progress update."""
        self.progress.emit(stage, current, total, message)

    def _save_state(self, stage: PipelineStage):
        """Save pipeline state to cache for interrupt/resume."""
        state = {
            "last_completed_stage": stage,
            "has_df": self._df is not None,
            "has_features": self._features is not None,
            "has_cluster_result": self._cluster_result is not None,
            "has_summaries": len(self._summaries) > 0,
            "has_insights": len(self._insights) > 0,
        }
        with open(self._state_file, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2)

        # Save intermediate data
        if self._df is not None:
            with open(self._df_cache, "wb") as f:
                pickle.dump(self._df, f)
        if self._features is not None:
            np.save(self._features_cache, self._features)
        if self._encoder is not None:
            with open(self._encoder_cache, "wb") as f:
                pickle.dump(self._encoder, f)
        if self._cluster_result is not None:
            with open(self._cluster_cache, "wb") as f:
                pickle.dump(self._cluster_result, f)
        if self._summaries:
            with open(self._summaries_cache, "wb") as f:
                pickle.dump(self._summaries, f)

    def _load_state(self) -> Optional[PipelineStage]:
        """Load pipeline state from cache. Returns last completed stage or None."""
        if not self._state_file.exists():
            return None

        with open(self._state_file, "r", encoding="utf-8") as f:
            state = json.load(f)

        # Restore intermediate data
        if self._df_cache.exists():
            with open(self._df_cache, "rb") as f:
                self._df = pickle.load(f)

        if self._features_cache.exists():
            self._features = np.load(self._features_cache)

        if self._encoder_cache.exists():
            with open(self._encoder_cache, "rb") as f:
                self._encoder = pickle.load(f)

        if self._cluster_cache.exists():
            with open(self._cluster_cache, "rb") as f:
                self._cluster_result = pickle.load(f)

        if self._summaries_cache.exists():
            with open(self._summaries_cache, "rb") as f:
                self._summaries = pickle.load(f)

        return state.get("last_completed_stage")

    def _clear_cache(self):
        """Clear all cache files."""
        for f in self._cache_dir.glob("*"):
            if f.is_file():
                f.unlink()

    def run(
        self,
        data_path: str,
        algorithm: str = "dbscan",
        run_llm: bool = True,
        report_formats: Optional[list[str]] = None,
        skip_stages: Optional[list[PipelineStage]] = None,
    ) -> PipelineResult:
        """
        Run the full analysis pipeline.

        Args:
            data_path: Path to deviation data (CSV or DB connection string)
            algorithm: 'dbscan' or 'kmeans' for clustering
            run_llm: Whether to run LLM analysis (can be disabled for testing)
            report_formats: List of report formats ('text', 'json', 'html')
            skip_stages: List of stages to skip (for resume functionality)

        Returns:
            PipelineResult with all outputs and metadata
        """
        self._ensure_dirs()
        skip_stages = skip_stages or []
        report_formats = report_formats or ["text", "json", "html"]

        stages_completed: list[PipelineStage] = []
        result = PipelineResult(success=False, stages_completed=stages_completed)

        try:
            # Stage 1: Load data
            if "loading" not in skip_stages:
                self._emit_progress("loading", 0, 1, "Loading deviation data...")
                loader = DataLoader(data_path)
                load_result = loader.load()
                self._df = load_result.data
                self._emit_progress("loading", 1, 1, f"Loaded {len(self._df)} records")
                stages_completed.append("loading")
                self._save_state("loading")

            # Stage 2: Encode
            if "encoding" not in skip_stages:
                self._emit_progress("encoding", 0, 1, "Encoding deviation features...")
                self._encoder = DeviationEncoder(upweight_severity=True)
                self._features = self._encoder.fit_transform(self._df)
                self._emit_progress("encoding", 1, 1, f"Feature matrix shape: {self._features.shape}")
                stages_completed.append("encoding")
                self._save_state("encoding")

            # Stage 3: Cluster
            if "clustering" not in skip_stages:
                self._emit_progress("clustering", 0, 1, "Clustering deviations...")
                if algorithm.lower() == "dbscan":
                    min_samples = self.config.get("DBSCAN_MIN_SAMPLES", 5)
                    clusterer = DBSCANClusterer(min_samples=min_samples)
                else:
                    clusterer = KMeansClusterer(max_k=10)

                self._cluster_result = clusterer.fit_predict(self._features)
                self._emit_progress(
                    "clustering", 1, 1,
                    f"Found {self._cluster_result.n_clusters} clusters, "
                    f"{self._cluster_result.n_outliers} outliers"
                )
                stages_completed.append("clustering")
                self._save_state("clustering")

            # Stage 4: Validate
            if "validating" not in skip_stages:
                self._emit_progress("validating", 0, 1, "Validating cluster quality...")
                validator = ClusterValidator(
                    min_cluster_size=3,
                    max_outlier_ratio=0.30,
                    min_purity_threshold=0.5,
                )
                self._validation_result = validator.validate(
                    self._cluster_result.labels, self._df
                )
                validation_msg = "VALID" if self._validation_result.is_valid else "WITH WARNINGS"
                self._emit_progress("validating", 1, 1, f"Validation: {validation_msg}")
                stages_completed.append("validating")
                self._save_state("validating")

            # Generate cluster summaries
            summary_gen = ClusterSummaryGenerator()
            self._summaries = summary_gen.generate(self._df, self._cluster_result)

            # Build cluster summaries dict for reporter
            cluster_summaries_dict = {}
            for s in self._summaries:
                cluster_summaries_dict[s.cluster_id] = {
                    "size": s.size,
                    "dominant_deviation_type": s.dominant_deviation_type,
                    "dominant_severity": s.dominant_severity,
                    "deviation_type_distribution": s.deviation_type_dist,
                    "severity_distribution": s.severity_dist,
                    "pathway_breakdown": s.pathway_dist,
                }

            # Evaluate clusters
            evaluator = ClusterEvaluator()
            evaluation_metrics = evaluator.evaluate(self._cluster_result)

            # Stage 5: LLM Analysis
            if "analyzing" not in skip_stages and run_llm:
                self._emit_progress("analyzing", 0, len(cluster_summaries_dict), "Analyzing clusters with LLM...")
                llm_wrapper = LLMWrapper(
                    provider=self.config.get("LLM_PROVIDER", "openai"),
                    model=self.config.get("LLM_MODEL", "gpt-4o-mini"),
                    temperature=self.config.get("LLM_TEMPERATURE", 0.3),
                )
                analyzer = ClusterAnalyzer(
                    llm_wrapper,
                    language=self.config.get("LANGUAGE", "zh"),
                )

                # Convert summaries to dict format expected by analyzer
                summaries_dict = {
                    s.cluster_id: {
                        "size": s.size,
                        "dominant_deviation_type": s.dominant_deviation_type,
                        "dominant_severity": s.dominant_severity,
                        "deviation_type_distribution": s.deviation_type_dist,
                        "severity_distribution": s.severity_dist,
                        "pathway_breakdown": s.pathway_dist,
                    }
                    for s in self._summaries
                }

                def llm_progress(completed: int, total: int):
                    self._emit_progress("analyzing", completed, total, f"Analyzing cluster {completed}/{total}")

                # Attach cluster labels to df for LLM analyzer
                df_with_labels = self._df.copy()
                df_with_labels["cluster"] = self._cluster_result.labels

                self._insights = analyzer.analyze_all(
                    summaries_dict,
                    df_with_labels,
                    parallel=False,
                    progress_callback=llm_progress,
                )
                self._emit_progress("analyzing", len(cluster_summaries_dict), len(cluster_summaries_dict), "LLM analysis complete")
                stages_completed.append("analyzing")
                self._save_state("analyzing")
            else:
                self._insights = {}

            # Run exploratory analysis
            self._emit_progress("reporting", 0, 1, "Running exploratory analysis...")
            exploratory_analyzer = ExploratoryAnalyzer(self._df)
            exploratory_results = exploratory_analyzer.run_all(str(self.output_dir))
            exploratory_results["pathway_rates"] = exploratory_analyzer.pathway_rater.get_summary_table()
            exploratory_results["outliers"] = exploratory_analyzer.outlier_analyzer.get_summary_table()

            # Stage 6: Report
            if "reporting" not in skip_stages:
                self._emit_progress("reporting", 0, 1, "Generating reports...")
                self._generate_reports(
                    cluster_summaries_dict,
                    self._insights,
                    evaluation_metrics,
                    report_formats,
                    exploratory_results,
                )
                self._emit_progress("reporting", 1, 1, "Reports generated")
                stages_completed.append("reporting")
                self._save_state("reporting")

            # Build result
            result.success = True
            result.load_result = load_result if "loading" not in skip_stages else None
            result.features = self._features if "encoding" not in skip_stages else None
            result.cluster_result = self._cluster_result if "clustering" not in skip_stages else None
            result.validation_result = self._validation_result if "validating" not in skip_stages else None
            result.cluster_insights = self._insights
            result.cluster_summaries = cluster_summaries_dict
            result.evaluation_metrics = evaluation_metrics
            result.exploratory_results = exploratory_results
            result.report_files = self._get_report_files(report_formats)

        except Exception as e:
            result.error = str(e)
            result.stages_completed = stages_completed

        return result

    def _generate_reports(
        self,
        cluster_summaries: dict,
        cluster_insights: dict,
        evaluation_metrics: dict,
        formats: list[str],
        exploratory_results: Optional[dict] = None,
    ):
        """Generate all report formats."""
        # Get load result info
        data_source = "unknown"
        num_records = len(self._df) if self._df is not None else 0
        num_clusters = self._cluster_result.n_clusters if self._cluster_result else 0

        metadata = ReportMetadata(
            timestamp=pd.Timestamp.now().isoformat(),
            data_source=data_source,
            num_records=num_records,
            num_clusters=num_clusters,
            parameters=self.config,
        )

        # Build chart paths (empty for now - visualization handled separately)
        chart_paths: dict = {}
        exploratory_results = exploratory_results or {}

        reporter = Reporter(metadata)
        reporter.generate_all(
            cluster_summaries=cluster_summaries,
            cluster_insights=cluster_insights,
            evaluation_results=evaluation_metrics,
            output_dir=str(self.output_dir),
            formats=formats,
            chart_paths=chart_paths,
            exploratory_results=exploratory_results,
        )

    def _get_report_files(self, formats: list[str]) -> dict[str, str]:
        """Get paths to generated report files."""
        # Map format names to file extensions
        ext_map = {"text": "txt", "json": "json", "html": "html"}
        files = {}
        for fmt in formats:
            ext = ext_map.get(fmt, fmt)
            path = self.output_dir / f"report.{ext}"
            if path.exists():
                files[fmt] = str(path)
        return files

    def run_resume(
        self,
        data_path: str,
        algorithm: str = "dbscan",
        run_llm: bool = True,
        report_formats: Optional[list[str]] = None,
    ) -> PipelineResult:
        """
        Resume a previously interrupted pipeline from the last completed stage.
        """
        last_stage = self._load_state()

        if last_stage is None:
            # No previous state - run normally
            return self.run(data_path, algorithm, run_llm, report_formats)

        # Determine which stages to skip based on last completed stage
        stage_order = ["loading", "encoding", "clustering", "validating", "analyzing", "reporting"]
        skip_stages = []

        if last_stage in stage_order:
            last_idx = stage_order.index(last_stage)
            # Skip all stages up to and including the last completed one
            skip_stages = stage_order[:last_idx + 1]

        # Re-run but skip completed stages
        return self.run(
            data_path=data_path,
            algorithm=algorithm,
            run_llm=run_llm,
            report_formats=report_formats,
            skip_stages=skip_stages,
        )


def run_pipeline(
    data_path: str,
    output_dir: str = "output",
    algorithm: str = "dbscan",
    run_llm: bool = True,
    report_formats: Optional[list[str]] = None,
    resume: bool = False,
) -> PipelineResult:
    """
    Convenience function to run the analysis pipeline.

    Args:
        data_path: Path to deviation data
        output_dir: Directory for output files
        algorithm: 'dbscan' or 'kmeans'
        run_llm: Whether to run LLM analysis
        report_formats: List of report formats
        resume: Whether to resume from previous run

    Returns:
        PipelineResult with all outputs
    """
    cache_dir = os.path.join(output_dir, ".cache", "pipeline")
    pipeline = AnalysisPipeline(
        config=load_config(),
        output_dir=output_dir,
        cache_dir=cache_dir,
    )

    if resume:
        return pipeline.run_resume(data_path, algorithm, run_llm, report_formats)
    else:
        # Clear old cache when running fresh
        pipeline._clear_cache()
        return pipeline.run(data_path, algorithm, run_llm, report_formats)
