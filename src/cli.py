"""
CLI module for clinical pathway deviation archaeology tool.
Provides analyze, report, serve, and version subcommands.
"""
import argparse
import sys
import subprocess
import os
from pathlib import Path

VERSION = "0.1.0"


def print_progress(stage: str, current: int, total: int, message: str = ""):
    """Default progress printer."""
    bar_length = 30
    filled = int(bar_length * current / total) if total > 0 else 0
    bar = "█" * filled + "░" * (bar_length - filled)
    prefix = f"[{bar}] {current}/{total}"
    msg = f" {message}" if message else ""
    print(f"\r{stage.upper():12s} {prefix}{msg}", end="", flush=True)
    if current >= total:
        print()


def cmd_analyze(args):
    """Run full analysis pipeline."""
    from .pipeline import AnalysisPipeline
    from .config import load_config

    config = load_config()
    if args.model:
        config["LLM_MODEL"] = args.model
    if args.algorithm:
        config["ALGORITHM"] = args.algorithm

    output_dir = args.output or "output"
    cache_dir = os.path.join(output_dir, ".cache", "pipeline")

    pipeline = AnalysisPipeline(
        config=config,
        output_dir=output_dir,
        cache_dir=cache_dir,
    )

    # Clear old cache when running fresh (unless resuming)
    if not args.resume:
        pipeline._clear_cache()

    # Build run_llm flag
    run_llm = not args.no_llm

    # Build formats list
    formats = args.format if args.format else ["text"]

    print(f"[ANALYZE] Data: {args.data}")
    print(f"[ANALYZE] Output: {output_dir}")
    print(f"[ANALYZE] Formats: {', '.join(formats)}")
    print(f"[ANALYZE] LLM: {'enabled' if run_llm else 'disabled'}")
    print(f"[ANALYZE] Anti-pattern Detection: {'enabled' if args.detect_anti_patterns else 'disabled'}")
    print(f"[ANALYZE] Resume: {args.resume}")
    print()

    if args.resume:
        result = pipeline.run_resume(
            data_path=args.data,
            algorithm=args.algorithm or "dbscan",
            run_llm=run_llm,
            report_formats=formats,
        )
    else:
        result = pipeline.run(
            data_path=args.data,
            algorithm=args.algorithm or "dbscan",
            run_llm=run_llm,
            report_formats=formats,
        )

    print()
    if result.success:
        print(f"[OK] Analysis complete!")
        print(f"     Records processed: {result.load_result.data.shape[0] if result.load_result else 'N/A'}")
        print(f"     Clusters found: {result.cluster_result.n_clusters if result.cluster_result else 'N/A'}")
        print(f"     Outliers: {result.cluster_result.n_outliers if result.cluster_result else 'N/A'}")
        if result.report_files:
            print(f"     Reports:")
            for fmt, path in result.report_files.items():
                print(f"       - {fmt}: {path}")
        if args.validate and result.validation_result:
            status = "PASS" if result.validation_result.is_valid else "FAIL"
            print(f"     Validation: {status}")
            if not result.validation_result.is_valid:
                for warning in result.validation_result.warnings:
                    print(f"       ! {warning}")

        # Anti-pattern detection
        if args.detect_anti_patterns and result.load_result:
            print()
            print("[ANTI-PATTERN] Running anti-pattern detection...")
            from .anti_patterns import AntiPatternDetector, AntiPatternRules

            rules = AntiPatternRules(rules_path="anti_pattern_rules.yaml")
            detector = AntiPatternDetector(rules)

            cluster_labels = result.cluster_result.labels if result.cluster_result else None
            alerts = detector.detect_all(result.load_result.data, cluster_labels)

            summary = detector.get_alerts_summary()
            print(f"     Total Alerts: {summary['total_alerts']}")
            print(f"     High Risk: {summary['high_risk_count']}")
            print(f"     Avg Risk Score: {summary['avg_risk_score']:.2f}")

            # Save alerts to output
            import json
            alerts_output = os.path.join(output_dir, "anti_pattern_alerts.json")
            with open(alerts_output, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "summary": summary,
                        "alerts": [a.to_dict() for a in alerts],
                    },
                    f,
                    ensure_ascii=False,
                    indent=2,
                )
            print(f"     Alerts saved: {alerts_output}")

            # Print high-risk alerts
            high_risk = detector.get_high_risk_alerts(threshold=7.0)
            if high_risk:
                print()
                print("[HIGH RISK ANTI-PATTERNS]")
                for alert in high_risk[:10]:  # Show top 10
                    print(f"  #{alert.alert_id} {alert.pattern_type}: {alert.patient_id} - {alert.deviation_step} (score={alert.risk_score:.1f})")
    else:
        print(f"[ERROR] Analysis failed: {result.error}")
        if result.stages_completed:
            print(f"     Stages completed: {', '.join(result.stages_completed)}")
        sys.exit(1)


def cmd_report(args):
    """Generate report from cached results."""
    import json
    import pickle
    from .reporter import TextReporter, JSONReporter, HTMLReporter, ReportMetadata

    cached_path = Path(args.cached_results)
    if not cached_path.exists():
        print(f"[ERROR] Cached results not found: {args.cached_results}")
        sys.exit(1)

    output_dir = args.output or "output"
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    formats = args.format if args.format else ["text"]
    print(f"[REPORT] Loading cached results from: {args.cached_results}")
    print(f"[REPORT] Output directory: {output_dir}")
    print(f"[REPORT] Formats: {', '.join(formats)}")

    # Load cached pipeline state
    # The pipeline stores cache in <cache_dir>/pipeline/ subdirectory
    state_file = cached_path / "state.json"
    if not state_file.exists():
        # Try nested pipeline/ subdirectory (created by AnalysisPipeline)
        nested = cached_path / "pipeline"
        if nested.exists() and (nested / "state.json").exists():
            cached_path = nested
            state_file = nested / "state.json"
        else:
            print(f"[ERROR] Not a valid cache directory (no state.json found)")
            sys.exit(1)

    with open(state_file, "r", encoding="utf-8") as f:
        state = json.load(f)

    # Load cluster summaries
    summaries_file = cached_path / "summaries.pkl"
    summaries_data = {}
    if summaries_file.exists():
        with open(summaries_file, "rb") as f:
            summaries = pickle.load(f)
        for s in summaries:
            summaries_data[s.cluster_id] = {
                "size": s.size,
                "dominant_deviation_type": s.dominant_deviation_type,
                "dominant_severity": s.dominant_severity,
                "deviation_type_distribution": s.deviation_type_dist,
                "severity_distribution": s.severity_dist,
                "pathway_breakdown": s.pathway_dist,
            }

    # Load cluster result for evaluation
    cluster_result_file = cached_path / "cluster_result.pkl"
    evaluation_results = {}
    cluster_result = None
    if cluster_result_file.exists():
        with open(cluster_result_file, "rb") as f:
            cluster_result = pickle.load(f)
        from .clusterer import ClusterEvaluator
        evaluator = ClusterEvaluator()
        evaluation_results = evaluator.evaluate(cluster_result)

    # Load LLM insights if available
    insights = {}
    insights_file = cached_path / "insights.json"
    if insights_file.exists():
        with open(insights_file, "r", encoding="utf-8") as f:
            insights_raw = json.load(f)
        from .llm_analyzer import ClusterInsight
        for cid, idata in insights_raw.items():
            insights[int(cid)] = ClusterInsight(**idata)

    # Build metadata
    data_source = state.get("data_source", "cached")
    num_records = state.get("num_records", 0)
    num_clusters = len(summaries_data)

    metadata = ReportMetadata(
        timestamp=state.get("timestamp", ""),
        data_source=data_source,
        num_records=num_records,
        num_clusters=num_clusters,
        parameters=state.get("parameters", {}),
    )

    # Generate reports
    reporter_map = {"text": TextReporter, "json": JSONReporter, "html": HTMLReporter}
    for fmt in formats:
        if fmt not in reporter_map:
            print(f"[WARN] Unknown format: {fmt}")
            continue
        rep = reporter_map[fmt](metadata)
        ext_map = {"text": "txt", "json": "json", "html": "html"}
        ext = ext_map.get(fmt, fmt)
        output_path = f"{output_dir}/report.{ext}"

        if fmt == "text":
            content = rep.generate(summaries_data, insights, evaluation_results)
            rep.save(content, output_path)
        elif fmt == "json":
            data = rep.generate(summaries_data, insights, evaluation_results)
            rep.save(data, output_path)
        elif fmt == "html":
            content = rep.generate(summaries_data, insights, evaluation_results, {})
            rep.save(content, output_path)

        print(f"[OK] {fmt.upper()} report saved: {output_path}")

    print("[OK] Report generation complete!")


def cmd_serve(args):
    """Start Streamlit web UI."""
    project_root = Path(__file__).parent.parent
    streamlit_app = project_root / "streamlit_app.py"

    if not streamlit_app.exists():
        print(f"[ERROR] streamlit_app.py not found at: {streamlit_app}")
        print("[HINT] Run 'python -m src analyze --data <file> --output <dir>' for CLI analysis")
        sys.exit(1)

    print(f"[SERVE] Starting Streamlit UI on {args.host}:{args.port}")
    print(f"[SERVE] App: {streamlit_app}")
    print(f"[SERVE] Press Ctrl+C to stop")
    try:
        subprocess.run(
            [
                sys.executable, "-m", "streamlit", "run",
                str(streamlit_app),
                "--server.port", str(args.port),
                "--server.address", args.host,
            ],
            check=True,
        )
    except subprocess.CalledProcessError as e:
        print(f"[ERROR] Streamlit failed to start: {e}")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n[SERVE] Stopped.")


def cmd_version(args):
    """Print version information."""
    print(f"pathway-archaeology {VERSION}")
    print("Clinical Pathway Deviation Archaeology Tool")
    print("Analyzes deviation patterns to discover knowledge gaps in standard care protocols.")


def build_parser() -> argparse.ArgumentParser:
    """Build and return the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="pathway-archaeology",
        description="Clinical Pathway Deviation Archaeology — discover knowledge gaps from deviation patterns.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s analyze --data data/sample_deviations.csv --output output/
  %(prog)s analyze --data data/sample_deviations.csv --format text json html --no-llm
  %(prog)s analyze --data data/sample_deviations.csv --validate --resume
  %(prog)s report --cached-results output/.cache/pipeline --format text
  %(prog)s serve --port 8501
        """,
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {VERSION}",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # analyze subcommand
    analyze_parser = subparsers.add_parser(
        "analyze",
        help="Run full analysis pipeline",
        description="Load deviation data, encode features, cluster, optionally analyze with LLM, and generate reports.",
    )
    analyze_parser.add_argument(
        "--data",
        required=True,
        help="Path to deviation CSV file (or database connection string)",
    )
    analyze_parser.add_argument(
        "--output",
        default="output",
        help="Output directory for reports and cache (default: output/)",
    )
    analyze_parser.add_argument(
        "--format",
        nargs="+",
        default=["text"],
        choices=["text", "json", "html"],
        help="Report format(s) to generate (default: text)",
    )
    analyze_parser.add_argument(
        "--model",
        default=None,
        help="LLM model to use (e.g., gpt-4o-mini, claude-3-5-haiku-20241107)",
    )
    analyze_parser.add_argument(
        "--algorithm",
        default="dbscan",
        choices=["dbscan", "kmeans"],
        help="Clustering algorithm (default: dbscan)",
    )
    analyze_parser.add_argument(
        "--validate",
        action="store_true",
        help="Validate cluster quality after clustering",
    )
    analyze_parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Skip LLM analysis (generate reports without AI insights)",
    )
    analyze_parser.add_argument(
        "--detect-anti-patterns",
        action="store_true",
        help="Enable anti-pattern detection for dangerous substitutions, critical step skips, and cascade delays",
    )
    analyze_parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from last completed stage",
    )
    analyze_parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Verbose output (show progress bars)",
    )
    analyze_parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="Quiet mode (suppress most output)",
    )

    # report subcommand
    report_parser = subparsers.add_parser(
        "report",
        help="Generate report from cached results",
        description="Regenerate reports from a previous analysis run using cached data.",
    )
    report_parser.add_argument(
        "--cached-results",
        required=True,
        help="Path to cached pipeline results directory (containing state.json)",
    )
    report_parser.add_argument(
        "--output",
        default="output",
        help="Output directory for reports (default: output/)",
    )
    report_parser.add_argument(
        "--format",
        nargs="+",
        default=["text"],
        choices=["text", "json", "html"],
        help="Report format(s) to generate (default: text)",
    )

    # serve subcommand
    serve_parser = subparsers.add_parser(
        "serve",
        help="Start Streamlit web UI",
        description="Launch the interactive web interface for visual analysis.",
    )
    serve_parser.add_argument(
        "--port",
        type=int,
        default=8501,
        help="Port number (default: 8501)",
    )
    serve_parser.add_argument(
        "--host",
        default="localhost",
        help="Host address (default: localhost)",
    )

    # version subcommand
    version_parser = subparsers.add_parser(
        "version",
        help="Show version information",
    )

    return parser


def main():
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    # Handle verbose/quiet conflict
    if hasattr(args, "verbose") and hasattr(args, "quiet"):
        if args.verbose and args.quiet:
            parser.error("Cannot use both --verbose and --quiet")

    # Dispatch to command handler
    if args.command == "analyze":
        cmd_analyze(args)
    elif args.command == "report":
        cmd_report(args)
    elif args.command == "serve":
        cmd_serve(args)
    elif args.command == "version":
        cmd_version(args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
