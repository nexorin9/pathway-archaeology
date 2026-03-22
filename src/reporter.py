"""
Reporter module for generating multi-format analysis reports.
Supports text, JSON, and HTML output formats.
"""
import json
from pathlib import Path
from typing import Optional
from dataclasses import dataclass
import pandas as pd
from datetime import datetime


@dataclass
class ReportMetadata:
    timestamp: str
    data_source: str
    num_records: int
    num_clusters: int
    parameters: dict


class TextReporter:
    """Generate text-based reports with ASCII tables."""

    def __init__(self, metadata: ReportMetadata):
        self.metadata = metadata

    def generate(
        self,
        cluster_summaries: dict,
        cluster_insights: dict,
        evaluation_results: dict,
    ) -> str:
        """Generate text report as string."""
        lines = []
        lines.append("=" * 70)
        lines.append("CLINICAL PATHWAY DEVIATION ANALYSIS REPORT")
        lines.append("=" * 70)
        lines.append(f"Timestamp: {self.metadata.timestamp}")
        lines.append(f"Data Source: {self.metadata.data_source}")
        lines.append(f"Total Records: {self.metadata.num_records}")
        lines.append(f"Clusters Found: {self.metadata.num_clusters}")
        lines.append(f"Parameters: {json.dumps(self.metadata.parameters, ensure_ascii=False)}")
        lines.append("")

        # Evaluation results
        lines.append("-" * 70)
        lines.append("CLUSTERING EVALUATION")
        lines.append("-" * 70)
        lines.append(f"Silhouette Score: {evaluation_results.get('silhouette_score', 'N/A')}")
        lines.append(f"Davies-Bouldin Score: {evaluation_results.get('davies_bouldin_score', 'N/A')}")
        lines.append(f"Outlier Ratio: {evaluation_results.get('outlier_ratio', 0):.2%}")
        lines.append("")

        # Cluster summaries
        lines.append("-" * 70)
        lines.append("CLUSTER SUMMARIES")
        lines.append("-" * 70)

        for cluster_id, summary in sorted(cluster_summaries.items()):
            if cluster_id == -1:
                continue
            lines.append(f"\nCluster {cluster_id}: {summary.get('size', 0)} deviations")
            lines.append(f"  Dominant Type: {summary.get('dominant_deviation_type', 'N/A')}")
            lines.append(f"  Dominant Severity: {summary.get('dominant_severity', 'N/A')}")
            lines.append(f"  Type Distribution: {summary.get('deviation_type_distribution', {})}")
            lines.append(f"  Severity Distribution: {summary.get('severity_distribution', {})}")
            lines.append(f"  Pathway Breakdown: {summary.get('pathway_breakdown', {})}")

            # LLM Insight
            insight = cluster_insights.get(cluster_id)
            if insight:
                lines.append(f"  Insight Name: {insight.cluster_name}")
                lines.append(f"  Clinical Insight: {insight.clinical_insight}")
                lines.append(f"  Pathway Gap: {insight.pathway_gap_description}")
                lines.append(f"  Recommendation: {insight.recommendation_for_pathway_update}")
                lines.append(f"  Confidence: {insight.confidence_score:.2f}")

        # Outliers
        outlier_count = evaluation_results.get("outlier_count", 0)
        if outlier_count > 0:
            lines.append(f"\nOutliers (Cluster -1): {outlier_count} records")
            lines.append("  These deviations could not be assigned to any cluster.")

        lines.append("")
        lines.append("=" * 70)
        lines.append("END OF REPORT")
        lines.append("=" * 70)

        return "\n".join(lines)

    def save(self, content: str, output_path: str):
        """Save text report to file."""
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(content)


class JSONReporter:
    """Generate JSON structured reports for programmatic use."""

    def __init__(self, metadata: ReportMetadata):
        self.metadata = metadata

    def generate(
        self,
        cluster_summaries: dict,
        cluster_insights: dict,
        evaluation_results: dict,
    ) -> dict:
        """Generate JSON report as dict."""
        clusters_data = {}
        for cluster_id, summary in cluster_summaries.items():
            if cluster_id == -1:
                continue
            insight = cluster_insights.get(cluster_id)
            clusters_data[str(cluster_id)] = {
                "summary": summary,
                "insight": {
                    "cluster_name": insight.cluster_name if insight else None,
                    "clinical_insight": insight.clinical_insight if insight else None,
                    "pathway_gap_description": insight.pathway_gap_description if insight else None,
                    "recommendation_for_pathway_update": insight.recommendation_for_pathway_update if insight else None,
                    "confidence_score": insight.confidence_score if insight else None,
                } if insight else None,
            }

        return {
            "metadata": {
                "timestamp": self.metadata.timestamp,
                "data_source": self.metadata.data_source,
                "num_records": self.metadata.num_records,
                "num_clusters": self.metadata.num_clusters,
                "parameters": self.metadata.parameters,
            },
            "evaluation": evaluation_results,
            "clusters": clusters_data,
        }

    def save(self, data: dict, output_path: str):
        """Save JSON report to file."""
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)


class HTMLReporter:
    """Generate HTML reports with interactive charts and styling."""

    def __init__(self, metadata: ReportMetadata):
        self.metadata = metadata

    def generate(
        self,
        cluster_summaries: dict,
        cluster_insights: dict,
        evaluation_results: dict,
        chart_paths: dict,
        exploratory_results: Optional[dict] = None,
    ) -> str:
        """Generate HTML report as string."""
        exploratory_results = exploratory_results or {}

        # Read Jinja2 template if available
        template_path = Path("templates/deviation_report.j2")
        if template_path.exists():
            from jinja2 import Environment, FileSystemLoader
            env = Environment(loader=FileSystemLoader("templates"))
            template = env.get_template("deviation_report.j2")

            # Flatten metadata into individual variables the template expects
            metadata_dict = {
                "timestamp": self.metadata.timestamp,
                "data_source": self.metadata.data_source,
                "model": self.metadata.parameters.get("LLM_MODEL", "N/A") if self.metadata.parameters else "N/A",
                "report_version": "1.0",
                "total_deviations": self.metadata.num_records,
                "pathway_count": len(set().union(*[set(s.get("pathway_breakdown", {}).keys()) for s in cluster_summaries.values() if s.get("pathway_breakdown")])) if cluster_summaries else 0,
                "cluster_count": self.metadata.num_clusters,
            }

            # Compute overall deviation type distribution from cluster summaries
            dev_type_dist: dict[str, int] = {}
            total_severity = 0
            severity_count = 0
            for summary in cluster_summaries.values():
                for dtype, count in summary.get("deviation_type_distribution", {}).items():
                    dev_type_dist[dtype] = dev_type_dist.get(dtype, 0) + count
                for sev, count in summary.get("severity_distribution", {}).items():
                    try:
                        total_severity += float(sev) * count
                        severity_count += count
                    except (ValueError, TypeError):
                        pass
            metadata_dict["deviation_type_distribution"] = ", ".join(f"{k}: {v}" for k, v in sorted(dev_type_dist.items())) if dev_type_dist else "N/A"
            metadata_dict["avg_severity"] = f"{total_severity / severity_count:.2f}" if severity_count > 0 else "N/A"

            # Build clusters list for template
            clusters_list = []
            for cluster_id, summary in sorted(cluster_summaries.items()):
                if cluster_id == -1:
                    continue
                insight = cluster_insights.get(cluster_id)
                total_size = sum(s.get("size", 0) for s in cluster_summaries.values() if s.get("size", 0) > 0)
                pct = (summary.get("size", 0) / total_size * 100) if total_size > 0 else 0

                step_dist = ", ".join(f"Step {k}: {v}" for k, v in summary.get("step_distribution", {}).items()) if "step_distribution" in summary else "N/A"

                clusters_list.append({
                    "name": insight.cluster_name if insight and insight.cluster_name else f"Cluster {cluster_id}",
                    "size": summary.get("size", 0),
                    "percentage": f"{pct:.1f}",
                    "dominant_deviation_type": summary.get("dominant_deviation_type", "N/A"),
                    "dominant_pathway": max(summary.get("pathway_breakdown", {}).keys(), default="N/A") if summary.get("pathway_breakdown") else "N/A",
                    "avg_severity": summary.get("dominant_severity", "N/A"),
                    "step_distribution": step_dist,
                    "clinical_insight": insight.clinical_insight if insight else "N/A",
                    "pathway_gap_description": insight.pathway_gap_description if insight else "N/A",
                    "recommendation_for_pathway_update": insight.recommendation_for_pathway_update if insight else "N/A",
                    "confidence_score": f"{insight.confidence_score:.1f}" if insight else "N/A",
                })

            # Build pathway deviation rates table
            pathway_rates = {}
            for summary in cluster_summaries.values():
                for pathway, count in summary.get("pathway_breakdown", {}).items():
                    pathway_rates[pathway] = pathway_rates.get(pathway, 0) + count
            pathway_rates_table = "| 路径 | 偏离数 |\n|------|------|\n" + "\n".join(
                f"| {p} | {c} |" for p, c in sorted(pathway_rates.items(), key=lambda x: -x[1])
            ) if pathway_rates else "| N/A | 0 |"

            # Build exploratory sections
            exploratory_sections = self._build_exploratory_sections(exploratory_results)

            return template.render(
                **metadata_dict,
                pathway_deviation_rates_table=pathway_rates_table,
                clusters=clusters_list,
                high_risk_patterns="见各聚类洞察中的高置信度发现",
                knowledge_gap_findings="基于偏离模式的LLM分析生成",
                systemic_recommendations="建议进一步审查高偏离率路径",
                immediate_actions=[],
                medium_term_improvements=[],
                long_term_strategic=[],
                clustering_algorithm=evaluation_results.get("algorithm", "N/A"),
                dbscan_eps=evaluation_results.get("eps", "N/A"),
                dbscan_min_samples=5,
                llm_model=self.metadata.parameters.get("LLM_MODEL", "N/A") if self.metadata.parameters else "N/A",
                llm_temperature=self.metadata.parameters.get("LLM_TEMPERATURE", "N/A") if self.metadata.parameters else "N/A",
                data_completeness=100.0,
                missing_value_handling="缺失的偏离原因字段保留为空",
                outlier_handling="DBSCAN将低密度点标记为异常值",
                **exploratory_sections,
            )

        # Fallback: generate HTML directly
        return self._generate_html_fallback(cluster_summaries, cluster_insights, evaluation_results, chart_paths, exploratory_results)

    def _build_exploratory_sections(self, exploratory_results: dict) -> dict:
        """Build exploratory sections for the report."""
        sections = {}

        # Pathway deviation rates table
        pathway_rates_df = exploratory_results.get("pathway_rates")
        if pathway_rates_df is not None and not pathway_rates_df.empty:
            table_rows = []
            for _, row in pathway_rates_df.iterrows():
                table_rows.append(f"| {row.get('pathway', 'N/A')} | {row.get('deviations', 0)} | {row.get('rate_pct', '0%')} |")
            sections["exploratory_pathway_rates"] = "| 路径 | 偏离数 | 偏离率 |\n|------|------|--------|\n" + "\n".join(table_rows)
        else:
            sections["exploratory_pathway_rates"] = "| 路径 | 偏离数 | 偏离率 |\n|------|------|--------|\n| N/A | 0 | 0% |"

        # Outlier patients table
        outliers_df = exploratory_results.get("outliers")
        if outliers_df is not None and not outliers_df.empty:
            outlier_rows = []
            for _, row in outliers_df.iterrows():
                risk_badge = f"**{row.get('risk', 'low').upper()}**"
                outlier_rows.append(f"| {row.get('patient_id', 'N/A')} | {row.get('deviations', 0)} | {row.get('high_severity', 0)} | {risk_badge} | {row.get('pathways', 'N/A')} |")
            sections["exploratory_outliers"] = "| 患者ID | 偏离数 | 高严重程度数 | 风险等级 | 涉及路径 |\n|------|------|----------------|----------|----------|\n" + "\n".join(outlier_rows)
        else:
            sections["exploratory_outliers"] = "| 患者ID | 偏离数 | 高严重程度数 | 风险等级 | 涉及路径 |\n|------|------|----------------|----------|----------|\n| 无离群患者 | - | - | - | - |"

        # Temporal trends
        monthly_trends = exploratory_results.get("monthly_trends", [])
        if monthly_trends:
            trend_rows = []
            for t in monthly_trends:
                trend_rows.append(f"| {t.period} | {t.deviation_count} | {t.dominant_type} |")
            sections["exploratory_temporal"] = "| 时间段 | 偏离数 | 主要偏离类型 |\n|------|------|---------------|\n" + "\n".join(trend_rows)
        else:
            sections["exploratory_temporal"] = "| 时间段 | 偏离数 | 主要偏离类型 |\n|------|------|---------------|\n| 无时间数据 | - | - |"

        # Chart paths for embedding
        sections["temporal_chart_path"] = exploratory_results.get("temporal_charts", {}).get("monthly", "")
        sections["severity_heatmap_path"] = exploratory_results.get("heatmap_charts", {}).get("severity", "")

        return sections

    def _generate_html_fallback(
        self,
        cluster_summaries: dict,
        cluster_insights: dict,
        evaluation_results: dict,
        chart_paths: dict,
        exploratory_results: Optional[dict] = None,
    ) -> str:
        """Generate HTML without template."""
        exploratory_results = exploratory_results or {}
        html_parts = [
            "<!DOCTYPE html>",
            "<html>",
            "<head>",
            "<meta charset='utf-8'>",
            "<title>Clinical Pathway Deviation Analysis</title>",
            "<style>",
            "body { font-family: Arial, sans-serif; margin: 20px; background: #f5f5f5; }",
            "h1 { color: #2c3e50; }",
            "h2 { color: #34495e; border-bottom: 2px solid #3498db; padding-bottom: 5px; }",
            "h3 { color: #34495e; }",
            ".card { background: white; border-radius: 8px; padding: 20px; margin: 15px 0; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }",
            ".metric { display: inline-block; margin: 10px 20px 10px 0; }",
            ".metric-label { font-weight: bold; color: #7f8c8d; }",
            ".cluster-card { border-left: 4px solid #3498db; }",
            ".insight-card { background: #ecf0f1; border-left: 4px solid #27ae60; }",
            ".exploratory-card { border-left: 4px solid #9b59b6; }",
            ".outlier-high { background: #fee; border-left: 4px solid #e74c3c; }",
            ".outlier-medium { background: #ffd; border-left: 4px solid #f39c12; }",
            "table { border-collapse: collapse; width: 100%; margin: 10px 0; }",
            "th, td { border: 1px solid #ddd; padding: 8px; text-align: left; }",
            "th { background: #3498db; color: white; }",
            "tr:nth-child(even) { background: #f9f9f9; }",
            ".chart { margin: 20px 0; text-align: center; }",
            ".chart img { max-width: 100%; height: auto; border-radius: 8px; box-shadow: 0 2px 8px rgba(0,0,0,0.15); }",
            "</style>",
            "</head>",
            "<body>",
            "<h1>临床路径偏离分析报告</h1>",
        ]

        # Metadata section
        html_parts.extend([
            "<div class='card'>",
            "<h2>分析元数据</h2>",
            f"<div class='metric'><span class='metric-label'>时间:</span> {self.metadata.timestamp}</div>",
            f"<div class='metric'><span class='metric-label'>数据源:</span> {self.metadata.data_source}</div>",
            f"<div class='metric'><span class='metric-label'>记录数:</span> {self.metadata.num_records}</div>",
            f"<div class='metric'><span class='metric-label'>Cluster数:</span> {self.metadata.num_clusters}</div>",
            "</div>",
        ])

        # Evaluation section
        html_parts.extend([
            "<div class='card'>",
            "<h2>聚类评估</h2>",
            f"<div class='metric'><span class='metric-label'>Silhouette Score:</span> {evaluation_results.get('silhouette_score', 'N/A'):.3f}</div>",
            f"<div class='metric'><span class='metric-label'>Davies-Bouldin Score:</span> {evaluation_results.get('davies_bouldin_score', 'N/A'):.3f}</div>",
            f"<div class='metric'><span class='metric-label'>Outlier Ratio:</span> {evaluation_results.get('outlier_ratio', 0):.2%}</div>",
            "</div>",
        ])

        # Charts
        if chart_paths.get("cluster_visualization"):
            html_parts.extend([
                "<div class='card'>",
                "<h2>聚类可视化</h2>",
                f"<div class='chart'><img src='{chart_paths['cluster_visualization']}' alt='Cluster Visualization'></div>",
                "</div>",
            ])

        # Clusters
        for cluster_id, summary in sorted(cluster_summaries.items()):
            if cluster_id == -1:
                continue
            insight = cluster_insights.get(cluster_id)

            html_parts.extend([
                f"<div class='card cluster-card'>",
                f"<h2>Cluster {cluster_id}: {insight.cluster_name if insight else 'Unknown'}</h2>",
                f"<p><strong>样本数:</strong> {summary.get('size', 0)}</p>",
                f"<p><strong>主要偏离类型:</strong> {summary.get('dominant_deviation_type', 'N/A')}</p>",
                f"<p><strong>主要严重程度:</strong> {summary.get('dominant_severity', 'N/A')}</p>",
            ])

            # Tables
            html_parts.append("<table>")
            html_parts.append("<tr><th>偏离类型</th><th>数量</th></tr>")
            for dtype, count in summary.get("deviation_type_distribution", {}).items():
                html_parts.append(f"<tr><td>{dtype}</td><td>{count}</td></tr>")
            html_parts.append("</table>")

            if insight:
                html_parts.extend([
                    f"<div class='insight-card' style='margin-top:15px; padding:15px;'>",
                    f"<h3>临床洞见</h3>",
                    f"<p><strong>临床情境:</strong> {insight.clinical_insight}</p>",
                    f"<p><strong>路径缺口:</strong> {insight.pathway_gap_description}</p>",
                    f"<p><strong>更新建议:</strong> {insight.recommendation_for_pathway_update}</p>",
                    f"<p><strong>置信度:</strong> {insight.confidence_score:.2f}</p>",
                    f"</div>",
                ])

            html_parts.append("</div>")

        # Exploratory Analysis Section
        html_parts.extend([
            "<div class='card exploratory-card'>",
            "<h2>探索性分析</h2>",
        ])

        # Pathway deviation rates
        pathway_rates_df = exploratory_results.get("pathway_rates")
        if pathway_rates_df is not None and not pathway_rates_df.empty:
            html_parts.append("<h3>路径偏离率排名</h3>")
            html_parts.append("<table>")
            html_parts.append("<tr><th>路径</th><th>偏离数</th><th>偏离率</th></tr>")
            for _, row in pathway_rates_df.iterrows():
                html_parts.append(f"<tr><td>{row.get('pathway', 'N/A')}</td><td>{row.get('deviations', 0)}</td><td>{row.get('rate_pct', '0%')}</td></tr>")
            html_parts.append("</table>")

        # Temporal trends
        monthly_trends = exploratory_results.get("monthly_trends", [])
        if monthly_trends:
            html_parts.append("<h3>月度偏离趋势</h3>")
            html_parts.append("<table>")
            html_parts.append("<tr><th>时间段</th><th>偏离数</th><th>主要偏离类型</th></tr>")
            for t in monthly_trends:
                html_parts.append(f"<tr><td>{t.period}</td><td>{t.deviation_count}</td><td>{t.dominant_type}</td></tr>")
            html_parts.append("</table>")

        # Temporal chart
        temporal_chart = exploratory_results.get("temporal_charts", {}).get("monthly")
        if temporal_chart:
            html_parts.append(f"<div class='chart'><img src='{temporal_chart}' alt='Temporal Trends'></div>")

        # Severity heatmap
        severity_heatmap = exploratory_results.get("heatmap_charts", {}).get("severity")
        if severity_heatmap:
            html_parts.append("<h3>严重程度热力图</h3>")
            html_parts.append(f"<div class='chart'><img src='{severity_heatmap}' alt='Severity Heatmap'></div>")

        # Outlier patients
        outliers_df = exploratory_results.get("outliers")
        if outliers_df is not None and not outliers_df.empty:
            html_parts.append("<h3>离群患者分析</h3>")
            html_parts.append("<table>")
            html_parts.append("<tr><th>患者ID</th><th>偏离数</th><th>高严重程度数</th><th>风险等级</th><th>涉及路径</th></tr>")
            for _, row in outliers_df.iterrows():
                risk_class = f"outlier-{row.get('risk', 'low')}"
                html_parts.append(f"<tr class='{risk_class}'><td>{row.get('patient_id', 'N/A')}</td><td>{row.get('deviations', 0)}</td><td>{row.get('high_severity', 0)}</td><td>{row.get('risk', 'low').upper()}</td><td>{row.get('pathways', 'N/A')}</td></tr>")
            html_parts.append("</table>")

        html_parts.append("</div>")  # Close exploratory card
        html_parts.extend(["</body>", "</html>"])
        return "\n".join(html_parts)

    def save(self, content: str, output_path: str):
        """Save HTML report to file."""
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(content)


class Reporter:
    """Unified reporter that delegates to format-specific reporters."""

    def __init__(self, metadata: ReportMetadata):
        self.metadata = metadata
        self.text_reporter = TextReporter(metadata)
        self.json_reporter = JSONReporter(metadata)
        self.html_reporter = HTMLReporter(metadata)

    def generate_all(
        self,
        cluster_summaries: dict,
        cluster_insights: dict,
        evaluation_results: dict,
        output_dir: str,
        formats: list[str],
        chart_paths: Optional[dict] = None,
        exploratory_results: Optional[dict] = None,
    ) -> dict[str, str]:
        """Generate reports in all requested formats."""
        chart_paths = chart_paths or {}
        exploratory_results = exploratory_results or {}
        output_files = {}

        if "text" in formats:
            text_content = self.text_reporter.generate(
                cluster_summaries, cluster_insights, evaluation_results
            )
            output_path = f"{output_dir}/report.txt"
            self.text_reporter.save(text_content, output_path)
            output_files["text"] = output_path

        if "json" in formats:
            json_data = self.json_reporter.generate(
                cluster_summaries, cluster_insights, evaluation_results
            )
            output_path = f"{output_dir}/report.json"
            self.json_reporter.save(json_data, output_path)
            output_files["json"] = output_path

        if "html" in formats:
            html_content = self.html_reporter.generate(
                cluster_summaries, cluster_insights, evaluation_results, chart_paths, exploratory_results
            )
            output_path = f"{output_dir}/report.html"
            self.html_reporter.save(html_content, output_path)
            output_files["html"] = output_path

        return output_files
