"""
Streamlit web UI for Clinical Pathway Deviation Archaeology.
Provides interactive analysis with file upload, parameter configuration,
cluster visualization, LLM insights, and report download.
"""
import streamlit as st
import pandas as pd
import numpy as np
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from io import StringIO, BytesIO

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from src.config import load_config, validate_api_keys, get_configured_model
from src.data_loader import DataLoader
from src.encoder import DeviationEncoder
from src.clusterer import DBSCANClusterer, KMeansClusterer, ClusterEvaluator, ClusterSummaryGenerator
from src.validator import ClusterValidator, ValidationResult
from src.llm_analyzer import LLMWrapper, ClusterAnalyzer, ClusterInsight
from src.reporter import Reporter, ReportMetadata
from src.pipeline import AnalysisPipeline

# Page configuration
st.set_page_config(
    page_title="临床路径偏离考古学",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #2c3e50;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #7f8c8d;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: #ecf0f1;
        border-radius: 8px;
        padding: 1rem;
        text-align: center;
    }
    .cluster-card {
        background: #fff;
        border-left: 4px solid #3498db;
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 4px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .insight-card {
        background: #f8f9fa;
        border-left: 4px solid #27ae60;
        padding: 1rem;
        margin: 0.5rem 0;
        border-radius: 4px;
    }
    .stButton>button {
        width: 100%;
    }
</style>
""", unsafe_allow_html=True)


def init_session_state():
    """Initialize Streamlit session state variables."""
    defaults = {
        "df": None,
        "features": None,
        "cluster_result": None,
        "cluster_summaries": None,
        "cluster_insights": None,
        "evaluation_metrics": None,
        "validation_result": None,
        "report_files": None,
        "analysis_done": False,
        "config": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def get_config() -> dict:
    """Get or initialize configuration from session state."""
    if st.session_state.config is None:
        st.session_state.config = load_config()
    return st.session_state.config


def load_data(file_obj, filename: str):
    """Load deviation data from uploaded file."""
    try:
        # Write uploaded file to temp file
        suffix = Path(filename).suffix.lower()
        with tempfile.NamedTemporaryFile(mode='wb', suffix=suffix, delete=False) as f:
            f.write(file_obj.getvalue())
            temp_path = f.name

        try:
            loader = DataLoader(temp_path)
            load_result = loader.load()
            return load_result.data, None
        finally:
            # Clean up temp file
            if os.path.exists(temp_path):
                os.unlink(temp_path)
    except Exception as e:
        return None, str(e)


def run_analysis(df: pd.DataFrame, algorithm: str, eps: float, min_samples: int,
                  run_llm: bool, llm_model: str, llm_temperature: float,
                  llm_provider: str) -> dict:
    """Run the full analysis pipeline."""
    try:
        # Encode deviations
        encoder = DeviationEncoder(upweight_severity=True)
        features = encoder.fit_transform(df)

        # Cluster
        if algorithm.lower() == "dbscan":
            clusterer = DBSCANClusterer(min_samples=min_samples)
        else:
            clusterer = KMeansClusterer(max_k=10)

        cluster_result = clusterer.fit_predict(features)

        # Generate summaries
        summary_gen = ClusterSummaryGenerator()
        summaries = summary_gen.generate(df, cluster_result)

        cluster_summaries_dict = {}
        for s in summaries:
            cluster_summaries_dict[s.cluster_id] = {
                "size": s.size,
                "dominant_deviation_type": s.dominant_deviation_type,
                "dominant_severity": s.dominant_severity,
                "deviation_type_distribution": s.deviation_type_dist,
                "severity_distribution": s.severity_dist,
                "pathway_breakdown": s.pathway_dist,
            }

        # Evaluate
        evaluator = ClusterEvaluator()
        evaluation_metrics = evaluator.evaluate(cluster_result)

        # Validate
        validator = ClusterValidator(min_cluster_size=3, max_outlier_ratio=0.30)
        validation_result = validator.validate(cluster_result.labels, df)

        # LLM Analysis
        cluster_insights = {}
        if run_llm:
            df_with_labels = df.copy()
            df_with_labels["cluster"] = cluster_result.labels

            llm_wrapper = LLMWrapper(
                provider=llm_provider,
                model=llm_model,
                temperature=llm_temperature,
            )
            analyzer = ClusterAnalyzer(llm_wrapper, language="zh")

            # Only analyze non-outlier clusters
            summaries_for_llm = {k: v for k, v in cluster_summaries_dict.items() if k != -1}

            def progress_callback(completed, total):
                pass  # Could add progress bar here

            cluster_insights = analyzer.analyze_all(
                summaries_for_llm,
                df_with_labels,
                parallel=False,
                progress_callback=progress_callback,
            )

        return {
            "success": True,
            "features": features,
            "cluster_result": cluster_result,
            "cluster_summaries": cluster_summaries_dict,
            "cluster_insights": cluster_insights,
            "evaluation_metrics": evaluation_metrics,
            "validation_result": validation_result,
            "df": df,
            "error": None,
        }

    except Exception as e:
        return {
            "success": False,
            "error": str(e),
        }


def plot_cluster_size_bar(cluster_summaries: dict, evaluation_metrics: dict) -> pd.DataFrame:
    """Create cluster size bar chart data."""
    data = []
    for cluster_id, summary in cluster_summaries.items():
        if cluster_id == -1:
            continue
        data.append({
            "Cluster": f"Cluster {cluster_id}",
            "Size": summary["size"],
        })
    # Add outliers
    outlier_count = evaluation_metrics.get("n_outliers", 0)
    if outlier_count > 0:
        data.append({"Cluster": "Outliers", "Size": outlier_count})

    return pd.DataFrame(data)


def plot_deviation_type_dist(df: pd.DataFrame) -> pd.DataFrame:
    """Create deviation type distribution data."""
    if "deviation_type" not in df.columns:
        return pd.DataFrame({"Type": [], "Count": []})
    counts = df["deviation_type"].value_counts()
    return pd.DataFrame({"Type": counts.index, "Count": counts.values})


def plot_pathway_dist(df: pd.DataFrame) -> pd.DataFrame:
    """Create pathway distribution data."""
    if "pathway_name" not in df.columns:
        return pd.DataFrame({"Pathway": [], "Count": []})
    counts = df["pathway_name"].value_counts()
    return pd.DataFrame({"Pathway": counts.index, "Count": counts.values})


def plot_severity_dist(df: pd.DataFrame) -> pd.DataFrame:
    """Create severity distribution data."""
    if "severity" not in df.columns:
        return pd.DataFrame({"Severity": [], "Count": []})
    counts = df["severity"].value_counts().sort_index()
    return pd.DataFrame({"Severity": counts.index.astype(str), "Count": counts.values})


def generate_reports(df: pd.DataFrame, cluster_summaries: dict,
                     cluster_insights: dict, evaluation_metrics: dict,
                     config: dict, output_dir: str) -> dict:
    """Generate all report formats."""
    import tempfile
    import shutil

    # Create temp output directory
    temp_dir = tempfile.mkdtemp()

    try:
        metadata = ReportMetadata(
            timestamp=pd.Timestamp.now().isoformat(),
            data_source="uploaded_file",
            num_records=len(df),
            num_clusters=len([k for k in cluster_summaries.keys() if k != -1]),
            parameters=config,
        )

        reporter = Reporter(metadata)
        output_files = reporter.generate_all(
            cluster_summaries=cluster_summaries,
            cluster_insights=cluster_insights,
            evaluation_results=evaluation_metrics,
            output_dir=temp_dir,
            formats=["text", "json", "html"],
            chart_paths={},
        )

        # Read all files into memory
        result = {}
        for fmt, path in output_files.items():
            with open(path, "r", encoding="utf-8") as f:
                result[fmt] = f.read()

        return result

    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def main():
    init_session_state()

    # Header
    st.markdown('<p class="main-header">🏥 临床路径偏离考古学</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">从偏离模式中发现标准路径的知识缺口</p>', unsafe_allow_html=True)

    # Sidebar: Configuration
    st.sidebar.header("⚙️ 分析配置")

    # File upload
    st.sidebar.subheader("📁 数据上传")
    uploaded_file = st.sidebar.file_uploader(
        "上传偏离数据 (CSV)",
        type=["csv"],
        help="上传包含偏离记录的CSV文件",
    )

    # Use sample data option
    use_sample = st.sidebar.checkbox("使用示例数据", value=True)

    # Clustering parameters
    st.sidebar.subheader("🔧 聚类参数")
    algorithm = st.sidebar.selectbox("聚类算法", ["DBSCAN", "KMeans"], index=0)

    if algorithm == "DBSCAN":
        eps = st.sidebar.slider("eps (邻域距离)", 0.1, 2.0, 0.5, 0.05,
                                help="DBSCAN的邻域距离参数")
        min_samples = st.sidebar.slider("min_samples (最小样本)", 2, 20, 5, 1,
                                        help="形成密集区域所需的最少样本数")
    else:
        max_k = st.sidebar.slider("max_k (最大聚类数)", 3, 15, 10, 1,
                                  help="KMeans探索的最大聚类数")

    # LLM parameters
    st.sidebar.subheader("🤖 LLM设置")
    run_llm = st.sidebar.checkbox("运行LLM分析", value=True,
                                   help="使用LLM生成临床洞见")

    if run_llm:
        config = get_config()
        llm_provider = st.sidebar.selectbox(
            "LLM提供商",
            ["openai", "anthropic"],
            index=0 if config.get("LLM_PROVIDER") == "openai" else 1,
        )
        llm_model = st.sidebar.text_input(
            "模型名称",
            value=config.get("LLM_MODEL", "gpt-4o-mini"),
            help="例如: gpt-4o-mini, claude-3-5-haiku-20241107",
        )
        llm_temperature = st.sidebar.slider(
            "Temperature", 0.0, 1.0, 0.3, 0.05,
            help="LLM响应的随机性",
        )

        api_available = validate_api_keys()
        if not api_available:
            st.sidebar.warning("⚠️ 未检测到API密钥，将使用模拟响应")

    # Analysis button
    analyze_button = st.sidebar.button("🚀 开始分析", type="primary",
                                        disabled=uploaded_file is None and not use_sample)

    # Main content area
    if uploaded_file is not None or use_sample:
        df = None

        # Load data
        if uploaded_file is not None:
            with st.spinner("加载数据..."):
                df, error = load_data(uploaded_file, uploaded_file.name)
                if error:
                    st.error(f"数据加载失败: {error}")
                    return
        elif use_sample:
            # Use sample data
            sample_path = Path(__file__).parent / "data" / "sample_deviations.csv"
            if sample_path.exists():
                with st.spinner("加载示例数据..."):
                    loader = DataLoader(str(sample_path))
                    load_result = loader.load()
                    df = load_result.data
            else:
                st.error("示例数据文件不存在")
                return

        if df is not None:
            st.success(f"✅ 数据加载成功: {len(df)} 条记录")

            # Display data preview
            with st.expander("📋 数据预览", expanded=False):
                st.dataframe(df.head(10), use_container_width=True)
                st.caption(f"共 {len(df)} 条记录")

            # Run analysis
            if analyze_button:
                config = get_config()

                llm_params = {
                    "run_llm": run_llm,
                    "llm_model": llm_model if run_llm else None,
                    "llm_temperature": llm_temperature if run_llm else 0.3,
                    "llm_provider": llm_provider if run_llm else "openai",
                }

                with st.spinner("正在进行偏离分析..."):
                    progress_bar = st.progress(0)
                    status_text = st.empty()

                    status_text.text("阶段 1/5: 加载数据...")
                    progress_bar.progress(20)

                    time.sleep(0.3)

                    status_text.text("阶段 2/5: 特征编码...")
                    progress_bar.progress(40)

                    time.sleep(0.3)

                    status_text.text("阶段 3/5: 聚类分析...")
                    progress_bar.progress(60)

                    time.sleep(0.3)

                    status_text.text("阶段 4/5: LLM洞见生成...")
                    progress_bar.progress(80)

                    # Run the actual analysis
                    algorithm_lower = algorithm.lower()
                    min_samples_val = min_samples if algorithm == "DBSCAN" else 10

                    result = run_analysis(
                        df=df,
                        algorithm=algorithm_lower,
                        eps=eps if algorithm == "DBSCAN" else 0.5,
                        min_samples=min_samples_val,
                        **llm_params,
                    )

                    progress_bar.progress(100)
                    status_text.text("分析完成!")

                    if result["success"]:
                        st.session_state.df = df
                        st.session_state.features = result["features"]
                        st.session_state.cluster_result = result["cluster_result"]
                        st.session_state.cluster_summaries = result["cluster_summaries"]
                        st.session_state.cluster_insights = result["cluster_insights"]
                        st.session_state.evaluation_metrics = result["evaluation_metrics"]
                        st.session_state.validation_result = result["validation_result"]
                        st.session_state.analysis_done = True
                        st.session_state.config = config
                        st.success("✅ 分析完成!")
                    else:
                        st.error(f"分析失败: {result.get('error', '未知错误')}")

    # Display results
    if st.session_state.analysis_done:
        df = st.session_state.df
        cluster_summaries = st.session_state.cluster_summaries
        cluster_insights = st.session_state.cluster_insights
        evaluation_metrics = st.session_state.evaluation_metrics
        validation_result = st.session_state.validation_result

        # Metrics row
        st.markdown("## 📊 分析概览")
        col1, col2, col3, col4, col5 = st.columns(5)

        n_clusters = evaluation_metrics.get("n_clusters", 0)
        n_outliers = evaluation_metrics.get("n_outliers", 0)
        outlier_ratio = evaluation_metrics.get("outlier_ratio", 0)
        silhouette = evaluation_metrics.get("silhouette_score")
        silhouette_str = f"{silhouette:.3f}" if silhouette is not None else "N/A"

        with col1:
            st.metric("聚类数", n_clusters)
        with col2:
            st.metric("异常点", n_outliers)
        with col3:
            st.metric("异常比例", f"{outlier_ratio:.1%}")
        with col4:
            st.metric("轮廓系数", silhouette_str)
        with col5:
            val_status = "✅ 有效" if validation_result.is_valid else "⚠️ 警告"
            st.metric("验证状态", val_status)

        # Visualizations row
        st.markdown("## 📈 可视化分析")
        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:
            st.subheader("聚类大小分布")
            cluster_data = plot_cluster_size_bar(cluster_summaries, evaluation_metrics)
            if not cluster_data.empty:
                st.bar_chart(cluster_data.set_index("Cluster"), use_container_width=True)

        with chart_col2:
            st.subheader("偏离类型分布")
            dev_type_data = plot_deviation_type_dist(df)
            if not dev_type_data.empty:
                st.bar_chart(dev_type_data.set_index("Type"), use_container_width=True)

        chart_col3, chart_col4 = st.columns(2)

        with chart_col3:
            st.subheader("路径分布")
            pathway_data = plot_pathway_dist(df)
            if not pathway_data.empty:
                st.bar_chart(pathway_data.set_index("Pathway"), use_container_width=True)

        with chart_col4:
            st.subheader("严重程度分布")
            severity_data = plot_severity_dist(df)
            if not severity_data.empty:
                st.bar_chart(severity_data.set_index("Severity"), use_container_width=True)

        # Cluster details
        st.markdown("## 🔍 聚类详情")

        # Filter to non-outlier clusters
        valid_clusters = {k: v for k, v in cluster_summaries.items() if k != -1}

        if valid_clusters:
            for cluster_id, summary in sorted(valid_clusters.items()):
                with st.expander(f"📌 Cluster {cluster_id}: {summary['dominant_deviation_type']} ({summary['size']} 条)", expanded=False):
                    col_info1, col_info2 = st.columns(2)

                    with col_info1:
                        st.markdown("**偏离类型分布:**")
                        for dtype, count in summary.get("deviation_type_distribution", {}).items():
                            st.write(f"  - {dtype}: {count}")

                        st.markdown("**路径分布:**")
                        for pathway, count in summary.get("pathway_breakdown", {}).items():
                            st.write(f"  - {pathway}: {count}")

                    with col_info2:
                        st.markdown("**严重程度分布:**")
                        for sev, count in summary.get("severity_distribution", {}).items():
                            st.write(f"  - 程度 {sev}: {count}")

                        insight = cluster_insights.get(cluster_id)
                        if insight:
                            st.markdown("**LLM临床洞见:**")
                            st.markdown(f"**名称:** {insight.cluster_name}")
                            st.markdown(f"**临床情境:** {insight.clinical_insight}")
                            st.markdown(f"**路径缺口:** {insight.pathway_gap_description}")
                            st.markdown(f"**更新建议:** {insight.recommendation_for_pathway_update}")
                            st.markdown(f"**置信度:** {insight.confidence_score:.2f}")
        else:
            st.info("未发现有效聚类，请尝试调整聚类参数")

        # Generate and download reports
        st.markdown("## 📥 报告下载")

        if st.button("📄 生成报告", type="primary"):
            with st.spinner("生成报告中..."):
                try:
                    reports = generate_reports(
                        df=df,
                        cluster_summaries=cluster_summaries,
                        cluster_insights=cluster_insights,
                        evaluation_metrics=evaluation_metrics,
                        config=st.session_state.config,
                        output_dir="output",
                    )

                    # Text report
                    text_buffer = StringIO(reports.get("text", ""))
                    st.download_button(
                        "📝 下载文本报告",
                        text_buffer.getvalue(),
                        file_name="deviation_analysis_report.txt",
                        mime="text/plain",
                    )

                    # JSON report
                    json_buffer = StringIO(reports.get("json", "{}"))
                    st.download_button(
                        "📋 下载JSON报告",
                        json_buffer.getvalue(),
                        file_name="deviation_analysis_report.json",
                        mime="application/json",
                    )

                    # HTML report
                    html_buffer = StringIO(reports.get("html", ""))
                    st.download_button(
                        "🌐 下载HTML报告",
                        html_buffer.getvalue(),
                        file_name="deviation_analysis_report.html",
                        mime="text/html",
                    )

                except Exception as e:
                    st.error(f"报告生成失败: {str(e)}")

        # Validation details
        if validation_result:
            with st.expander("🔎 验证详情", expanded=False):
                st.write(f"**验证状态:** {'有效' if validation_result.is_valid else '有警告'}")
                st.write(f"**聚类数量:** {validation_result.num_clusters}")
                st.write(f"**异常比例:** {validation_result.outlier_ratio:.2%}")
                st.write(f"**最小聚类大小:** {validation_result.min_cluster_size}")
                for warning in validation_result.warnings:
                    st.warning(warning)
                for error in validation_result.errors:
                    st.error(error)

    else:
        # Welcome message when no analysis has been run
        st.info("👈 请在侧边栏上传数据或使用示例数据，然后点击「开始分析」")

        st.markdown("""
        ## 使用说明

        1. **上传数据**: 在侧边栏上传包含临床路径偏离记录的CSV文件
           - 支持列: `patient_id`, `pathway_id`, `pathway_name`, `deviation_type`,
             `deviation_step`, `deviation_reason_free_text`, `severity`, `outcome`, `timestamp`

        2. **配置参数**: 调整聚类算法参数和LLM设置

        3. **开始分析**: 点击侧边栏的「开始分析」按钮

        4. **查看结果**: 在下方查看聚类结果、可视化图表和LLM生成的临床洞见

        5. **下载报告**: 点击「生成报告」按钮下载多种格式的分析报告
        """)


if __name__ == "__main__":
    main()
