"""
LLM analyzer module for generating insights from deviation clusters.
Uses OpenAI or Anthropic API to generate clinical insights.
"""
import os
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional, Callable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


LLM_PROMPT_TEMPLATE = """
你是一位临床路径分析专家。请分析以下偏离Cluster的临床特征，并提供洞见。

## Cluster 统计信息
- Cluster ID: {cluster_id}
- 样本数量: {size}
- 偏离类型分布: {deviation_type_dist}
- 严重程度分布: {severity_dist}
- 涉及 pathway: {pathway_breakdown}
- 主要偏离类型: {dominant_type}
- 主要严重程度: {dominant_severity}

## 偏离原因文本示例（随机5条）:
{reason_samples}

请提供以下洞见（JSON格式）：
{{
    "cluster_name": "给这个cluster起一个描述性名称",
    "clinical_insight": "描述这个cluster代表的临床情境",
    "pathway_gap_description": "分析标准临床路径可能存在的知识缺口",
    "recommendation_for_pathway_update": "对路径更新的具体建议",
    "confidence_score": 0.0-1.0之间的置信度评分
}}
"""

LLM_PROMPT_EN_TEMPLATE = """
You are a clinical pathway analysis expert. Analyze the following deviation cluster and provide insights.

## Cluster Statistics
- Cluster ID: {cluster_id}
- Sample Size: {size}
- Deviation Type Distribution: {deviation_type_dist}
- Severity Distribution: {severity_dist}
- Pathways Involved: {pathway_breakdown}
- Dominant Deviation Type: {dominant_type}
- Dominant Severity: {dominant_severity}

## Sample Deviation Reasons (5 random examples):
{reason_samples}

Provide the following insights in JSON format:
{{
    "cluster_name": "A descriptive name for this cluster",
    "clinical_insight": "Describe the clinical situation this cluster represents",
    "pathway_gap_description": "Analyze potential knowledge gaps in the standard clinical pathway",
    "recommendation_for_pathway_update": "Specific recommendations for pathway update",
    "confidence_score": A confidence score between 0.0 and 1.0
}}
"""


@dataclass
class ClusterInsight:
    cluster_id: int
    cluster_name: str
    clinical_insight: str
    pathway_gap_description: str
    recommendation_for_pathway_update: str
    confidence_score: float


class LLMWrapper:
    """
    Wrapper for LLM API calls with retry logic and rate limiting.
    Supports OpenAI and Anthropic providers.
    """

    def __init__(
        self,
        provider: str = "openai",
        model: str = "gpt-4o-mini",
        temperature: float = 0.3,
        max_tokens: int = 1024,
        max_retries: int = 3,
        retry_delay: float = 1.0,
        rate_limit_delay: float = 0.5,
    ):
        self.provider = provider
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.rate_limit_delay = rate_limit_delay
        self._last_call_time = 0.0

    def call(self, prompt: str, streaming: bool = False) -> str:
        """
        Call LLM API with the given prompt.
        Returns the response text.
        """
        api_key = self._get_api_key()
        if not api_key:
            return self._mock_response(prompt)

        # Rate limiting: wait before making call
        self._apply_rate_limit()

        for attempt in range(self.max_retries):
            try:
                if self.provider == "openai":
                    return self._call_openai(prompt, streaming)
                elif self.provider == "anthropic":
                    return self._call_anthropic(prompt, streaming)
            except Exception as e:
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay * (attempt + 1))
                else:
                    raise RuntimeError(f"LLM call failed after {self.max_retries} attempts: {e}")

        return self._mock_response(prompt)

    def call_streaming(self, prompt: str, callback: Callable[[str], None]) -> None:
        """
        Call LLM API with streaming, invoking callback for each chunk.
        """
        api_key = self._get_api_key()
        if not api_key:
            callback(self._mock_response(prompt))
            return

        self._apply_rate_limit()

        for attempt in range(self.max_retries):
            try:
                if self.provider == "openai":
                    self._call_openai_streaming(prompt, callback)
                elif self.provider == "anthropic":
                    self._call_anthropic_streaming(prompt, callback)
                return
            except Exception as e:
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay * (attempt + 1))
                else:
                    raise RuntimeError(f"LLM streaming call failed after {self.max_retries} attempts: {e}")

    def _get_api_key(self) -> Optional[str]:
        """Get API key for the configured provider."""
        if self.provider == "openai":
            return os.getenv("OPENAI_API_KEY")
        elif self.provider == "anthropic":
            return os.getenv("ANTHROPIC_API_KEY")
        return None

    def _apply_rate_limit(self) -> None:
        """Apply rate limiting delay between calls."""
        current_time = time.time()
        elapsed = current_time - self._last_call_time
        if elapsed < self.rate_limit_delay:
            time.sleep(self.rate_limit_delay - elapsed)
        self._last_call_time = time.time()

    def _call_openai(self, prompt: str, streaming: bool) -> str:
        """Call OpenAI API."""
        try:
            from openai import OpenAI
        except ImportError:
            return self._mock_response(prompt)

        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        response = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            stream=streaming,
        )
        if streaming:
            return ""
        return response.choices[0].message.content or ""

    def _call_openai_streaming(self, prompt: str, callback: Callable[[str], None]) -> None:
        """Call OpenAI API with streaming."""
        try:
            from openai import OpenAI
        except ImportError:
            return

        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        response = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            stream=True,
        )
        for chunk in response:
            if chunk.choices and chunk.choices[0].delta.content:
                callback(chunk.choices[0].delta.content)

    def _call_anthropic(self, prompt: str, streaming: bool) -> str:
        """Call Anthropic API."""
        try:
            from anthropic import Anthropic
        except ImportError:
            return self._mock_response(prompt)

        client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
        response = client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            messages=[{"role": "user", "content": prompt}],
            stream=streaming,
        )
        if streaming:
            return ""
        return response.content[0].text if hasattr(response.content[0], "text") else str(response.content[0])

    def _call_anthropic_streaming(self, prompt: str, callback: Callable[[str], None]) -> None:
        """Call Anthropic API with streaming."""
        try:
            from anthropic import Anthropic
        except ImportError:
            return

        client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
        with client.messages.stream(
            model=self.model,
            max_tokens=self.max_tokens,
            messages=[{"role": "user", "content": prompt}],
        ) as stream:
            for text in stream.text_stream:
                callback(text)

    def _mock_response(self, prompt: str) -> str:
        """Return a mock response when API is not available."""
        return json.dumps({
            "cluster_name": "Mock Cluster",
            "clinical_insight": "Mock insight - API not available",
            "pathway_gap_description": "This is a mock response.",
            "recommendation_for_pathway_update": "Configure API keys for real insights.",
            "confidence_score": 0.5
        })

    def is_available(self) -> bool:
        """Check if LLM API is available (has valid API key)."""
        return bool(self._get_api_key())


class ClusterAnalyzer:
    """
    Analyze deviation clusters using LLM.
    Supports parallel processing for multiple clusters.
    """

    def __init__(self, llm_wrapper: LLMWrapper, language: str = "zh"):
        self.llm = llm_wrapper
        self.language = language
        self.prompt_template = LLM_PROMPT_TEMPLATE if language == "zh" else LLM_PROMPT_EN_TEMPLATE
        self.insights: dict[int, ClusterInsight] = {}

    def analyze_cluster(
        self,
        cluster_id: int,
        summary: dict,
        sample_reasons: list[str],
    ) -> ClusterInsight:
        """Analyze a single cluster and return insight."""
        prompt = self.prompt_template.format(
            cluster_id=cluster_id,
            size=summary.get("size", 0),
            deviation_type_dist=json.dumps(summary.get("deviation_type_distribution", {}), ensure_ascii=False),
            severity_dist=json.dumps(summary.get("severity_distribution", {}), ensure_ascii=False),
            pathway_breakdown=json.dumps(summary.get("pathway_breakdown", {}), ensure_ascii=False),
            dominant_type=summary.get("dominant_deviation_type", ""),
            dominant_severity=summary.get("dominant_severity", ""),
            reason_samples="\n".join(f"- {r}" for r in sample_reasons[:5]) if sample_reasons else "No samples available",
        )

        try:
            response_text = self.llm.call(prompt)
            insight_data = self._parse_json(response_text)
        except Exception:
            insight_data = {
                "cluster_name": f"Cluster {cluster_id}",
                "clinical_insight": "LLM analysis failed",
                "pathway_gap_description": "Unable to generate insight",
                "recommendation_for_pathway_update": "Check API configuration",
                "confidence_score": 0.0
            }

        insight = ClusterInsight(
            cluster_id=cluster_id,
            cluster_name=insight_data.get("cluster_name", f"Cluster {cluster_id}"),
            clinical_insight=insight_data.get("clinical_insight", ""),
            pathway_gap_description=insight_data.get("pathway_gap_description", ""),
            recommendation_for_pathway_update=insight_data.get("recommendation_for_pathway_update", ""),
            confidence_score=insight_data.get("confidence_score", 0.0),
        )
        self.insights[cluster_id] = insight
        return insight

    def _parse_json(self, response_text: str) -> dict:
        """Parse JSON from LLM response text."""
        start = response_text.find("{")
        end = response_text.rfind("}") + 1
        if start != -1 and end != 0:
            json_str = response_text[start:end]
            return json.loads(json_str)
        raise ValueError("No JSON found in LLM response")

    def analyze_all(
        self,
        summaries: dict[int, dict],
        df: pd.DataFrame,
        parallel: bool = False,
        max_workers: int = 4,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> dict[int, ClusterInsight]:
        """
        Analyze all clusters.

        Args:
            summaries: cluster_id -> summary dict from ClusterSummary
            df: original DataFrame with cluster labels
            parallel: whether to use parallel processing
            max_workers: max number of parallel workers
            progress_callback: called with (completed_count, total_count)
        """
        if parallel:
            self._analyze_parallel(summaries, df, max_workers, progress_callback)
        else:
            self._analyze_sequential(summaries, df, progress_callback)

        return self.insights

    def _analyze_sequential(
        self,
        summaries: dict[int, dict],
        df: pd.DataFrame,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> None:
        """Analyze clusters sequentially."""
        cluster_ids = [cid for cid in summaries.keys() if cid != -1]
        total = len(cluster_ids)

        for idx, cluster_id in enumerate(cluster_ids):
            self._analyze_single_cluster(cluster_id, summaries[cluster_id], df)
            if progress_callback:
                progress_callback(idx + 1, total)

    def _analyze_parallel(
        self,
        summaries: dict[int, dict],
        df: pd.DataFrame,
        max_workers: int,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> None:
        """Analyze clusters in parallel using ThreadPoolExecutor."""
        cluster_ids = [cid for cid in summaries.keys() if cid != -1]
        total = len(cluster_ids)
        completed = 0

        def analyze_and_track(cluster_id: int) -> ClusterInsight:
            return self._analyze_single_cluster(cluster_id, summaries[cluster_id], df)

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(analyze_and_track, cid): cid for cid in cluster_ids}

            for future in as_completed(futures):
                completed += 1
                if progress_callback:
                    progress_callback(completed, total)

    def _analyze_single_cluster(
        self,
        cluster_id: int,
        summary: dict,
        df: pd.DataFrame,
    ) -> ClusterInsight:
        """Analyze a single cluster helper method."""
        cluster_df = df[df.get("cluster", df.get("cluster_id", -1)) == cluster_id]
        if cluster_df.empty:
            # Try with different column name
            if "cluster_id" in df.columns:
                cluster_df = df[df["cluster_id"] == cluster_id]
            elif "cluster" in df.columns:
                cluster_df = df[df["cluster"] == cluster_id]

        reason_col = None
        for col in ["deviation_reason_free_text", "reason", "free_text", "deviation_reason"]:
            if col in cluster_df.columns:
                reason_col = col
                break

        if reason_col:
            reason_samples = cluster_df[reason_col].dropna().tolist()
        else:
            reason_samples = []

        return self.analyze_cluster(cluster_id, summary, reason_samples)

    def get_insight(self, cluster_id: int) -> Optional[ClusterInsight]:
        """Get insight for a specific cluster."""
        return self.insights.get(cluster_id)

    def get_all_insights(self) -> dict[int, ClusterInsight]:
        """Get all generated insights."""
        return self.insights.copy()


def load_jinja_template(template_name: str = "llm_prompts.j2") -> str:
    """
    Load a Jinja2 template from the templates directory.

    Args:
        template_name: name of the template file

    Returns:
        template content as string
    """
    template_path = Path(__file__).parent.parent / "templates" / template_name
    if template_path.exists():
        return template_path.read_text(encoding="utf-8")
    return ""
