"""
Unit tests for the LLM analyzer module.
"""
import pytest
from unittest.mock import patch, MagicMock
import pandas as pd
import json

from src.llm_analyzer import (
    LLMWrapper,
    ClusterAnalyzer,
    ClusterInsight,
    load_jinja_template,
)


class TestLLMWrapper:
    """Tests for LLMWrapper class."""

    def test_init_default_values(self):
        """Test default initialization."""
        wrapper = LLMWrapper()
        assert wrapper.provider == "openai"
        assert wrapper.model == "gpt-4o-mini"
        assert wrapper.temperature == 0.3
        assert wrapper.max_tokens == 1024
        assert wrapper.max_retries == 3

    def test_init_custom_values(self):
        """Test custom initialization."""
        wrapper = LLMWrapper(
            provider="anthropic",
            model="claude-3-5-haiku-20241107",
            temperature=0.5,
            max_tokens=2048,
            max_retries=5,
        )
        assert wrapper.provider == "anthropic"
        assert wrapper.model == "claude-3-5-haiku-20241107"
        assert wrapper.temperature == 0.5
        assert wrapper.max_tokens == 2048
        assert wrapper.max_retries == 5

    def test_mock_response_without_api_key(self):
        """Test mock response when no API key is available."""
        with patch.dict("os.environ", {}, clear=True):
            wrapper = LLMWrapper()
            response = wrapper._mock_response("test prompt")
            data = json.loads(response)
            assert data["cluster_name"] == "Mock Cluster"
            assert data["confidence_score"] == 0.5

    def test_is_available_with_openai_key(self):
        """Test is_available returns True when OpenAI key is set."""
        with patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}):
            wrapper = LLMWrapper()
            assert wrapper.is_available() is True

    def test_is_available_without_key(self):
        """Test is_available returns False when no key is set."""
        with patch.dict("os.environ", {}, clear=True):
            wrapper = LLMWrapper()
            assert wrapper.is_available() is False

    def test_is_available_with_anthropic_key(self):
        """Test is_available returns True when Anthropic key is set."""
        with patch.dict("os.environ", {"ANTHROPIC_API_KEY": "test-key"}):
            wrapper = LLMWrapper(provider="anthropic")
            assert wrapper.is_available() is True

    @patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"})
    @patch("openai.OpenAI")
    def test_call_openai_success(self, mock_openai):
        """Test successful OpenAI API call."""
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.choices = [MagicMock(message=MagicMock(content='{"cluster_name": "Test", "clinical_insight": "Test insight", "pathway_gap_description": "Test gap", "recommendation_for_pathway_update": "Test rec", "confidence_score": 0.8}'))]
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai.return_value = mock_client

        wrapper = LLMWrapper()
        response = wrapper._call_openai("test prompt", streaming=False)
        assert "cluster_name" in response

    @patch.dict("os.environ", {"ANTHROPIC_API_KEY": "test-key"})
    @patch("anthropic.Anthropic")
    def test_call_anthropic_success(self, mock_anthropic):
        """Test successful Anthropic API call."""
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_content = MagicMock()
        mock_content.text = '{"cluster_name": "Test", "clinical_insight": "Test", "pathway_gap_description": "Test", "recommendation_for_pathway_update": "Test", "confidence_score": 0.8}'
        mock_response.content = [mock_content]
        mock_client.messages.create.return_value = mock_response
        mock_anthropic.return_value = mock_client

        wrapper = LLMWrapper(provider="anthropic")
        response = wrapper._call_anthropic("test prompt", streaming=False)
        assert "cluster_name" in response


class TestClusterAnalyzer:
    """Tests for ClusterAnalyzer class."""

    @pytest.fixture
    def mock_wrapper(self):
        """Create a mock LLM wrapper."""
        wrapper = LLMWrapper()
        return wrapper

    @pytest.fixture
    def sample_summary(self):
        """Create a sample cluster summary."""
        return {
            "size": 10,
            "deviation_type_distribution": {"skip": 5, "delay": 3, "replace": 2},
            "severity_distribution": {"2": 4, "3": 6},
            "pathway_breakdown": {"community_acquired_pneumonia": 7, "acute_appendicitis": 3},
            "dominant_deviation_type": "skip",
            "dominant_severity": "3",
        }

    @pytest.fixture
    def sample_df(self):
        """Create a sample DataFrame."""
        return pd.DataFrame({
            "patient_id": ["P001", "P002", "P003"],
            "pathway_name": ["CAP", "CAP", "Appendicitis"],
            "deviation_type": ["skip", "delay", "replace"],
            "severity": [2, 3, 2],
            "cluster": [0, 0, 1],
            "deviation_reason_free_text": [
                "Patient refused treatment",
                "Long wait time",
                "Alternative medication given"
            ],
        })

    def test_init(self, mock_wrapper):
        """Test analyzer initialization."""
        analyzer = ClusterAnalyzer(mock_wrapper, language="zh")
        assert analyzer.language == "zh"
        assert analyzer.prompt_template is not None
        assert len(analyzer.insights) == 0

    def test_analyze_cluster(self, mock_wrapper, sample_summary):
        """Test single cluster analysis."""
        analyzer = ClusterAnalyzer(mock_wrapper)
        reasons = ["Patient refused", "Long wait"]
        insight = analyzer.analyze_cluster(0, sample_summary, reasons)
        assert isinstance(insight, ClusterInsight)
        assert insight.cluster_id == 0
        assert insight.confidence_score == 0.5  # Mock response

    def test_analyze_sequential(self, mock_wrapper, sample_summary, sample_df):
        """Test sequential cluster analysis."""
        analyzer = ClusterAnalyzer(mock_wrapper)
        summaries = {0: sample_summary, 1: sample_summary}
        analyzer._analyze_sequential(summaries, sample_df)
        assert len(analyzer.insights) == 2

    def test_analyze_parallel(self, mock_wrapper, sample_summary, sample_df):
        """Test parallel cluster analysis."""
        analyzer = ClusterAnalyzer(mock_wrapper)
        summaries = {0: sample_summary, 1: sample_summary}
        analyzer._analyze_parallel(summaries, sample_df, max_workers=2)
        assert len(analyzer.insights) == 2

    def test_progress_callback(self, mock_wrapper, sample_summary, sample_df):
        """Test progress callback is called during analysis."""
        analyzer = ClusterAnalyzer(mock_wrapper)
        summaries = {0: sample_summary, 1: sample_summary}
        progress_calls = []

        def track_progress(done, total):
            progress_calls.append((done, total))

        analyzer._analyze_sequential(summaries, sample_df, track_progress)
        assert len(progress_calls) == 2
        assert progress_calls[0] == (1, 2)
        assert progress_calls[1] == (2, 2)

    def test_get_insight(self, mock_wrapper, sample_summary):
        """Test getting insight for specific cluster."""
        analyzer = ClusterAnalyzer(mock_wrapper)
        insight = analyzer.analyze_cluster(5, sample_summary, [])
        retrieved = analyzer.get_insight(5)
        assert retrieved == insight
        assert analyzer.get_insight(999) is None

    def test_get_all_insights(self, mock_wrapper, sample_summary):
        """Test getting all insights."""
        analyzer = ClusterAnalyzer(mock_wrapper)
        analyzer.analyze_cluster(1, sample_summary, [])
        analyzer.analyze_cluster(2, sample_summary, [])
        all_insights = analyzer.get_all_insights()
        assert len(all_insights) == 2
        assert 1 in all_insights
        assert 2 in all_insights

    def test_parse_json(self, mock_wrapper):
        """Test JSON parsing from LLM response."""
        analyzer = ClusterAnalyzer(mock_wrapper)
        response = 'Here is the analysis: {"cluster_name": "Test", "confidence_score": 0.9}'
        result = analyzer._parse_json(response)
        assert result["cluster_name"] == "Test"
        assert result["confidence_score"] == 0.9

    def test_parse_json_with_markdown(self, mock_wrapper):
        """Test JSON parsing from markdown-formatted response."""
        analyzer = ClusterAnalyzer(mock_wrapper)
        response = '''
        ```json
        {"cluster_name": "Test", "confidence_score": 0.9}
        ```
        '''
        result = analyzer._parse_json(response)
        assert result["cluster_name"] == "Test"


class TestLoadJinjaTemplate:
    """Tests for template loading."""

    def test_load_existing_template(self):
        """Test loading an existing template."""
        content = load_jinja_template("llm_prompts.j2")
        assert content is not None
        assert len(content) > 0

    def test_load_nonexistent_template(self):
        """Test loading a non-existent template returns empty string."""
        content = load_jinja_template("nonexistent.j2")
        assert content == ""


class TestClusterInsight:
    """Tests for ClusterInsight dataclass."""

    def test_create_insight(self):
        """Test creating a ClusterInsight instance."""
        insight = ClusterInsight(
            cluster_id=1,
            cluster_name="Test Cluster",
            clinical_insight="Test insight",
            pathway_gap_description="Test gap",
            recommendation_for_pathway_update="Test rec",
            confidence_score=0.85,
        )
        assert insight.cluster_id == 1
        assert insight.cluster_name == "Test Cluster"
        assert insight.confidence_score == 0.85
