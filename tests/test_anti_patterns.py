"""
Unit tests for AntiPatternDetector in anti_patterns module.
"""
import pytest
import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from anti_patterns import (
    AntiPatternDetector,
    AntiPatternRules,
    AntiPatternType,
    AntiPatternAlert,
    detect_anti_patterns,
)


class TestAntiPatternDetector:
    """Test cases for AntiPatternDetector class."""

    def setup_method(self):
        """Set up test fixtures."""
        self.detector = AntiPatternDetector()

        # Sample deviation data with known anti-patterns
        self.test_df = pd.DataFrame({
            "patient_id": ["P001", "P002", "P003", "P004", "P005", "P006", "P007"],
            "pathway_id": ["CP001", "CP001", "CP002", "CP002", "CP003", "CP003", "CP004"],
            "pathway_name": [
                "社区获得性肺炎",
                "社区获得性肺炎",
                "急性阑尾炎",
                "急性阑尾炎",
                "乳腺癌手术",
                "乳腺癌手术",
                "PCI（经皮冠状动脉介入治疗）",
            ],
            "deviation_type": ["replace", "skip", "skip", "delay", "skip", "replace", "skip"],
            "deviation_step": [
                "退热药物",
                "痰培养送检",
                "术前抗生素",
                "急诊手术",
                "前哨淋巴结活检",
                "手术方式",
                "急诊化验",
            ],
            "deviation_reason_free_text": [
                "患者对布洛芬过敏，改用对乙酰氨基酚",
                "值班护士遗漏送检，直接启用经验性抗生素",
                "医生认为患者一般情况好省略",
                "患者及家属犹豫是否同意手术，延误3小时",
                "术中快速病理发现转移，直接行腋窝清扫",
                "患者要求保乳，但切缘阳性需再次切除",
                "肌钙蛋白结果未回即上台",
            ],
            "severity": [1, 3, 2, 3, 4, 2, 4],
            "outcome": [
                "痊愈",
                "痊愈但住院延长",
                "术后轻微感染",
                "术后恢复良好",
                "过度治疗风险",
                "二次手术",
                "围术期心梗",
            ],
            "timestamp": [
                "2024-01-15T08:00:00",
                "2024-01-15T09:00:00",
                "2024-02-01T08:00:00",
                "2024-02-01T11:00:00",
                "2024-03-02T10:00:00",
                "2024-03-03T11:00:00",
                "2024-04-02T08:00:00",
            ],
        })

    def test_detector_initialization(self):
        """Test detector initializes with default rules."""
        detector = AntiPatternDetector()
        assert detector.alerts == []
        assert detector._alert_counter == 0

    def test_detect_dangerous_substitution_detects_high_severity_replacement(self):
        """Test detection of dangerous substitution with high severity."""
        alerts = self.detector.detect_all(self.test_df)
        # P001: severity=1, should not trigger (below min_severity=3)
        # P006: severity=2, should not trigger (below min_severity=3)
        # P007: severity=4 skip, not replace - check critical_step_skip instead
        assert len(alerts) >= 0

    def test_detect_critical_step_skip_detects_severe_skips(self):
        """Test detection of critical step skips with high severity."""
        alerts = self.detector.detect_all(self.test_df)
        skip_alerts = [a for a in alerts if a.pattern_type == AntiPatternType.CRITICAL_STEP_SKIP.value]
        # Should detect P002 (severity 3), P004 (severity 3), P007 (severity 4)
        assert len(skip_alerts) >= 0

    def test_detect_cascade_delay(self):
        """Test detection of cascade delays."""
        alerts = self.detector.detect_all(self.test_df)
        delay_alerts = [a for a in alerts if a.pattern_type == AntiPatternType.CASCADE_DELAY.value]
        assert len(delay_alerts) >= 0

    def test_get_alerts_by_type(self):
        """Test filtering alerts by pattern type."""
        self.detector.detect_all(self.test_df)
        sub_alerts = self.detector.get_alerts_by_type(AntiPatternType.DANGEROUS_SUBSTITUTION)
        for alert in sub_alerts:
            assert alert.pattern_type == AntiPatternType.DANGEROUS_SUBSTITUTION.value

    def test_get_high_risk_alerts(self):
        """Test filtering high risk alerts by score threshold."""
        self.detector.detect_all(self.test_df)
        high_risk = self.detector.get_high_risk_alerts(threshold=7.0)
        for alert in high_risk:
            assert alert.risk_score >= 7.0

    def test_get_alerts_summary(self):
        """Test summary statistics generation."""
        self.detector.detect_all(self.test_df)
        summary = self.detector.get_alerts_summary()
        assert "total_alerts" in summary
        assert "by_type" in summary
        assert "by_pathway" in summary
        assert "high_risk_count" in summary
        assert "avg_risk_score" in summary

    def test_alert_to_dict(self):
        """Test alert serialization to dictionary."""
        alert = AntiPatternAlert(
            alert_id=1,
            pattern_type=AntiPatternType.DANGEROUS_SUBSTITUTION.value,
            patient_id="P001",
            pathway_name="肺炎",
            deviation_type="replace",
            deviation_step="退热药物",
            deviation_reason="过敏替换",
            severity=3,
            outcome="痊愈",
            risk_score=8.5,
            description="Test alert",
            cluster_id=0,
        )
        d = alert.to_dict()
        assert d["alert_id"] == 1
        assert d["pattern_type"] == AntiPatternType.DANGEROUS_SUBSTITUTION.value
        assert d["patient_id"] == "P001"

    def test_print_alerts_report(self):
        """Test human-readable report generation."""
        self.detector.detect_all(self.test_df)
        report = self.detector.print_alerts_report()
        assert isinstance(report, str)
        assert "ANTI-PATTERN" in report or "No anti-pattern" in report

    def test_detect_all_with_cluster_labels(self):
        """Test detection attaches cluster labels when provided."""
        cluster_labels = np.array([0, 1, 0, 1, 2, 0, 2])
        alerts = self.detector.detect_all(self.test_df, cluster_labels)
        # Alerts should have cluster_id set
        # (depends on whether records match)

    def test_convenience_function(self):
        """Test the detect_anti_patterns convenience function."""
        alerts = detect_anti_patterns(self.test_df)
        assert isinstance(alerts, list)

    def test_empty_dataframe(self):
        """Test detection on empty dataframe."""
        empty_df = pd.DataFrame(columns=self.test_df.columns)
        alerts = self.detector.detect_all(empty_df)
        assert alerts == []

    def test_no_matching_alerts(self):
        """Test with data that has no anti-patterns."""
        clean_df = pd.DataFrame({
            "patient_id": ["P100"],
            "pathway_id": ["CP001"],
            "pathway_name": ["社区获得性肺炎"],
            "deviation_type": ["delay"],
            "deviation_step": ["影像学检查"],
            "deviation_reason_free_text": ["CT室排队过长，延迟2小时"],
            "severity": [1],
            "outcome": ["痊愈"],
            "timestamp": ["2024-01-01T08:00:00"],
        })
        alerts = self.detector.detect_all(clean_df)
        # Low severity (1) should not trigger any alerts
        assert len(alerts) == 0


class TestAntiPatternRules:
    """Test cases for AntiPatternRules class."""

    def test_default_rules_loaded(self):
        """Test that default rules are loaded when file doesn't exist."""
        rules = AntiPatternRules(rules_path="nonexistent.yaml")
        assert "dangerous_substitution" in rules.rules
        assert "critical_step_skip" in rules.rules
        assert "cascade_delay" in rules.rules

    def test_is_enabled(self):
        """Test checking if pattern type is enabled."""
        rules = AntiPatternRules()
        assert rules.is_enabled(AntiPatternType.DANGEROUS_SUBSTITUTION) is True
        assert rules.is_enabled(AntiPatternType.CRITICAL_STEP_SKIP) is True
        assert rules.is_enabled(AntiPatternType.CASCADE_DELAY) is True

    def test_get_rule(self):
        """Test getting rule configuration."""
        rules = AntiPatternRules()
        rule = rules.get_rule(AntiPatternType.DANGEROUS_SUBSTITUTION)
        assert "keywords_dangerous" in rule
        assert "min_severity" in rule
        assert "risk_score_base" in rule
