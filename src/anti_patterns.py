"""
Anti-pattern detector module for clinical pathway deviation analysis.
Detects known harmful deviation patterns: dangerous substitutions,
critical step skips, and cascade delays.
"""
import pandas as pd
import numpy as np
import yaml
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional
from enum import Enum


class AntiPatternType(Enum):
    """Types of anti-patterns that can be detected."""
    DANGEROUS_SUBSTITUTION = "dangerous_substitution"
    CRITICAL_STEP_SKIP = "critical_step_skip"
    CASCADE_DELAY = "cascade_delay"


@dataclass
class AntiPatternAlert:
    """Represents a detected anti-pattern alert."""
    alert_id: int
    pattern_type: str
    patient_id: str
    pathway_name: str
    deviation_type: str
    deviation_step: str
    deviation_reason: str
    severity: int
    outcome: str
    risk_score: float
    description: str
    cluster_id: Optional[int] = None

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        d = asdict(self)
        d["pattern_type"] = self.pattern_type
        return d


class AntiPatternRules:
    """Load and manage anti-pattern detection rules from YAML config."""

    def __init__(self, rules_path: Optional[str] = None):
        self.rules_path = rules_path or "anti_pattern_rules.yaml"
        self.rules: dict = {}
        self._load_rules()

    def _load_rules(self):
        """Load rules from YAML file."""
        path = Path(self.rules_path)
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                self.rules = yaml.safe_load(f) or {}
        else:
            self.rules = self._get_default_rules()

    def _get_default_rules(self) -> dict:
        """Return default anti-pattern rules."""
        return {
            "dangerous_substitution": {
                "enabled": True,
                "keywords_dangerous": [
                    "过敏", "过敏史", "禁忌", "禁用", "不能用",
                    "过敏反应", "严重副作用", "不良反应",
                ],
                "high_risk_keywords": [
                    "抗凝", "化疗", "麻醉", "镇痛", "抗生素",
                    "胰岛素", "洋地黄", "强心",
                ],
                "min_severity": 3,
                "risk_score_base": 8.0,
            },
            "critical_step_skip": {
                "enabled": True,
                "critical_steps": [
                    "术前检查", "术前评估", "术前抗生素", "知情同意",
                    "生命体征", "急救准备", "过敏史确认", "术前化验",
                    "凝血功能", "心电图", "影像学检查", "病理确诊",
                ],
                "pathways_critical": [
                    "乳腺癌手术", "PCI", "急性阑尾炎", "C-section",
                ],
                "min_severity": 3,
                "risk_score_base": 9.0,
            },
            "cascade_delay": {
                "enabled": True,
                "delay_threshold_hours": 4,
                "sequential_steps": {
                    "乳腺癌手术": ["术前穿刺活检", "影像学分期", "术前评估", "手术"],
                    "社区获得性肺炎": ["影像学检查", "抗生素使用", "疗效评估", "出院评估"],
                    "急性阑尾炎": ["急诊手术", "术前抗生素", "术后监测", "出院评估"],
                    "PCI": ["术前双抗血小板", "急诊化验", "桡动脉穿刺", "支架置入"],
                },
                "min_severity": 2,
                "risk_score_base": 6.0,
            },
        }

    def is_enabled(self, pattern_type: AntiPatternType) -> bool:
        """Check if a pattern type is enabled."""
        key = pattern_type.value
        return self.rules.get(key, {}).get("enabled", True)

    def get_rule(self, pattern_type: AntiPatternType) -> dict:
        """Get rule configuration for a pattern type."""
        key = pattern_type.value
        return self.rules.get(key, {})


class AntiPatternDetector:
    """
    Detect known harmful anti-patterns in deviation data.

    Detects three types:
    - dangerous_substitution: dangerous drug/treatment substitutions
    - critical_step_skip: skipping critical steps in treatment
    - cascade_delay: delays that cascade and cause further problems
    """

    def __init__(self, rules: Optional[AntiPatternRules] = None):
        self.rules = rules or AntiPatternRules()
        self.alerts: list[AntiPatternAlert] = []
        self._alert_counter = 0

    def _new_alert_id(self) -> int:
        """Generate unique alert ID."""
        self._alert_counter += 1
        return self._alert_counter

    def detect_all(
        self,
        df: pd.DataFrame,
        cluster_labels: Optional[np.ndarray] = None,
    ) -> list[AntiPatternAlert]:
        """
        Scan deviation dataframe for all types of anti-patterns.

        Args:
            df: Deviation DataFrame with columns:
                patient_id, pathway_name, deviation_type, deviation_step,
                deviation_reason_free_text, severity, outcome
            cluster_labels: Optional cluster assignments for each record

        Returns:
            List of AntiPatternAlert objects
        """
        self.alerts = []
        self._alert_counter = 0

        # Detect each pattern type
        if self.rules.is_enabled(AntiPatternType.DANGEROUS_SUBSTITUTION):
            self._detect_dangerous_substitutions(df)

        if self.rules.is_enabled(AntiPatternType.CRITICAL_STEP_SKIP):
            self._detect_critical_step_skips(df)

        if self.rules.is_enabled(AntiPatternType.CASCADE_DELAY):
            self._detect_cascade_delays(df)

        # Attach cluster IDs if available
        if cluster_labels is not None and len(cluster_labels) == len(df):
            df_with_clusters = df.copy()
            df_with_clusters["cluster"] = cluster_labels
            for alert in self.alerts:
                # Find matching record
                mask = (
                    (df_with_clusters["patient_id"] == alert.patient_id) &
                    (df_with_clusters["deviation_step"] == alert.deviation_step)
                )
                if mask.any():
                    alert.cluster_id = int(df_with_clusters.loc[mask, "cluster"].iloc[0])

        return self.alerts

    def _detect_dangerous_substitutions(self, df: pd.DataFrame):
        """Detect dangerous drug/treatment substitutions."""
        rule = self.rules.get_rule(AntiPatternType.DANGEROUS_SUBSTITUTION)
        keywords_dangerous = rule.get("keywords_dangerous", [])
        high_risk_keywords = rule.get("high_risk_keywords", [])
        min_severity = rule.get("min_severity", 3)
        risk_base = rule.get("risk_score_base", 8.0)

        # Filter to substitution deviations
        subs_df = df[df["deviation_type"] == "replace"].copy()

        for idx, row in subs_df.iterrows():
            if row.get("severity", 0) < min_severity:
                continue

            reason = str(row.get("deviation_reason_free_text", "")).lower()
            outcome = str(row.get("outcome", "")).lower()

            # Check for dangerous keywords
            is_dangerous = any(kw.lower() in reason or kw.lower() in outcome
                              for kw in keywords_dangerous)
            is_high_risk = any(kw.lower() in reason or kw.lower() in outcome
                              for kw in high_risk_keywords)

            if is_dangerous or is_high_risk:
                risk_score = risk_base
                if is_high_risk:
                    risk_score = min(10.0, risk_score + 1.5)

                # Check outcome for actual harm
                harm_keywords = ["感染", "并发症", "延长", "复发", "心梗", "出血", "死亡", "异常"]
                if any(kw in outcome for kw in harm_keywords):
                    risk_score = min(10.0, risk_score + 0.5)

                self.alerts.append(AntiPatternAlert(
                    alert_id=self._new_alert_id(),
                    pattern_type=AntiPatternType.DANGEROUS_SUBSTITUTION.value,
                    patient_id=str(row["patient_id"]),
                    pathway_name=str(row["pathway_name"]),
                    deviation_type=str(row["deviation_type"]),
                    deviation_step=str(row["deviation_step"]),
                    deviation_reason=str(row.get("deviation_reason_free_text", "")),
                    severity=int(row.get("severity", 0)),
                    outcome=str(row.get("outcome", "")),
                    risk_score=risk_score,
                    description=f"发现高风险替换: {row.get('deviation_reason_free_text', 'N/A')}",
                ))

    def _detect_critical_step_skips(self, df: pd.DataFrame):
        """Detect skipping of critical treatment steps."""
        rule = self.rules.get_rule(AntiPatternType.CRITICAL_STEP_SKIP)
        critical_steps = rule.get("critical_steps", [])
        min_severity = rule.get("min_severity", 3)
        risk_base = rule.get("risk_score_base", 9.0)

        # Filter to skip deviations
        skip_df = df[df["deviation_type"] == "skip"].copy()

        for idx, row in skip_df.iterrows():
            if row.get("severity", 0) < min_severity:
                continue

            step = str(row.get("deviation_step", "")).lower()
            pathway = str(row.get("pathway_name", ""))

            # Check if this step is critical
            is_critical = any(cs.lower() in step for cs in critical_steps)

            if is_critical:
                # Higher risk if high severity
                risk_score = risk_base
                if row.get("severity", 0) >= 4:
                    risk_score = 10.0
                elif row.get("severity", 0) == 3:
                    risk_score = 8.5

                # Check for negative outcomes
                outcome = str(row.get("outcome", "")).lower()
                harm_keywords = ["感染", "并发症", "延长", "复发", "过度治疗", "出血", "异常"]
                if any(kw in outcome for kw in harm_keywords):
                    risk_score = min(10.0, risk_score + 0.5)

                self.alerts.append(AntiPatternAlert(
                    alert_id=self._new_alert_id(),
                    pattern_type=AntiPatternType.CRITICAL_STEP_SKIP.value,
                    patient_id=str(row["patient_id"]),
                    pathway_name=str(row["pathway_name"]),
                    deviation_type=str(row["deviation_type"]),
                    deviation_step=str(row["deviation_step"]),
                    deviation_reason=str(row.get("deviation_reason_free_text", "")),
                    severity=int(row.get("severity", 0)),
                    outcome=str(row.get("outcome", "")),
                    risk_score=risk_score,
                    description=f"关键步骤被跳过: {row.get('deviation_step', 'N/A')}",
                ))

    def _detect_cascade_delays(self, df: pd.DataFrame):
        """Detect delays that cascade and cause further problems."""
        rule = self.rules.get_rule(AntiPatternType.CASCADE_DELAY)
        delay_threshold = rule.get("delay_threshold_hours", 4)
        sequential_steps = rule.get("sequential_steps", {})
        min_severity = rule.get("min_severity", 2)
        risk_base = rule.get("risk_score_base", 6.0)

        # Filter to delay deviations
        delay_df = df[df["deviation_type"] == "delay"].copy()

        for idx, row in delay_df.iterrows():
            if row.get("severity", 0) < min_severity:
                continue

            pathway = str(row.get("pathway_name", ""))
            step = str(row.get("deviation_step", ""))
            outcome = str(row.get("outcome", "")).lower()

            # Check for cascade indicators in outcome
            cascade_keywords = ["延长", "延迟", "耽误", "连锁", "累积", "后续"]
            has_cascade = any(kw in outcome for kw in cascade_keywords)

            # Check for delay in step name
            has_delay_in_step = "延迟" in step or "延误" in step or "推迟" in step

            if has_cascade or has_delay_in_step:
                risk_score = risk_base
                if row.get("severity", 0) >= 3:
                    risk_score = min(10.0, risk_score + 2.0)
                if has_cascade and has_delay_in_step:
                    risk_score = min(10.0, risk_score + 1.0)

                self.alerts.append(AntiPatternAlert(
                    alert_id=self._new_alert_id(),
                    pattern_type=AntiPatternType.CASCADE_DELAY.value,
                    patient_id=str(row["patient_id"]),
                    pathway_name=str(row["pathway_name"]),
                    deviation_type=str(row["deviation_type"]),
                    deviation_step=str(row["deviation_step"]),
                    deviation_reason=str(row.get("deviation_reason_free_text", "")),
                    severity=int(row.get("severity", 0)),
                    outcome=str(row.get("outcome", "")),
                    risk_score=risk_score,
                    description=f"级联延迟风险: {row.get('deviation_reason_free_text', 'N/A')}",
                ))

    def get_alerts_by_type(self, pattern_type: AntiPatternType) -> list[AntiPatternAlert]:
        """Get alerts filtered by pattern type."""
        return [a for a in self.alerts if a.pattern_type == pattern_type.value]

    def get_high_risk_alerts(self, threshold: float = 7.0) -> list[AntiPatternAlert]:
        """Get alerts with risk score above threshold."""
        return [a for a in self.alerts if a.risk_score >= threshold]

    def get_alerts_by_pathway(self, pathway_name: str) -> list[AntiPatternAlert]:
        """Get alerts for a specific pathway."""
        return [a for a in self.alerts if a.pathway_name == pathway_name]

    def get_alerts_summary(self) -> dict:
        """Get summary statistics of detected alerts."""
        if not self.alerts:
            return {
                "total_alerts": 0,
                "by_type": {},
                "by_pathway": {},
                "high_risk_count": 0,
                "avg_risk_score": 0.0,
            }

        by_type: dict[str, int] = {}
        by_pathway: dict[str, int] = {}
        high_risk = 0
        total_score = 0.0

        for alert in self.alerts:
            by_type[alert.pattern_type] = by_type.get(alert.pattern_type, 0) + 1
            by_pathway[alert.pathway_name] = by_pathway.get(alert.pathway_name, 0) + 1
            if alert.risk_score >= 7.0:
                high_risk += 1
            total_score += alert.risk_score

        return {
            "total_alerts": len(self.alerts),
            "by_type": by_type,
            "by_pathway": by_pathway,
            "high_risk_count": high_risk,
            "avg_risk_score": total_score / len(self.alerts),
        }

    def print_alerts_report(self) -> str:
        """Generate a human-readable alerts report."""
        if not self.alerts:
            return "No anti-pattern alerts detected."

        lines = []
        lines.append("=" * 70)
        lines.append("ANTI-PATTERN DETECTION REPORT")
        lines.append("=" * 70)

        summary = self.get_alerts_summary()
        lines.append(f"\nTotal Alerts: {summary['total_alerts']}")
        lines.append(f"High Risk Alerts (score >= 7.0): {summary['high_risk_count']}")
        lines.append(f"Average Risk Score: {summary['avg_risk_score']:.2f}")

        lines.append("\n--- By Pattern Type ---")
        for ptype, count in summary["by_type"].items():
            lines.append(f"  {ptype}: {count}")

        lines.append("\n--- By Pathway ---")
        for pathway, count in summary["by_pathway"].items():
            lines.append(f"  {pathway}: {count}")

        lines.append("\n" + "-" * 70)
        lines.append("ALERT DETAILS")
        lines.append("-" * 70)

        for alert in sorted(self.alerts, key=lambda a: -a.risk_score):
            risk_indicator = "⚠️" if alert.risk_score >= 7.0 else "  "
            lines.append(f"\n{risk_indicator} Alert #{alert.alert_id} [{alert.pattern_type}]")
            lines.append(f"    Patient: {alert.patient_id} | Pathway: {alert.pathway_name}")
            lines.append(f"    Step: {alert.deviation_step} | Type: {alert.deviation_type}")
            lines.append(f"    Severity: {alert.severity} | Risk Score: {alert.risk_score:.1f}")
            lines.append(f"    Outcome: {alert.outcome}")
            lines.append(f"    Reason: {alert.deviation_reason}")
            lines.append(f"    Description: {alert.description}")
            if alert.cluster_id is not None:
                lines.append(f"    Cluster: {alert.cluster_id}")

        lines.append("\n" + "=" * 70)
        return "\n".join(lines)


def detect_anti_patterns(
    df: pd.DataFrame,
    cluster_labels: Optional[np.ndarray] = None,
    rules_path: Optional[str] = None,
) -> list[AntiPatternAlert]:
    """
    Convenience function to detect anti-patterns in deviation data.

    Args:
        df: Deviation DataFrame
        cluster_labels: Optional cluster assignments
        rules_path: Optional path to anti_pattern_rules.yaml

    Returns:
        List of AntiPatternAlert objects
    """
    rules = AntiPatternRules(rules_path)
    detector = AntiPatternDetector(rules)
    return detector.detect_all(df, cluster_labels)