"""
Unit tests for the encoder module.
Tests TextEncoder, CategoricalEncoder, NumericalEncoder, and DeviationEncoder.
"""
import pandas as pd
import numpy as np
import pytest
from src.encoder import TextEncoder, CategoricalEncoder, NumericalEncoder, DeviationEncoder


@pytest.fixture
def sample_df():
    """Create a sample DataFrame for testing encoders."""
    return pd.DataFrame({
        "patient_id": ["P001", "P002", "P003", "P004", "P005"],
        "pathway_id": ["CP001", "CP001", "CP002", "CP002", "CP003"],
        "pathway_name": [
            "社区获得性肺炎",
            "社区获得性肺炎",
            "急性阑尾炎",
            "急性阑尾炎",
            "乳腺癌手术",
        ],
        "deviation_type": ["delay", "skip", "replace", "early", "delay"],
        "deviation_step": ["抗生素使用", "痰培养送检", "退热药物", "影像学检查", "术前检查"],
        "deviation_reason_free_text": [
            "患者表示对口服抗生素有顾虑，要求静脉给药",
            "值班护士遗漏送检，直接启用经验性抗生素",
            "患者对布洛芬过敏，改用对乙酰氨基酚",
            "患者要求提前出院",
            "CT室排队过长，延迟4小时",
        ],
        "severity": ["medium", "high", "low", "low", "medium"],
        "outcome": ["痊愈", "痊愈但住院延长", "痊愈", "痊愈", "痊愈"],
        "timestamp": [
            "2024-01-15T08:30:00",
            "2024-01-15T09:00:00",
            "2024-01-16T10:00:00",
            "2024-01-17T07:00:00",
            "2024-01-18T08:00:00",
        ],
    })


class TestTextEncoder:
    """Tests for TextEncoder (TF-IDF vectorization)."""

    def test_fit_transform_returns_array(self, sample_df):
        """fit_transform should return a numpy array."""
        encoder = TextEncoder(max_features=50)
        result = encoder.fit_transform(sample_df["deviation_reason_free_text"])
        assert isinstance(result, np.ndarray)
        assert result.shape[0] == len(sample_df)

    def test_fit_transform_respects_max_features(self, sample_df):
        """TF-IDF should respect max_features parameter."""
        encoder = TextEncoder(max_features=10)
        result = encoder.fit_transform(sample_df["deviation_reason_free_text"])
        # Features may be less than max_features if corpus has fewer unique terms
        assert result.shape[1] <= 10
        assert result.shape[1] > 0

    def test_transform_uses_fitted_vectorizer(self, sample_df):
        """transform should use the fitted vectorizer."""
        encoder = TextEncoder(max_features=20)
        encoder.fit_transform(sample_df["deviation_reason_free_text"])

        # Transform same data - should not raise and have same dimensions
        result = encoder.transform(sample_df["deviation_reason_free_text"])
        assert result.shape[0] == len(sample_df)
        assert result.shape[1] == encoder.features.shape[1]

    def test_handles_missing_values(self, sample_df):
        """Should handle NaN values by filling with empty string."""
        df_with_null = sample_df.copy()
        df_with_null.loc[0, "deviation_reason_free_text"] = None

        encoder = TextEncoder(max_features=20)
        result = encoder.fit_transform(df_with_null["deviation_reason_free_text"])
        assert result.shape[0] == len(df_with_null)

    def test_get_feature_names_returns_tfidf_prefixed_names(self, sample_df):
        """get_feature_names should return prefixed feature names."""
        encoder = TextEncoder(max_features=10)
        encoder.fit_transform(sample_df["deviation_reason_free_text"])
        names = encoder.get_feature_names()
        assert all(name.startswith("tfidf_") for name in names)
        assert len(names) == encoder.features.shape[1]

    def test_different_texts_produce_different_vectors(self, sample_df):
        """Different texts should produce different TF-IDF vectors."""
        encoder = TextEncoder(max_features=50)
        encoder.fit_transform(sample_df["deviation_reason_free_text"])

        # At least some vectors should be different from each other
        assert not np.allclose(encoder.features[0], encoder.features[1])


class TestCategoricalEncoder:
    """Tests for CategoricalEncoder (one-hot encoding)."""

    def test_fit_transform_returns_array(self, sample_df):
        """fit_transform should return a numpy array."""
        encoder = CategoricalEncoder()
        result = encoder.fit_transform(sample_df, columns=["deviation_type"])
        assert isinstance(result, np.ndarray)

    def test_one_hot_encoding_produces_correct_shape(self, sample_df):
        """One-hot should produce correct number of columns."""
        encoder = CategoricalEncoder()
        result = encoder.fit_transform(sample_df, columns=["deviation_type"])
        # 4 deviation types: delay, skip, replace, early
        assert result.shape[1] == 4

    def test_multiple_columns_encoding(self, sample_df):
        """Should handle multiple categorical columns."""
        encoder = CategoricalEncoder()
        result = encoder.fit_transform(
            sample_df, columns=["deviation_type", "pathway_name"]
        )
        # 4 deviation types + 3 pathway names = 7 columns
        assert result.shape[1] == 7

    def test_transform_uses_fitted_encoder(self, sample_df):
        """transform should use fitted encoder."""
        encoder = CategoricalEncoder()
        encoder.fit_transform(sample_df, columns=["deviation_type", "pathway_name"])

        result = encoder.transform(sample_df)
        assert result.shape[0] == len(sample_df)

    def test_get_feature_names(self, sample_df):
        """get_feature_names should return properly formatted names."""
        encoder = CategoricalEncoder()
        encoder.fit_transform(sample_df, columns=["deviation_type"])
        names = encoder.get_feature_names()
        assert len(names) == 4
        assert all("deviation_type_" in name for name in names)

    def test_unknown_category_handled_gracefully(self, sample_df):
        """Unknown categories in transform should not raise."""
        encoder = CategoricalEncoder()
        encoder.fit_transform(sample_df, columns=["deviation_type"])

        df_with_unknown = sample_df.copy()
        df_with_unknown.loc[0, "deviation_type"] = "unknown_type"
        # Should not raise with handle_unknown="ignore"
        result = encoder.transform(df_with_unknown)
        assert result.shape[0] == len(df_with_unknown)


class TestNumericalEncoder:
    """Tests for NumericalEncoder (ordinal and MinMax scaling)."""

    def test_fit_transform_returns_array(self, sample_df):
        """fit_transform should return a numpy array."""
        encoder = NumericalEncoder()
        result = encoder.fit_transform(sample_df, numerical_cols=[])
        assert isinstance(result, np.ndarray)

    def test_severity_ordinal_encoding(self, sample_df):
        """Severity should be ordinally encoded."""
        encoder = NumericalEncoder()
        result = encoder.fit_transform(sample_df, numerical_cols=[])

        # Severity order: low=0, medium=1, high=2, critical=3
        # Sample severities: medium, high, low, low, medium
        expected = [1, 2, 0, 0, 1]
        assert list(result[:, 0].astype(int)) == expected

    def test_numerical_columns_are_scaled(self, sample_df):
        """Numerical columns should be MinMax scaled."""
        encoder = NumericalEncoder()
        df_with_numerical = sample_df.copy()
        df_with_numerical["step_number"] = [1, 2, 3, 4, 5]

        result = encoder.fit_transform(df_with_numerical, numerical_cols=["step_number"])

        # MinMax scaled values should be in [0, 1]
        assert result[:, 1].min() >= 0.0
        assert result[:, 1].max() <= 1.0

    def test_transform_uses_fitted_encoders(self, sample_df):
        """transform should use fitted ordinal and scaler."""
        encoder = NumericalEncoder()
        encoder.fit_transform(sample_df, numerical_cols=[])

        result = encoder.transform(sample_df)
        assert result.shape[0] == len(sample_df)
        assert result.shape[1] == 1  # Only severity ordinal

    def test_get_feature_names(self, sample_df):
        """get_feature_names should return correct names."""
        encoder = NumericalEncoder()
        encoder.fit_transform(sample_df, numerical_cols=[])
        names = encoder.get_feature_names()
        assert "severity_ordinal" in names

    def test_unknown_severity_value(self, sample_df):
        """Unknown severity values should be encoded as -1."""
        encoder = NumericalEncoder()
        encoder.fit_transform(sample_df, numerical_cols=[])

        df_with_unknown = sample_df.copy()
        df_with_unknown.loc[0, "severity"] = "unknown_severity"
        result = encoder.transform(df_with_unknown)
        assert result[0, 0] == -1


class TestDeviationEncoder:
    """Tests for DeviationEncoder (combines all encoders)."""

    def test_fit_transform_returns_combined_features(self, sample_df):
        """fit_transform should return combined feature matrix."""
        encoder = DeviationEncoder()
        result = encoder.fit_transform(sample_df)
        assert isinstance(result, np.ndarray)
        assert result.shape[0] == len(sample_df)

    def test_combined_features_include_all_types(self, sample_df):
        """Combined features should include text, categorical, and numerical."""
        encoder = DeviationEncoder()
        encoder.fit_transform(sample_df)

        feature_names = encoder.get_feature_names()

        # Should have text features (tfidf_)
        assert any(name.startswith("tfidf_") for name in feature_names)
        # Should have categorical features (deviation_type_, pathway_name_)
        assert any("deviation_type_" in name for name in feature_names)
        assert any("pathway_name_" in name for name in feature_names)
        # Should have severity ordinal
        assert "severity_ordinal" in feature_names

    def test_upweight_severity_when_enabled(self, sample_df):
        """Severity should be upweighted when upweight_severity=True."""
        encoder_upweighted = DeviationEncoder(upweight_severity=True)
        encoder_normal = DeviationEncoder(upweight_severity=False)

        features_upweighted = encoder_upweighted.fit_transform(sample_df)
        features_normal = encoder_normal.fit_transform(sample_df)

        severity_idx = encoder_upweighted.get_feature_names().index("severity_ordinal")

        # Upweighted severity should be 2x the normal severity
        assert features_upweighted[0, severity_idx] == pytest.approx(
            features_normal[0, severity_idx] * 2.0
        )

    def test_transform_produces_correct_shape(self, sample_df):
        """transform should produce same feature dimensions as fit_transform."""
        encoder = DeviationEncoder()
        encoder.fit_transform(sample_df)

        result = encoder.transform(sample_df)
        assert result.shape == encoder.get_feature_matrix().shape

    def test_get_feature_matrix_raises_when_not_fitted(self):
        """get_feature_matrix should raise if not fitted."""
        encoder = DeviationEncoder()
        with pytest.raises(ValueError, match="not been fitted"):
            encoder.get_feature_matrix()

    def test_get_feature_names_returns_all_names(self, sample_df):
        """get_feature_names should return all feature names."""
        encoder = DeviationEncoder()
        encoder.fit_transform(sample_df)
        names = encoder.get_feature_names()
        assert isinstance(names, list)
        assert len(names) > 0

    def test_text_and_categorical_separately(self, sample_df):
        """Text and categorical features should be separable."""
        text_encoder = TextEncoder(max_features=50)
        cat_encoder = CategoricalEncoder()

        text_features = text_encoder.fit_transform(sample_df["deviation_reason_free_text"])
        cat_features = cat_encoder.fit_transform(
            sample_df, columns=["deviation_type", "pathway_name"]
        )

        # Both should be non-zero arrays
        assert text_features.shape[0] == len(sample_df)
        assert cat_features.shape[0] == len(sample_df)
        assert text_features.shape[1] > 0
        assert cat_features.shape[1] > 0
