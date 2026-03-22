"""
Encoder module for converting deviation records into numerical features.
Supports TF-IDF, categorical one-hot, and numerical encoding.
"""
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, MinMaxScaler
from sklearn.compose import ColumnTransformer
from typing import Optional


class TextEncoder:
    """TF-IDF vectorization of free-text deviation reasons."""

    def __init__(self, max_features: int = 100):
        self.vectorizer = TfidfVectorizer(max_features=max_features, stop_words="english")
        self.features: Optional[np.ndarray] = None

    def fit_transform(self, texts: pd.Series) -> np.ndarray:
        """Fit vectorizer and transform texts to TF-IDF feature matrix."""
        # Fill NaN with empty string
        texts = texts.fillna("")
        self.features = self.vectorizer.fit_transform(texts).toarray()
        return self.features

    def transform(self, texts: pd.Series) -> np.ndarray:
        """Transform texts using fitted vectorizer."""
        texts = texts.fillna("")
        return self.vectorizer.transform(texts).toarray()

    def get_feature_names(self) -> list[str]:
        """Return TF-IDF feature names."""
        return [f"tfidf_{name}" for name in self.vectorizer.get_feature_names_out()]


class CategoricalEncoder:
    """One-hot encoding for categorical deviation attributes."""

    DEVIATION_TYPE_ORDER = ["skip", "replace", "delay", "early"]

    def __init__(self):
        self.one_hot = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        self.features: Optional[np.ndarray] = None

    def fit_transform(self, df: pd.DataFrame, columns: list[str]) -> np.ndarray:
        """Fit and transform categorical columns."""
        self.columns = columns
        data = df[columns].astype(str).values
        self.features = self.one_hot.fit_transform(data)
        return self.features

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform categorical columns using fitted encoder."""
        data = df[self.columns].astype(str).values
        return self.one_hot.transform(data)

    def get_feature_names(self) -> list[str]:
        """Return one-hot feature names."""
        return [f"{col}_{val}" for col, vals in zip(self.columns, self.one_hot.categories_) for val in vals]


class NumericalEncoder:
    """Ordinal encoding for severity, normalization for numerical features."""

    SEVERITY_ORDER = ["low", "medium", "high", "critical"]

    def __init__(self):
        self.scaler = MinMaxScaler()
        self.ordinal = OrdinalEncoder(categories=[self.SEVERITY_ORDER], handle_unknown="use_encoded_value", unknown_value=-1)
        self.severity_features: Optional[np.ndarray] = None
        self.numerical_features: Optional[np.ndarray] = None

    def fit_transform(self, df: pd.DataFrame, numerical_cols: list[str]) -> np.ndarray:
        """Fit and transform numerical columns."""
        self.numerical_cols = numerical_cols

        # Ordinal encode severity: handle both integer (1-4) and string ("low".."critical") inputs
        severity_col = df["severity"].astype(str).values
        # Map integer strings to category labels
        int_to_label = {"1": "low", "2": "medium", "3": "high", "4": "critical"}
        severity_mapped = np.array([int_to_label.get(s, s) for s in severity_col])
        self.severity_features = self.ordinal.fit_transform(severity_mapped.reshape(-1, 1))

        # Scale other numerical columns
        if numerical_cols:
            self.numerical_features = self.scaler.fit_transform(df[numerical_cols])
        else:
            self.numerical_features = np.zeros((len(df), 0))

        return np.hstack([self.severity_features, self.numerical_features])

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform numerical columns using fitted encoders."""
        severity_col = df["severity"].astype(str).values
        int_to_label = {"1": "low", "2": "medium", "3": "high", "4": "critical"}
        severity_mapped = np.array([int_to_label.get(s, s) for s in severity_col])
        severity = self.ordinal.transform(severity_mapped.reshape(-1, 1))

        if self.numerical_cols:
            numerical = self.scaler.transform(df[self.numerical_cols])
        else:
            numerical = np.zeros((len(df), 0))

        return np.hstack([severity, numerical])

    def get_feature_names(self) -> list[str]:
        """Return numerical feature names."""
        names = ["severity_ordinal"]
        names += [f"{col}_norm" for col in self.numerical_cols]
        return names


class DeviationEncoder:
    """
    Combines text, categorical, and numerical encoders into a single feature matrix.
    """

    def __init__(self, upweight_severity: bool = True):
        self.text_encoder = TextEncoder()
        self.categorical_encoder = CategoricalEncoder()
        self.numerical_encoder = NumericalEncoder()
        self.upweight_severity = upweight_severity
        self.combined_features: Optional[np.ndarray] = None
        self.feature_names: list[str] = []

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        """
        Fit all encoders and return combined feature matrix.
        """
        text_features = self.text_encoder.fit_transform(df["deviation_reason_free_text"])
        cat_features = self.categorical_encoder.fit_transform(
            df, columns=["deviation_type", "pathway_name"]
        )
        num_features = self.numerical_encoder.fit_transform(df, numerical_cols=[])

        self.combined_features = np.hstack([text_features, cat_features, num_features])

        self.feature_names = (
            self.text_encoder.get_feature_names()
            + self.categorical_encoder.get_feature_names()
            + self.numerical_encoder.get_feature_names()
        )

        if self.upweight_severity:
            # Upweight severity by repeating severity features
            severity_weight = 2.0
            severity_idx = self.feature_names.index("severity_ordinal")
            self.combined_features[:, severity_idx] *= severity_weight

        return self.combined_features

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform new data using fitted encoders."""
        text_features = self.text_encoder.transform(df["deviation_reason_free_text"])
        cat_features = self.categorical_encoder.transform(df)
        num_features = self.numerical_encoder.transform(df)

        combined = np.hstack([text_features, cat_features, num_features])

        if self.upweight_severity:
            severity_idx = self.feature_names.index("severity_ordinal")
            combined[:, severity_idx] *= 2.0

        return combined

    def get_feature_matrix(self) -> np.ndarray:
        """Return the combined feature matrix."""
        if self.combined_features is None:
            raise ValueError("Encoder has not been fitted yet. Call fit_transform first.")
        return self.combined_features

    def get_feature_names(self) -> list[str]:
        """Return all feature names."""
        return self.feature_names
