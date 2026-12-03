"""Leak-free scikit-learn preprocessing pipelines for static binary feature vectors."""

from __future__ import annotations

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_linear_preprocessor() -> Pipeline:
    """Build imputer + standard scaler pipeline for linear baseline models."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )


def build_tree_preprocessor() -> Pipeline:
    """Build imputer-only pipeline for tree ensembles to preserve raw feature scales."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )
