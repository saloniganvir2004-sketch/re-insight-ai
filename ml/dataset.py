"""Dataset ingestion, schema validation, and leak-free splitting for EMBER-2018."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import train_test_split

from ml.feature_names import EMBER_FEATURE_DIM, get_ember_feature_names

DEFAULT_FULL_DATASET = Path("data/raw/ember/ember2018_dataset.npz")
DEFAULT_SAMPLE_DATASET = Path("data/ember_eval_sample.npz")


@dataclass
class MalwareDataset:
    """Validated binary malware classification dataset."""

    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    feature_names: list[str]
    source_path: Path
    metadata: dict[str, Any]


def validate_feature_matrix(X: np.ndarray, y: np.ndarray) -> None:
    """Validate feature matrix dimensionality, numeric finiteness, and binary labels."""
    if X.ndim != 2:
        raise ValueError(f"Feature matrix X must be 2D, got {X.ndim}D.")
    if X.shape[1] != EMBER_FEATURE_DIM:
        raise ValueError(
            f"Expected {EMBER_FEATURE_DIM} EMBER features, got {X.shape[1]}."
        )
    if X.shape[0] != y.shape[0]:
        raise ValueError(
            f"Sample count mismatch between X ({X.shape[0]}) and y ({y.shape[0]})."
        )
    if X.shape[0] < 10:
        raise ValueError("Dataset must contain at least 10 labeled samples.")
    if not np.all(np.isfinite(X)):
        raise ValueError("Feature matrix contains NaN or infinite values.")

    unique_labels = set(np.unique(y).tolist())
    if not unique_labels.issubset({0, 1}) or len(unique_labels) < 2:
        raise ValueError(
            f"Target vector y must contain both binary classes {{0, 1}}, got {unique_labels}."
        )


def load_ember_dataset(
    dataset_path: str | Path | None = None,
    test_size: float = 0.25,
    random_state: int = 42,
) -> MalwareDataset:
    """Load and validate the EMBER-2018 dataset from disk without train/test leakage.

    If the archive already contains pre-split ``X_train`` / ``X_test`` (time-aware
    EMBER shard separation), that exact split is preserved. If only ``X`` / ``y``
    is present, a stratified split is performed.
    """
    if dataset_path is not None:
        resolved = Path(dataset_path)
    elif DEFAULT_FULL_DATASET.is_file():
        resolved = DEFAULT_FULL_DATASET
    elif DEFAULT_SAMPLE_DATASET.is_file():
        resolved = DEFAULT_SAMPLE_DATASET
    else:
        raise FileNotFoundError(
            "EMBER dataset archive not found at data/raw/ember/ember2018_dataset.npz "
            "or data/ember_eval_sample.npz."
        )

    with np.load(resolved, allow_pickle=False) as data:
        if "X_train" in data and "X_test" in data:
            X_train = np.asarray(data["X_train"], dtype=np.float32)
            y_train = np.asarray(data["y_train"], dtype=np.int64)
            X_test = np.asarray(data["X_test"], dtype=np.float32)
            y_test = np.asarray(data["y_test"], dtype=np.int64)
            split_mode = "pre_split_temporal_ember"
        elif "X" in data and "y" in data:
            X_all = np.asarray(data["X"], dtype=np.float32)
            y_all = np.asarray(data["y"], dtype=np.int64)
            X_train, X_test, y_train, y_test = train_test_split(
                X_all,
                y_all,
                test_size=test_size,
                stratify=y_all,
                random_state=random_state,
            )
            split_mode = "stratified_split"
        else:
            raise ValueError(f"Unrecognized dataset keys in {resolved}: {list(data.keys())}")

    # Clean non-finite entries before strict validation if raw shards had edge floats
    X_train = np.nan_to_num(X_train, nan=0.0, posinf=0.0, neginf=0.0)
    X_test = np.nan_to_num(X_test, nan=0.0, posinf=0.0, neginf=0.0)

    validate_feature_matrix(X_train, y_train)
    validate_feature_matrix(X_test, y_test)

    meta = {
        "dataset_name": "EMBER-2018 (Windows PE Static Features)",
        "source_path": str(resolved),
        "split_mode": split_mode,
        "feature_count": EMBER_FEATURE_DIM,
        "train_samples": int(X_train.shape[0]),
        "train_benign": int((y_train == 0).sum()),
        "train_malicious": int((y_train == 1).sum()),
        "test_samples": int(X_test.shape[0]),
        "test_benign": int((y_test == 0).sum()),
        "test_malicious": int((y_test == 1).sum()),
    }

    return MalwareDataset(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        feature_names=get_ember_feature_names(),
        source_path=resolved,
        metadata=meta,
    )
