"""Local malware classification inference using saved EMBER-2018 ML pipelines."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from ml.feature_extractor import extract_ember_features_from_file

DEFAULT_BEST_MODEL_PATH = Path("artifacts/models/best_model.joblib")
DEFAULT_EVAL_REPORT_PATH = Path("artifacts/models/evaluation_report.json")


def load_model_bundle(model_path: str | Path = DEFAULT_BEST_MODEL_PATH) -> dict[str, Any]:
    """Load a persisted model bundle (pipeline, feature_names, metrics) from disk."""
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Trained model artifact not found at '{path}'. Run `python -m ml.train` first."
        )
    return joblib.load(path)


def load_evaluation_report(report_path: str | Path = DEFAULT_EVAL_REPORT_PATH) -> dict[str, Any] | None:
    """Load persisted model comparison & evaluation JSON if available."""
    path = Path(report_path)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def predict_from_features(
    feature_vector: np.ndarray,
    model_path: str | Path = DEFAULT_BEST_MODEL_PATH,
    bundle: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Predict Benign (0) vs Malicious (1) from a single 2,381-dim EMBER feature vector."""
    loaded = bundle if bundle is not None else load_model_bundle(model_path)
    pipeline = loaded["pipeline"]

    vec = np.asarray(feature_vector, dtype=np.float32)
    if vec.ndim == 1:
        vec = vec.reshape(1, -1)
    vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)

    proba = pipeline.predict_proba(vec)[0]
    benign_prob = float(proba[0])
    malicious_prob = float(proba[1])
    pred_label = int(malicious_prob >= 0.5)

    return {
        "predicted_label": pred_label,
        "predicted_class": "Malicious" if pred_label == 1 else "Benign",
        "malicious_probability": round(malicious_prob, 6),
        "benign_probability": round(benign_prob, 6),
        "confidence": round(max(malicious_prob, benign_prob), 6),
        "model_name": loaded.get("model_name", "Unknown"),
        "classification_scope": "Whole-Binary Malware Classification (EMBER-2018)",
        "distinction_note": (
            "Prediction reflects static PE malware patterns learned from EMBER-2018, "
            "not per-function semantic behavior."
        ),
    }


def predict_binary_file(
    file_path: str | Path,
    model_path: str | Path = DEFAULT_BEST_MODEL_PATH,
    bundle: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract EMBER-2018 features from a binary file and run malware classification."""
    extracted = extract_ember_features_from_file(file_path)
    prediction = predict_from_features(
        extracted["vector"],
        model_path=model_path,
        bundle=bundle,
    )
    prediction["file_format"] = extracted["file_format"]
    prediction["is_pe"] = extracted["is_pe"]
    prediction["domain_applicability"] = extracted["domain_applicability"]
    prediction["domain_note"] = extracted["domain_note"]
    prediction["feature_vector"] = extracted["vector"]
    return prediction
