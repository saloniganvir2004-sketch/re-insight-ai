"""SHAP-based Explainable AI (XAI) for EMBER-2018 malware classification."""

from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = str(Path(tempfile.gettempdir()) / "re_insight_mpl")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shap

from ml.dataset import load_ember_dataset
from ml.feature_extractor import extract_ember_features_from_file
from ml.feature_names import get_ember_feature_names, get_feature_group
from ml.predict import DEFAULT_BEST_MODEL_PATH, load_model_bundle, predict_from_features

DEFAULT_GLOBAL_SHAP_JSON = Path("artifacts/models/global_shap_summary.json")
DEFAULT_SHAP_SUMMARY_PNG = Path("artifacts/models/shap_summary_plot.png")


def _extract_positive_class_shap(shap_values: Any, expected_value: Any) -> tuple[np.ndarray, float]:
    """Normalize SHAP values and expected_value across LightGBM, RandomForest, and Linear."""
    if isinstance(shap_values, list):
        sv = np.asarray(shap_values[1] if len(shap_values) > 1 else shap_values[0], dtype=np.float64)
    else:
        arr = np.asarray(shap_values, dtype=np.float64)
        if arr.ndim == 3:
            sv = arr[:, :, 1] if arr.shape[2] > 1 else arr[:, :, 0]
        else:
            sv = arr

    ev_arr = np.atleast_1d(np.asarray(expected_value, dtype=np.float64))
    base_val = float(ev_arr[1] if len(ev_arr) > 1 else ev_arr[0])
    return sv, base_val


def _build_explainer(pipeline: Any, background_X: np.ndarray | None = None) -> tuple[Any, Any]:
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    clf_name = type(classifier).__name__.lower()

    if "lgbm" in clf_name or "forest" in clf_name or "tree" in clf_name or "boost" in clf_name:
        explainer = shap.TreeExplainer(classifier)
    else:
        if background_X is None:
            raise ValueError("LinearExplainer requires a transformed background matrix.")
        bg = preprocessor.transform(background_X)
        explainer = shap.LinearExplainer(classifier, bg)

    return explainer, preprocessor


def compute_global_shap_importance(
    X_sample: np.ndarray | None = None,
    model_path: str | Path = DEFAULT_BEST_MODEL_PATH,
    bundle: dict[str, Any] | None = None,
    max_samples: int = 250,
    top_k: int = 25,
    output_json_path: str | Path | None = DEFAULT_GLOBAL_SHAP_JSON,
    output_plot_path: str | Path | None = DEFAULT_SHAP_SUMMARY_PNG,
) -> dict[str, Any]:
    """Compute global SHAP feature importance and optionally save summary plot & JSON."""
    loaded = bundle if bundle is not None else load_model_bundle(model_path)
    pipeline = loaded["pipeline"]
    feature_names = loaded.get("feature_names") or get_ember_feature_names()

    if X_sample is None:
        ds = load_ember_dataset()
        X_sample = ds.X_test

    X_eval = np.asarray(X_sample[:max_samples], dtype=np.float32)
    X_eval = np.nan_to_num(X_eval, nan=0.0, posinf=0.0, neginf=0.0)

    explainer, preprocessor = _build_explainer(pipeline, background_X=X_eval)
    X_trans = preprocessor.transform(X_eval)
    raw_sv = explainer.shap_values(X_trans)
    sv, base_val = _extract_positive_class_shap(raw_sv, explainer.expected_value)

    mean_abs = np.mean(np.abs(sv), axis=0)
    mean_signed = np.mean(sv, axis=0)
    top_indices = np.argsort(mean_abs)[::-1][:top_k]

    top_features = []
    for rank, idx in enumerate(top_indices, start=1):
        fname = feature_names[int(idx)]
        top_features.append(
            {
                "rank": rank,
                "feature_index": int(idx),
                "feature_name": fname,
                "feature_group": get_feature_group(fname),
                "mean_abs_shap": round(float(mean_abs[idx]), 6),
                "mean_signed_shap": round(float(mean_signed[idx]), 6),
            }
        )

    group_totals: dict[str, float] = {}
    for idx, val in enumerate(mean_abs):
        grp = get_feature_group(feature_names[idx])
        group_totals[grp] = group_totals.get(grp, 0.0) + float(val)

    total_shap_mass = sum(group_totals.values()) or 1.0
    group_importance = [
        {
            "feature_group": grp,
            "total_mean_abs_shap": round(val, 6),
            "share_percent": round((val / total_shap_mass) * 100.0, 2),
        }
        for grp, val in sorted(group_totals.items(), key=lambda item: item[1], reverse=True)
    ]

    if output_plot_path is not None:
        generate_shap_summary_plot(
            shap_values=sv,
            X_features=X_trans,
            feature_names=feature_names,
            output_path=output_plot_path,
            max_display=min(20, top_k),
        )

    summary = {
        "model_name": loaded.get("model_name", "Unknown"),
        "samples_explained": int(X_eval.shape[0]),
        "base_value": round(base_val, 6),
        "top_features": top_features,
        "group_importance": group_importance,
        "summary_plot_path": str(output_plot_path) if output_plot_path else None,
    }

    if output_json_path is not None:
        out_p = Path(output_json_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary


def generate_shap_summary_plot(
    shap_values: np.ndarray,
    X_features: np.ndarray,
    feature_names: list[str],
    output_path: str | Path = DEFAULT_SHAP_SUMMARY_PNG,
    max_display: int = 20,
) -> Path:
    """Render and save a SHAP beeswarm summary plot to disk."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 7), dpi=150)
    shap.summary_plot(
        shap_values,
        X_features,
        feature_names=feature_names,
        max_display=max_display,
        show=False,
    )
    plt.title("EMBER-2018 Global SHAP Feature Impact (Malicious vs. Benign)", fontsize=12, pad=12)
    plt.tight_layout()
    plt.savefig(out, bbox_inches="tight", dpi=150)
    plt.close("all")
    return out


def explain_prediction_from_features(
    feature_vector: np.ndarray,
    model_path: str | Path = DEFAULT_BEST_MODEL_PATH,
    bundle: dict[str, Any] | None = None,
    top_k: int = 15,
    background_X: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute exact per-feature SHAP contributions for a single sample prediction."""
    loaded = bundle if bundle is not None else load_model_bundle(model_path)
    pipeline = loaded["pipeline"]
    feature_names = loaded.get("feature_names") or get_ember_feature_names()

    vec = np.asarray(feature_vector, dtype=np.float32).reshape(1, -1)
    vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)

    prediction = predict_from_features(vec, bundle=loaded)
    explainer, preprocessor = _build_explainer(pipeline, background_X=background_X if background_X is not None else vec)
    X_trans = preprocessor.transform(vec)
    raw_sv = explainer.shap_values(X_trans)
    sv, base_val = _extract_positive_class_shap(raw_sv, explainer.expected_value)
    sample_sv = sv[0]

    raw_margin = float(base_val + np.sum(sample_sv))
    # Verify probability reconstruction against model prediction
    if hasattr(pipeline.named_steps["classifier"], "predict_proba"):
        classifier = pipeline.named_steps["classifier"]
        if "lgbm" in type(classifier).__name__.lower():
            reconstructed_prob = 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, raw_margin))))
        else:
            reconstructed_prob = float(np.clip(raw_margin, 0.0, 1.0))
    else:
        reconstructed_prob = prediction["malicious_probability"]

    abs_order = np.argsort(np.abs(sample_sv))[::-1][:top_k]
    top_contributions = []
    for idx in abs_order:
        val = float(sample_sv[idx])
        fname = feature_names[int(idx)]
        top_contributions.append(
            {
                "feature_index": int(idx),
                "feature_name": fname,
                "feature_group": get_feature_group(fname),
                "feature_value": round(float(X_trans[0, idx]), 6),
                "shap_value": round(val, 6),
                "abs_shap_value": round(abs(val), 6),
                "direction": "increases_malicious_risk" if val > 0 else "supports_benign",
            }
        )

    pos_indices = [int(i) for i in np.argsort(sample_sv)[::-1] if sample_sv[i] > 0][:8]
    neg_indices = [int(i) for i in np.argsort(sample_sv) if sample_sv[i] < 0][:8]

    top_malicious_drivers = [
        {
            "feature_name": feature_names[i],
            "feature_group": get_feature_group(feature_names[i]),
            "feature_value": round(float(X_trans[0, i]), 6),
            "shap_value": round(float(sample_sv[i]), 6),
        }
        for i in pos_indices
    ]
    top_benign_drivers = [
        {
            "feature_name": feature_names[i],
            "feature_group": get_feature_group(feature_names[i]),
            "feature_value": round(float(X_trans[0, i]), 6),
            "shap_value": round(float(sample_sv[i]), 6),
        }
        for i in neg_indices
    ]

    group_contributions: dict[str, float] = {}
    for idx, val in enumerate(sample_sv):
        grp = get_feature_group(feature_names[idx])
        group_contributions[grp] = group_contributions.get(grp, 0.0) + float(val)

    group_breakdown = [
        {
            "feature_group": grp,
            "net_shap_contribution": round(val, 6),
            "direction": "increases_malicious_risk" if val > 0 else "supports_benign",
        }
        for grp, val in sorted(group_contributions.items(), key=lambda x: abs(x[1]), reverse=True)
    ]

    report_lines = [
        f"Model: {prediction['model_name']}",
        (
            f"Prediction: {prediction['predicted_class']} "
            f"(Malicious Probability = {prediction['malicious_probability']:.4f}, "
            f"Confidence = {prediction['confidence']:.4f})"
        ),
        f"SHAP Base Value (log-odds / prior): {base_val:.4f} -> Reconstructed Output Margin: {raw_margin:.4f}",
        "Top Risk-Increasing Drivers:",
    ]
    for item in top_malicious_drivers[:5]:
        report_lines.append(
            f"  + {item['feature_name']} [{item['feature_group']}] = {item['feature_value']} "
            f"(SHAP: +{item['shap_value']:.4f})"
        )
    report_lines.append("Top Benign-Supporting Drivers:")
    for item in top_benign_drivers[:5]:
        report_lines.append(
            f"  - {item['feature_name']} [{item['feature_group']}] = {item['feature_value']} "
            f"(SHAP: {item['shap_value']:.4f})"
        )

    return {
        "prediction": prediction,
        "base_value": round(base_val, 6),
        "shap_sum": round(float(np.sum(sample_sv)), 6),
        "reconstructed_margin": round(raw_margin, 6),
        "reconstructed_probability": round(reconstructed_prob, 6),
        "top_contributions": top_contributions,
        "top_malicious_drivers": top_malicious_drivers,
        "top_benign_drivers": top_benign_drivers,
        "group_breakdown": group_breakdown,
        "explainable_report_text": "\n".join(report_lines),
    }


def explain_binary_file(
    file_path: str | Path,
    model_path: str | Path = DEFAULT_BEST_MODEL_PATH,
    bundle: dict[str, Any] | None = None,
    top_k: int = 15,
) -> dict[str, Any]:
    """Extract EMBER features from a binary file and return prediction + SHAP explanation."""
    extracted = extract_ember_features_from_file(file_path)
    explanation = explain_prediction_from_features(
        extracted["vector"],
        model_path=model_path,
        bundle=bundle,
        top_k=top_k,
    )
    explanation["prediction"]["file_format"] = extracted["file_format"]
    explanation["prediction"]["is_pe"] = extracted["is_pe"]
    explanation["prediction"]["domain_applicability"] = extracted["domain_applicability"]
    explanation["prediction"]["domain_note"] = extracted["domain_note"]
    return explanation


if __name__ == "__main__":
    summary = compute_global_shap_importance()
    print(f"Explained {summary['samples_explained']} samples for {summary['model_name']}")
    print("Top 5 global SHAP features:")
    for feat in summary["top_features"][:5]:
        print(f"  {feat['rank']}. {feat['feature_name']} ({feat['feature_group']}): {feat['mean_abs_shap']}")
    print("Group importance:")
    for grp in summary["group_importance"]:
        print(f"  - {grp['feature_group']}: {grp['share_percent']}%")
