from pathlib import Path

import numpy as np
import pytest

from ml.dataset import load_ember_dataset
from ml.explainability import (
    compute_global_shap_importance,
    explain_binary_file,
    explain_prediction_from_features,
)
from ml.predict import DEFAULT_BEST_MODEL_PATH, load_model_bundle


def test_global_and_local_shap_explanations(tmp_path):
    if not DEFAULT_BEST_MODEL_PATH.is_file():
        pytest.skip("Trained best_model.joblib not found")
    sample_path = Path("data/ember_eval_sample.npz")
    if not sample_path.is_file():
        pytest.skip("EMBER eval sample not found")

    bundle = load_model_bundle(DEFAULT_BEST_MODEL_PATH)
    ds = load_ember_dataset(sample_path)

    out_json = tmp_path / "global_shap.json"
    out_png = tmp_path / "shap_summary.png"
    global_summary = compute_global_shap_importance(
        X_sample=ds.X_test[:40],
        bundle=bundle,
        max_samples=40,
        top_k=15,
        output_json_path=out_json,
        output_plot_path=out_png,
    )

    assert global_summary["samples_explained"] == 40
    assert len(global_summary["top_features"]) == 15
    assert len(global_summary["group_importance"]) >= 5
    assert abs(sum(g["share_percent"] for g in global_summary["group_importance"]) - 100.0) < 0.5
    assert out_json.is_file()
    assert out_png.is_file()
    assert out_png.stat().st_size > 1000

    local_exp = explain_prediction_from_features(ds.X_test[0], bundle=bundle, top_k=10)
    pred = local_exp["prediction"]
    # Verify SHAP additivity matches actual model prediction probability
    assert abs(local_exp["reconstructed_probability"] - pred["malicious_probability"]) < 1e-4
    assert len(local_exp["top_contributions"]) == 10
    assert "SHAP Base Value" in local_exp["explainable_report_text"]


def test_explain_binary_file():
    if not DEFAULT_BEST_MODEL_PATH.is_file():
        pytest.skip("Trained best_model.joblib not found")

    exp = explain_binary_file("data/sample_programs/sample", top_k=10)
    assert exp["prediction"]["domain_applicability"] == "out_of_domain_warning"
    assert len(exp["top_contributions"]) == 10
    assert len(exp["group_breakdown"]) >= 1
