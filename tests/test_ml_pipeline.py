import json
from pathlib import Path

import numpy as np
import pytest

from ml.dataset import load_ember_dataset, validate_feature_matrix
from ml.feature_extractor import extract_ember_features_from_bytes, extract_ember_features_from_file
from ml.feature_names import EMBER_FEATURE_DIM, get_ember_feature_names, get_feature_group
from ml.predict import load_model_bundle, predict_binary_file, predict_from_features
from ml.train import train_and_evaluate_pipeline


def test_ember_feature_names_and_groups():
    names = get_ember_feature_names()
    assert len(names) == EMBER_FEATURE_DIM
    assert len(set(names)) == EMBER_FEATURE_DIM
    assert get_feature_group(names[0]) == "Byte & Entropy Histograms"
    assert get_feature_group("imports_library_hash_000") == "Imported Libraries & APIs"


def test_feature_extractor_dimensions_and_domain_warning():
    vec = extract_ember_features_from_bytes(b"MZ" + b"\x00" * 100 + b"http://example.com")
    assert vec.shape == (EMBER_FEATURE_DIM,)
    assert np.all(np.isfinite(vec))

    sample_info = extract_ember_features_from_file("data/sample_programs/sample")
    assert sample_info["vector"].shape == (EMBER_FEATURE_DIM,)
    assert sample_info["is_pe"] is False
    assert sample_info["domain_applicability"] == "out_of_domain_warning"


def test_dataset_validation_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        validate_feature_matrix(np.zeros((20, 10)), np.zeros(20, dtype=int))
    with pytest.raises(ValueError):
        validate_feature_matrix(np.zeros((20, EMBER_FEATURE_DIM)), np.zeros(20, dtype=int))


def test_load_ember_sample_dataset():
    sample_path = Path("data/ember_eval_sample.npz")
    if not sample_path.is_file():
        pytest.skip("EMBER eval sample archive not present")
    ds = load_ember_dataset(sample_path)
    assert ds.X_train.shape[1] == EMBER_FEATURE_DIM
    assert ds.X_test.shape[1] == EMBER_FEATURE_DIM
    assert set(np.unique(ds.y_train).tolist()) == {0, 1}
    assert set(np.unique(ds.y_test).tolist()) == {0, 1}


def test_training_pipeline_on_sample_archive(tmp_path):
    sample_path = Path("data/ember_eval_sample.npz")
    if not sample_path.is_file():
        pytest.skip("EMBER eval sample archive not present")

    ds = load_ember_dataset(sample_path)
    out_dir = tmp_path / "models"
    report = train_and_evaluate_pipeline(
        dataset=ds,
        output_dir=out_dir,
        rf_iter=2,
        lgbm_iter=2,
        cv_splits=2,
    )

    assert (out_dir / "best_model.joblib").is_file()
    assert (out_dir / "evaluation_report.json").is_file()
    assert len(report["models"]) == 3
    for model_entry in report["models"]:
        for metric in ("accuracy", "precision", "recall", "f1_score", "roc_auc", "confusion_matrix"):
            assert metric in model_entry
        assert 0.0 <= model_entry["roc_auc"] <= 1.0

    bundle = load_model_bundle(out_dir / "best_model.joblib")
    pred = predict_from_features(ds.X_test[0], bundle=bundle)
    assert pred["predicted_class"] in {"Benign", "Malicious"}
    assert 0.0 <= pred["malicious_probability"] <= 1.0
    assert 0.0 <= pred["confidence"] <= 1.0

    file_pred = predict_binary_file("data/sample_programs/sample", bundle=bundle)
    assert file_pred["domain_applicability"] == "out_of_domain_warning"
