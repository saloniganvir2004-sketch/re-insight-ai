"""Training, hyperparameter tuning, model comparison, and evaluation on EMBER-2018."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from ml.dataset import MalwareDataset, load_ember_dataset
from ml.preprocessing import build_linear_preprocessor, build_tree_preprocessor

DEFAULT_MODEL_DIR = Path("artifacts/models")


def evaluate_classifier(
    estimator: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    model_name: str,
) -> dict[str, Any]:
    """Compute held-out classification metrics and sampled ROC curve points."""
    y_pred = estimator.predict(X_test)
    if hasattr(estimator, "predict_proba"):
        y_prob = estimator.predict_proba(X_test)[:, 1]
    else:
        scores = estimator.decision_function(X_test)
        y_prob = 1.0 / (1.0 + np.exp(-scores))

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    fpr, tpr, _ = roc_curve(y_test, y_prob)

    # Downsample ROC curve to <= 120 points for compact JSON storage & UI plotting
    if len(fpr) > 120:
        indices = np.linspace(0, len(fpr) - 1, 120, dtype=int)
        fpr = fpr[indices]
        tpr = tpr[indices]

    return {
        "model_name": model_name,
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "confusion_matrix": {
            "labels": ["Benign (0)", "Malicious (1)"],
            "matrix": cm.tolist(),
            "tn": int(cm[0, 0]),
            "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]),
            "tp": int(cm[1, 1]),
        },
        "classification_report": classification_report(
            y_test,
            y_pred,
            target_names=["Benign", "Malicious"],
            output_dict=True,
            zero_division=0,
        ),
        "roc_curve": {
            "fpr": [round(float(v), 5) for v in fpr],
            "tpr": [round(float(v), 5) for v in tpr],
        },
    }


def _train_baseline(X_train: np.ndarray, y_train: np.ndarray, random_state: int) -> tuple[Pipeline, dict[str, Any]]:
    t0 = time.monotonic()
    print("[train] Fitting baseline LogisticRegression...", flush=True)
    pipe = Pipeline(
        steps=[
            ("preprocessor", build_linear_preprocessor()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=500,
                    C=1.0,
                    tol=1e-3,
                    class_weight="balanced",
                    random_state=random_state,
                ),
            ),
        ]
    )
    pipe.fit(X_train, y_train)
    print(f"[train] Baseline done in {time.monotonic() - t0:.1f}s", flush=True)
    return pipe, {
        "tuning_method": "fixed_baseline",
        "best_params": {"C": 1.0, "class_weight": "balanced"},
        "cv_roc_auc": None,
        "train_seconds": round(time.monotonic() - t0, 2),
    }


def _train_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
    random_state: int,
    n_iter: int = 4,
    cv_splits: int = 3,
) -> tuple[Pipeline, dict[str, Any]]:
    t0 = time.monotonic()
    print("[train] Tuning RandomForestClassifier...", flush=True)
    pipe = Pipeline(
        steps=[
            ("preprocessor", build_tree_preprocessor()),
            (
                "classifier",
                RandomForestClassifier(
                    class_weight="balanced",
                    n_jobs=4,
                    random_state=random_state,
                ),
            ),
        ]
    )
    param_dist = {
        "classifier__n_estimators": [120, 200],
        "classifier__max_depth": [14, 22, None],
        "classifier__min_samples_leaf": [1, 2, 4],
        "classifier__max_features": ["sqrt", "log2"],
    }
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    search = RandomizedSearchCV(
        estimator=pipe,
        param_distributions=param_dist,
        n_iter=n_iter,
        scoring="roc_auc",
        cv=cv,
        n_jobs=1,
        random_state=random_state,
        refit=True,
    )
    search.fit(X_train, y_train)
    print(f"[train] RandomForest done in {time.monotonic() - t0:.1f}s (CV AUC={search.best_score_:.4f})", flush=True)
    return search.best_estimator_, {
        "tuning_method": f"RandomizedSearchCV ({n_iter} candidates, {cv_splits}-fold StratifiedKFold)",
        "best_params": search.best_params_,
        "cv_roc_auc": round(float(search.best_score_), 4),
        "train_seconds": round(time.monotonic() - t0, 2),
    }


def _train_lightgbm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    random_state: int,
    n_iter: int = 6,
    cv_splits: int = 3,
) -> tuple[Pipeline, dict[str, Any]]:
    t0 = time.monotonic()
    print("[train] Tuning LGBMClassifier...", flush=True)
    pipe = Pipeline(
        steps=[
            ("preprocessor", build_tree_preprocessor()),
            (
                "classifier",
                LGBMClassifier(
                    objective="binary",
                    class_weight="balanced",
                    n_jobs=4,
                    random_state=random_state,
                    verbose=-1,
                ),
            ),
        ]
    )
    param_dist = {
        "classifier__n_estimators": [150, 250],
        "classifier__learning_rate": [0.05, 0.1],
        "classifier__num_leaves": [31, 63],
        "classifier__max_depth": [-1, 10],
        "classifier__subsample": [0.8, 1.0],
        "classifier__colsample_bytree": [0.5, 0.8],
    }
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    search = RandomizedSearchCV(
        estimator=pipe,
        param_distributions=param_dist,
        n_iter=n_iter,
        scoring="roc_auc",
        cv=cv,
        n_jobs=1,
        random_state=random_state,
        refit=True,
    )
    search.fit(X_train, y_train)
    print(f"[train] LightGBM done in {time.monotonic() - t0:.1f}s (CV AUC={search.best_score_:.4f})", flush=True)
    return search.best_estimator_, {
        "tuning_method": f"RandomizedSearchCV ({n_iter} candidates, {cv_splits}-fold StratifiedKFold)",
        "best_params": search.best_params_,
        "cv_roc_auc": round(float(search.best_score_), 4),
        "train_seconds": round(time.monotonic() - t0, 2),
    }


def train_and_evaluate_pipeline(
    dataset: MalwareDataset | None = None,
    dataset_path: str | Path | None = None,
    output_dir: str | Path = DEFAULT_MODEL_DIR,
    random_state: int = 42,
    rf_iter: int = 4,
    lgbm_iter: int = 6,
    cv_splits: int = 3,
) -> dict[str, Any]:
    """Run leak-free training, hyperparameter tuning, comparison, and artifact persistence."""
    if dataset is None:
        dataset = load_ember_dataset(dataset_path=dataset_path, random_state=random_state)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    models_spec = [
        ("Logistic Regression (Baseline)", "baseline_logistic_regression.joblib", _train_baseline(dataset.X_train, dataset.y_train, random_state)),
        (
            "Random Forest",
            "random_forest.joblib",
            _train_random_forest(dataset.X_train, dataset.y_train, random_state, n_iter=rf_iter, cv_splits=cv_splits),
        ),
        (
            "LightGBM (Gradient Boosting)",
            "lightgbm.joblib",
            _train_lightgbm(dataset.X_train, dataset.y_train, random_state, n_iter=lgbm_iter, cv_splits=cv_splits),
        ),
    ]

    comparison: list[dict[str, Any]] = []
    trained_bundles: dict[str, tuple[Pipeline, dict[str, Any]]] = {}

    for display_name, filename, (pipeline, tuning_info) in models_spec:
        eval_metrics = evaluate_classifier(pipeline, dataset.X_test, dataset.y_test, display_name)
        eval_metrics["tuning"] = tuning_info
        eval_metrics["artifact_file"] = filename
        comparison.append(eval_metrics)

        bundle = {
            "model_name": display_name,
            "pipeline": pipeline,
            "feature_names": dataset.feature_names,
            "metrics": eval_metrics,
            "dataset_metadata": dataset.metadata,
        }
        joblib.dump(bundle, out_dir / filename, compress=3)
        trained_bundles[display_name] = (pipeline, eval_metrics)

    # Select best model strictly on held-out ROC-AUC (tie-breaker F1)
    best_entry = max(comparison, key=lambda m: (m["roc_auc"], m["f1_score"]))
    best_name = best_entry["model_name"]
    best_pipeline, best_metrics = trained_bundles[best_name]

    best_bundle = {
        "model_name": best_name,
        "pipeline": best_pipeline,
        "feature_names": dataset.feature_names,
        "metrics": best_metrics,
        "dataset_metadata": dataset.metadata,
        "task_scope": {
            "classification_target": "Binary-level Windows PE Malware vs. Benign Classification",
            "distinction_note": (
                "This ML pipeline classifies whole-binary PE static signatures (malicious vs. benign) "
                "using EMBER-2018 features. It does NOT perform semantic software function understanding, "
                "which is handled separately by Ghidra decompilation, CFG extraction, and optional local LLM summarization."
            ),
        },
    }
    joblib.dump(best_bundle, out_dir / "best_model.joblib", compress=3)

    report = {
        "dataset": dataset.metadata,
        "best_model": best_name,
        "models": comparison,
        "task_scope": best_bundle["task_scope"],
    }
    (out_dir / "evaluation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "feature_schema.json").write_text(
        json.dumps({"feature_count": len(dataset.feature_names), "feature_names": dataset.feature_names}, indent=2),
        encoding="utf-8",
    )
    return report


if __name__ == "__main__":
    summary = train_and_evaluate_pipeline()
    print("Best model:", summary["best_model"])
    for m in summary["models"]:
        print(
            f" - {m['model_name']}: acc={m['accuracy']}, prec={m['precision']}, "
            f"rec={m['recall']}, f1={m['f1_score']}, roc_auc={m['roc_auc']}"
        )
