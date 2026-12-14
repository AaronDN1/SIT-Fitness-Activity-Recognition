"""Model training, participant-aware validation, and evaluation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GridSearchCV, GroupKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


@dataclass
class ModelResult:
    name: str
    feature_set: str
    accuracy: float
    macro_f1: float
    report: str
    confusion: np.ndarray
    estimator: object
    y_pred: np.ndarray


@dataclass
class ValidationResult:
    """Cross-validation result for one model and feature-set candidate."""

    name: str
    feature_set: str
    accuracy: float
    macro_f1: float
    estimator: object
    note: str


def compare_on_train(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    feature_set_name: str,
) -> list[ValidationResult]:
    """Tune and compare candidates using grouped CV on training data only.

    The estimator stored in each result is refit on all training participants.
    Model/feature selection must use the returned validation metrics, never
    metrics from the held-out test participants.
    """
    gkf = GroupKFold(n_splits=5)
    scoring = {"accuracy": "accuracy", "macro_f1": "f1_macro"}
    results: list[ValidationResult] = []

    knn = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier()),
        ]
    )
    knn_search = GridSearchCV(
        knn,
        {"clf__n_neighbors": [3, 5, 7, 11, 15, 21]},
        scoring=scoring,
        refit="macro_f1",
        cv=gkf,
        n_jobs=-1,
    )
    knn_search.fit(X, y, groups=groups)
    knn_index = knn_search.best_index_
    results.append(
        ValidationResult(
            name="KNN",
            feature_set=feature_set_name,
            accuracy=float(knn_search.cv_results_["mean_test_accuracy"][knn_index]),
            macro_f1=float(knn_search.cv_results_["mean_test_macro_f1"][knn_index]),
            estimator=knn_search.best_estimator_,
            note=f"best k = {knn_search.best_params_['clf__n_neighbors']}",
        )
    )

    svm = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", class_weight="balanced")),
        ]
    )
    svm_search = GridSearchCV(
        svm,
        {"clf__C": [0.1, 1, 10], "clf__gamma": ["scale", 0.01, 0.001]},
        scoring=scoring,
        refit="macro_f1",
        cv=gkf,
        n_jobs=-1,
    )
    svm_search.fit(X, y, groups=groups)
    svm_index = svm_search.best_index_
    results.append(
        ValidationResult(
            name="SVM",
            feature_set=feature_set_name,
            accuracy=float(svm_search.cv_results_["mean_test_accuracy"][svm_index]),
            macro_f1=float(svm_search.cv_results_["mean_test_macro_f1"][svm_index]),
            estimator=svm_search.best_estimator_,
            note=(
                f"best C = {svm_search.best_params_['clf__C']}, "
                f"gamma = {svm_search.best_params_['clf__gamma']}"
            ),
        )
    )

    baseline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", DummyClassifier(strategy="most_frequent")),
        ]
    )
    baseline_scores = cross_validate(
        baseline,
        X,
        y,
        groups=groups,
        scoring=scoring,
        cv=gkf,
        n_jobs=-1,
    )
    baseline.fit(X, y)
    results.append(
        ValidationResult(
            name="Majority baseline",
            feature_set=feature_set_name,
            accuracy=float(np.mean(baseline_scores["test_accuracy"])),
            macro_f1=float(np.mean(baseline_scores["test_macro_f1"])),
            estimator=baseline,
            note="most frequent class in each training fold",
        )
    )

    return results


def tune_on_train(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
) -> tuple[dict[str, object], dict[str, str]]:
    """Backward-compatible wrapper for participant-grouped training."""
    results = compare_on_train(X, y, groups, feature_set_name="")
    return (
        {result.name: result.estimator for result in results},
        {result.name: result.note for result in results},
    )


def evaluate_model(
    name: str,
    estimator: object,
    X_test: np.ndarray,
    y_test: np.ndarray,
    label_ids: list[int],
    target_names: list[str],
    feature_set_name: str,
) -> ModelResult:
    """Evaluate one already-selected model once on held-out participants."""
    y_pred = estimator.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    macro = f1_score(y_test, y_pred, average="macro", labels=label_ids)
    report = classification_report(
        y_test,
        y_pred,
        labels=label_ids,
        target_names=target_names,
        digits=4,
        zero_division=0,
    )
    cm = confusion_matrix(y_test, y_pred, labels=label_ids)
    return ModelResult(
        name=name,
        feature_set=feature_set_name,
        accuracy=acc,
        macro_f1=macro,
        report=report,
        confusion=cm,
        estimator=estimator,
        y_pred=y_pred,
    )


def evaluate_models(
    models: dict[str, object],
    X_test: np.ndarray,
    y_test: np.ndarray,
    label_ids: list[int],
    target_names: list[str],
    feature_set_name: str,
) -> list[ModelResult]:
    results: list[ModelResult] = []
    for name, est in models.items():
        results.append(
            evaluate_model(
                name,
                est,
                X_test,
                y_test,
                label_ids,
                target_names,
                feature_set_name,
            )
        )
    return results
