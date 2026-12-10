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
from sklearn.model_selection import GridSearchCV, GroupKFold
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


def tune_on_train(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
) -> tuple[dict[str, object], dict[str, str]]:
    """Participant-grouped grid search on training data only."""
    gkf = GroupKFold(n_splits=5)
    tuned: dict[str, object] = {}
    notes: dict[str, str] = {}

    knn = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier()),
        ]
    )
    knn_search = GridSearchCV(
        knn,
        {"clf__n_neighbors": [3, 5, 7, 11, 15, 21]},
        scoring="f1_macro",
        cv=gkf,
        n_jobs=-1,
    )
    knn_search.fit(X, y, groups=groups)
    tuned["KNN"] = knn_search.best_estimator_
    notes["KNN"] = f"best k = {knn_search.best_params_['clf__n_neighbors']}"

    svm = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", class_weight="balanced", probability=True)),
        ]
    )
    svm_search = GridSearchCV(
        svm,
        {"clf__C": [0.1, 1, 10], "clf__gamma": ["scale", 0.01, 0.001]},
        scoring="f1_macro",
        cv=gkf,
        n_jobs=-1,
    )
    svm_search.fit(X, y, groups=groups)
    tuned["SVM"] = svm_search.best_estimator_
    notes["SVM"] = (
        f"best C = {svm_search.best_params_['clf__C']}, "
        f"gamma = {svm_search.best_params_['clf__gamma']}"
    )

    baseline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", DummyClassifier(strategy="most_frequent")),
        ]
    )
    baseline.fit(X, y)
    tuned["Majority baseline"] = baseline
    notes["Majority baseline"] = "most frequent training class"

    return tuned, notes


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
        y_pred = est.predict(X_test)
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
        results.append(
            ModelResult(
                name=name,
                feature_set=feature_set_name,
                accuracy=acc,
                macro_f1=macro,
                report=report,
                confusion=cm,
                estimator=est,
                y_pred=y_pred,
            )
        )
    return results