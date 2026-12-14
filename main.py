"""
Human activity recognition from UCI smartphone sensor windows.

Run: python main.py
Optional: python main.py --example-index 42
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from sklearn.base import clone

from config import DEFAULT_DATA_DIR, RESULTS_DIR
from data_loader import load_dataset, summarize_loaded_data
from features import build_feature_sets
from models import compare_on_train, evaluate_model
from visualize import comparison_bar_chart, plot_confusion_matrix, write_metrics_table


def predict_window(
    estimator,
    X: np.ndarray,
    index: int,
    y_true: np.ndarray,
    subjects: np.ndarray,
    label_map: dict[int, str],
) -> str:
    x = X[index : index + 1]
    pred_id = int(estimator.predict(x)[0])
    true_id = int(y_true[index])
    subj = int(subjects[index])
    probs = None
    if hasattr(estimator, "predict_proba"):
        probs = estimator.predict_proba(x)[0]
    elif hasattr(estimator, "decision_function"):
        scores = estimator.decision_function(x)[0]
        if scores.ndim == 1:
            probs = scores
        else:
            probs = scores[np.argmax(scores)]

    lines = [
        "",
        "Single-window prediction",
        f"  Test window index: {index}",
        f"  Participant ID: {subj}",
        f"  Actual activity: {label_map[true_id]}",
        f"  Predicted activity: {label_map[pred_id]}",
        f"  Correct: {'yes' if pred_id == true_id else 'no'}",
    ]
    if probs is not None and hasattr(estimator, "classes_"):
        lines.append("  Class scores / probabilities:")
        for cls, p in zip(estimator.classes_, probs):
            lines.append(f"    {label_map[int(cls)]}: {float(p):.4f}")
    return "\n".join(lines)


def run(data_dir: Path, example_index: int | None) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Reading dataset from:\n  {data_dir}\n")
    train, test, label_map = load_dataset(data_dir)
    print(summarize_loaded_data(train, test, label_map))
    print()

    print("Extracting window features...")
    X_tr_acc, X_tr_full, _, _ = build_feature_sets(train)
    X_te_acc, X_te_full, _, _ = build_feature_sets(test)
    y_tr, y_te = train["y"], test["y"]
    groups = train["subjects"]
    print(f"  Accelerometer-only feature count: {X_tr_acc.shape[1]}")
    print(f"  Accelerometer + gyro feature count: {X_tr_full.shape[1]}")
    print()

    label_ids = sorted(label_map.keys())
    target_names = [label_map[i] for i in label_ids]

    feature_sets = (
        ("Accelerometer only", X_tr_acc, X_te_acc),
        ("Accelerometer + gyro", X_tr_full, X_te_full),
    )
    validation_results = []

    for feature_name, X_tr, _ in feature_sets:
        print(
            f"Comparing models ({feature_name}) with 5-fold GroupKFold "
            "by participant..."
        )
        results = compare_on_train(X_tr, y_tr, groups, feature_name)
        validation_results.extend(results)
        for r in results:
            print(
                f"  {r.name} [{r.feature_set}]: "
                f"validation accuracy={r.accuracy:.4f}, "
                f"validation macro F1={r.macro_f1:.4f}; {r.note}"
            )

    # Macro F1 is the selection metric. Accuracy is a deterministic tie-breaker.
    best_validation = max(
        validation_results,
        key=lambda result: (result.macro_f1, result.accuracy),
    )
    selected_X_train, selected_X_test = next(
        (candidate_X_train, candidate_X_test)
        for feature_name, candidate_X_train, candidate_X_test in feature_sets
        if feature_name == best_validation.feature_set
    )

    print("\n" + "=" * 60)
    print("Selection from training-participant cross-validation")
    print("=" * 60)
    print(f"  Model: {best_validation.name}")
    print(f"  Features: {best_validation.feature_set}")
    print(f"  Validation accuracy: {best_validation.accuracy:.4f}")
    print(f"  Validation macro F1: {best_validation.macro_f1:.4f}")
    print(f"  Configuration: {best_validation.note}")

    write_metrics_table(
        validation_results, RESULTS_DIR / "validation_metrics_summary.csv"
    )
    comparison_bar_chart(
        validation_results,
        "accuracy",
        "Grouped cross-validation accuracy by model and feature set",
        RESULTS_DIR / "validation_accuracy_comparison.png",
    )
    comparison_bar_chart(
        validation_results,
        "macro_f1",
        "Grouped cross-validation macro F1 by model and feature set",
        RESULTS_DIR / "validation_macro_f1_comparison.png",
    )

    print("\nTraining the selected combination on all training participants...")
    selected_estimator = clone(best_validation.estimator)
    selected_estimator.fit(selected_X_train, y_tr)

    print("Evaluating the selected combination on held-out test participants...")
    test_result = evaluate_model(
        best_validation.name,
        selected_estimator,
        selected_X_test,
        y_te,
        label_ids,
        target_names,
        best_validation.feature_set,
    )
    print(f"  Test accuracy: {test_result.accuracy:.4f}")
    print(f"  Test macro F1: {test_result.macro_f1:.4f}")
    print("\nPer-activity test report (selected on validation only)")
    print(test_result.report)
    write_metrics_table([test_result], RESULTS_DIR / "test_metrics_summary.csv")

    cm_path = RESULTS_DIR / "confusion_matrix_best.png"
    plot_confusion_matrix(
        test_result.confusion,
        target_names,
        f"Test confusion matrix - {best_validation.name} ({best_validation.feature_set})",
        cm_path,
    )

    report_path = RESULTS_DIR / "test_report_selected.txt"
    report_path.write_text(test_result.report, encoding="utf-8")

    if example_index is None:
        example_index = int(np.random.default_rng(42).integers(0, len(y_te)))

    if example_index < 0 or example_index >= len(y_te):
        raise ValueError(
            f"--example-index must be between 0 and {len(y_te) - 1}, got {example_index}"
        )

    print(
        predict_window(
            selected_estimator,
            selected_X_test,
            example_index,
            y_te,
            test["subjects"],
            label_map,
        )
    )

    print(f"\nFigures and tables saved to:\n  {RESULTS_DIR}")
    print("  - validation_metrics_summary.csv")
    print("  - validation_accuracy_comparison.png")
    print("  - validation_macro_f1_comparison.png")
    print("  - test_metrics_summary.csv")
    print("  - test_report_selected.txt")
    print("  - confusion_matrix_best.png")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Recognize activities from UCI HAR smartphone sensor windows."
    )
    p.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Path to the 'UCI HAR Dataset' folder (contains train/ and test/).",
    )
    p.add_argument(
        "--example-index",
        type=int,
        default=None,
        help="Test window index for the demo prediction (default: random with seed 42).",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args.data_dir.resolve(), args.example_index)
