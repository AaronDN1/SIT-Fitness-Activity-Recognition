"""
Human activity recognition from UCI smartphone sensor windows.

Run: python main.py
Optional: python main.py --example-index 42
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from config import DEFAULT_DATA_DIR, RESULTS_DIR
from data_loader import load_dataset, summarize_loaded_data
from features import build_feature_sets
from models import evaluate_models, tune_on_train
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

    all_results = []
    best_combo = None
    best_f1 = -1.0
    best_models = None
    best_X_test = None
    best_feature_name = ""

    for feature_name, X_tr, X_te in (
        ("Accelerometer only", X_tr_acc, X_te_acc),
        ("Accelerometer + gyro", X_tr_full, X_te_full),
    ):
        print(f"Tuning models ({feature_name}) with 5-fold GroupKFold by participant...")
        models, tune_notes = tune_on_train(X_tr, y_tr, groups)
        for mname, note in tune_notes.items():
            if mname in ("KNN", "SVM"):
                print(f"  {mname}: {note}")

        print(f"Evaluating on held-out test participants ({feature_name})...")
        results = evaluate_models(
            models, X_te, y_te, label_ids, target_names, feature_name
        )
        all_results.extend(results)

        for r in results:
            print(
                f"  {r.name} [{r.feature_set}]: "
                f"accuracy={r.accuracy:.4f}, macro F1={r.macro_f1:.4f}"
            )
            if r.macro_f1 > best_f1:
                best_f1 = r.macro_f1
                best_combo = r
                best_models = models
                best_X_test = X_te
                best_feature_name = feature_name

    print("\n" + "=" * 60)
    print("Model comparison (accuracy & macro F1)")
    print("=" * 60)
    write_metrics_table(all_results, RESULTS_DIR / "metrics_summary.csv")
    comparison_bar_chart(
        all_results,
        "accuracy",
        "Test accuracy by model and feature set",
        RESULTS_DIR / "accuracy_comparison.png",
    )
    comparison_bar_chart(
        all_results,
        "macro_f1",
        "Test macro F1 by model and feature set",
        RESULTS_DIR / "macro_f1_comparison.png",
    )

    print("\nPer-activity reports (best macro F1 on test set)")
    print(f"  Model: {best_combo.name}")
    print(f"  Features: {best_feature_name}")
    print(best_combo.report)

    cm_path = RESULTS_DIR / "confusion_matrix_best.png"
    plot_confusion_matrix(
        best_combo.confusion,
        target_names,
        f"Confusion matrix — {best_combo.name} ({best_feature_name})",
        cm_path,
    )

    for r in all_results:
        safe = f"{r.name}_{r.feature_set}".replace(" ", "_").replace("+", "and")
        report_path = RESULTS_DIR / f"report_{safe}.txt"
        report_path.write_text(r.report, encoding="utf-8")

    if example_index is None:
        example_index = int(np.random.default_rng(42).integers(0, len(y_te)))

    if example_index < 0 or example_index >= len(y_te):
        raise ValueError(
            f"--example-index must be between 0 and {len(y_te) - 1}, got {example_index}"
        )

    best_est = best_models[best_combo.name]
    print(
        predict_window(
            best_est,
            best_X_test,
            example_index,
            y_te,
            test["subjects"],
            label_map,
        )
    )

    print(f"\nFigures and tables saved to:\n  {RESULTS_DIR}")
    print("  - metrics_summary.csv")
    print("  - accuracy_comparison.png")
    print("  - macro_f1_comparison.png")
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