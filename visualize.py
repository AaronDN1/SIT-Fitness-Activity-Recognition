"""Plots and tables for the activity recognition report."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from models import ModelResult, ValidationResult


def comparison_bar_chart(
    results: list[ModelResult | ValidationResult],
    metric: str,
    title: str,
    out_path: Path,
) -> None:
    rows = [
        {
            "Model": r.name,
            "Feature set": r.feature_set,
            metric: getattr(r, "accuracy" if metric == "accuracy" else "macro_f1"),
        }
        for r in results
    ]
    df = pd.DataFrame(rows)
    df["Series"] = df["Model"] + " (" + df["Feature set"] + ")"

    plt.figure(figsize=(10, 5))
    sns.barplot(data=df, x="Series", y=metric, hue="Feature set")
    plt.xticks(rotation=25, ha="right")
    plt.title(title)
    plt.ylim(0, 1.05)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_confusion_matrix(
    cm: np.ndarray,
    labels: list[str],
    title: str,
    out_path: Path,
) -> None:
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def write_metrics_table(
    results: list[ModelResult | ValidationResult], out_path: Path
) -> None:
    df = pd.DataFrame(
        [
            {
                "model": r.name,
                "feature_set": r.feature_set,
                "accuracy": round(r.accuracy, 4),
                "macro_f1": round(r.macro_f1, 4),
            }
            for r in results
        ]
    )
    df.to_csv(out_path, index=False)
