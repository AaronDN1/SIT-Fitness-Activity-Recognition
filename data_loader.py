"""Load UCI HAR inertial windows, labels, and participant IDs."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from config import ACC_SIGNALS, ACTIVITY_NAMES, GYRO_SIGNALS


def _read_matrix(path: Path) -> np.ndarray:
    return np.loadtxt(path)


def _inertial_path(split_dir: Path, signal: str, split: str) -> Path:
    filename = f"{signal}_{split}.txt"
    return split_dir / "Inertial Signals" / filename


def load_split(data_dir: Path, split: str) -> dict:
    """Load one split ('train' or 'test')."""
    split_dir = data_dir / split
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Missing split folder: {split_dir}")

    acc = {
        axis: _read_matrix(_inertial_path(split_dir, axis, split))
        for axis in ACC_SIGNALS
    }
    gyro = {
        axis: _read_matrix(_inertial_path(split_dir, axis, split))
        for axis in GYRO_SIGNALS
    }
    y = _read_matrix(split_dir / f"y_{split}.txt").astype(int).ravel()
    subjects = _read_matrix(split_dir / f"subject_{split}.txt").astype(int).ravel()

    n_windows = y.shape[0]
    for name, arr in {**acc, **gyro}.items():
        if arr.shape[0] != n_windows:
            raise ValueError(
                f"{name}_{split}: expected {n_windows} rows, got {arr.shape[0]}"
            )
        if arr.shape[1] != 128:
            raise ValueError(
                f"{name}_{split}: expected 128 samples per window, got {arr.shape[1]}"
            )

    return {
        "acc": acc,
        "gyro": gyro,
        "y": y,
        "subjects": subjects,
        "split": split,
    }


def load_dataset(data_dir: Path) -> tuple[dict, dict, dict[int, str]]:
    """Load train and test splits and activity label map."""
    labels_path = data_dir / "activity_labels.txt"
    if not labels_path.is_file():
        raise FileNotFoundError(f"Dataset not found at {data_dir}")

    train = load_split(data_dir, "train")
    test = load_split(data_dir, "test")

    # Merge official names with friendly display names
    label_map: dict[int, str] = {}
    for line in labels_path.read_text(encoding="utf-8").strip().splitlines():
        idx_str, _raw = line.strip().split(maxsplit=1)
        idx = int(idx_str)
        label_map[idx] = ACTIVITY_NAMES.get(idx, _raw.replace("_", " ").title())

    return train, test, label_map


def summarize_loaded_data(train: dict, test: dict, label_map: dict[int, str]) -> str:
    """Human-readable summary for console output."""
    lines = [
        "Data load check: OK",
        f"  Train windows: {train['y'].shape[0]}",
        f"  Test windows:  {test['y'].shape[0]}",
        f"  Samples per window: 128",
        f"  Accelerometer axes: {', '.join(ACC_SIGNALS)}",
        f"  Gyroscope axes: {', '.join(GYRO_SIGNALS)}",
        "",
        "Activities:",
    ]
    for idx in sorted(label_map):
        n_tr = int((train["y"] == idx).sum())
        n_te = int((test["y"] == idx).sum())
        lines.append(f"  {idx} — {label_map[idx]}: train={n_tr}, test={n_te}")

    train_subj = np.unique(train["subjects"])
    test_subj = np.unique(test["subjects"])
    overlap = set(train_subj) & set(test_subj)
    lines.extend(
        [
            "",
            "Participants:",
            f"  Train subjects ({len(train_subj)}): {sorted(train_subj.tolist())}",
            f"  Test subjects ({len(test_subj)}): {sorted(test_subj.tolist())}",
        ]
    )
    if overlap:
        lines.append(f"  WARNING: subjects in both splits: {sorted(overlap)}")
    else:
        lines.append("  Participant split: disjoint (good for evaluation).")

    return "\n".join(lines)