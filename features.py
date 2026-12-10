"""Time-domain features from 128-sample inertial windows."""

from __future__ import annotations

import numpy as np

from config import ACC_SIGNALS, GYRO_SIGNALS


def _axis_features(signal: np.ndarray) -> np.ndarray:
    """mean, std, min, max for each window (rows)."""
    return np.column_stack(
        [
            np.mean(signal, axis=1),
            np.std(signal, axis=1),
            np.min(signal, axis=1),
            np.max(signal, axis=1),
        ]
    )


def _magnitude_features(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    mag = np.sqrt(x**2 + y**2 + z**2)
    return _axis_features(mag)


def extract_features(
    acc: dict[str, np.ndarray],
    gyro: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, list[str]]:
    """
    Build feature matrix for all windows.

    accelerometer-only: per-axis stats + acceleration magnitude stats.
    accelerometer + gyro: same for acc and gyro channels.
    """
    parts: list[np.ndarray] = []
    names: list[str] = []

    for axis in ACC_SIGNALS:
        arr = acc[axis]
        key = axis.replace("body_acc_", "")
        stats = _axis_features(arr)
        parts.append(stats)
        for stat in ("mean", "std", "min", "max"):
            names.append(f"acc_{key}_{stat}")

    mag_acc = _magnitude_features(
        acc["body_acc_x"], acc["body_acc_y"], acc["body_acc_z"]
    )
    parts.append(mag_acc)
    for stat in ("mean", "std", "min", "max"):
        names.append(f"acc_mag_{stat}")

    if gyro is not None:
        for axis in GYRO_SIGNALS:
            arr = gyro[axis]
            key = axis.replace("body_gyro_", "")
            stats = _axis_features(arr)
            parts.append(stats)
            for stat in ("mean", "std", "min", "max"):
                names.append(f"gyro_{key}_{stat}")

        mag_gyro = _magnitude_features(
            gyro["body_gyro_x"], gyro["body_gyro_y"], gyro["body_gyro_z"]
        )
        parts.append(mag_gyro)
        for stat in ("mean", "std", "min", "max"):
            names.append(f"gyro_mag_{stat}")

    return np.hstack(parts), names


def build_feature_sets(
    bundle: dict,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """Return (acc_only, acc_gyro, acc_names, full_names) for a loaded split."""
    acc_only, acc_names = extract_features(bundle["acc"], gyro=None)
    acc_gyro, full_names = extract_features(bundle["acc"], gyro=bundle["gyro"])
    return acc_only, acc_gyro, acc_names, full_names