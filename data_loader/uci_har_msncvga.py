"""UCI-HAR preprocessing for the MSNCVGA paper protocol.

The paper uses one triaxial accelerometer and one triaxial gyroscope, appends
the magnitude of each sensor, and interpolates segmented signals to 500 points.
It does not state whether UCI-HAR ``total_acc`` or ``body_acc`` was selected,
so this loader exposes that ambiguity and defaults to the directly measured
``total_acc`` signal.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline


ACTIVITIES = {
    0: "WALKING",
    1: "WALKING_UPSTAIRS",
    2: "WALKING_DOWNSTAIRS",
    3: "SITTING",
    4: "STANDING",
    5: "LAYING",
}


def _read_vector(path: Path, dtype: np.dtype) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"UCI-HAR file not found: {path}")
    return np.loadtxt(path, dtype=dtype)


def _read_axes(dataset_root: Path, split: str, prefix: str) -> np.ndarray:
    signal_dir = dataset_root / split / "Inertial Signals"
    axes = [
        _read_vector(signal_dir / f"{prefix}_{axis}_{split}.txt", np.float32)
        for axis in ("x", "y", "z")
    ]
    return np.stack(axes, axis=1)


def cubic_spline_interpolate(
    signals: np.ndarray,
    output_length: int = 500,
) -> np.ndarray:
    """Interpolate ``(N, C, L)`` signals along their temporal axis."""
    if signals.ndim != 3:
        raise ValueError(f"signals must have shape (N, C, L), got {signals.shape}")
    input_length = signals.shape[-1]
    if input_length == output_length:
        return signals.astype(np.float32, copy=False)

    source_positions = np.linspace(0.0, 1.0, input_length)
    target_positions = np.linspace(0.0, 1.0, output_length)
    spline = CubicSpline(source_positions, signals, axis=-1)
    return spline(target_positions).astype(np.float32)


def append_sensor_magnitudes(
    accelerometer: np.ndarray,
    gyroscope: np.ndarray,
) -> np.ndarray:
    """Create the paper's 8 channels: accel xyz+mag and gyro xyz+mag."""
    if accelerometer.shape != gyroscope.shape:
        raise ValueError(
            "accelerometer and gyroscope shapes must match, got "
            f"{accelerometer.shape} and {gyroscope.shape}"
        )
    accel_magnitude = np.linalg.norm(accelerometer, axis=1, keepdims=True)
    gyro_magnitude = np.linalg.norm(gyroscope, axis=1, keepdims=True)
    return np.concatenate(
        (accelerometer, accel_magnitude, gyroscope, gyro_magnitude),
        axis=1,
    ).astype(np.float32, copy=False)


def _load_split(
    dataset_root: Path,
    split: str,
    acc_source: str,
    output_length: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    acceleration_prefix = f"{acc_source}_acc"
    accelerometer = _read_axes(dataset_root, split, acceleration_prefix)
    gyroscope = _read_axes(dataset_root, split, "body_gyro")

    # The paper describes interpolation first and magnitude augmentation next.
    accelerometer = cubic_spline_interpolate(accelerometer, output_length)
    gyroscope = cubic_spline_interpolate(gyroscope, output_length)
    features = append_sensor_magnitudes(accelerometer, gyroscope)

    labels = _read_vector(
        dataset_root / split / f"y_{split}.txt",
        np.int64,
    ).reshape(-1) - 1
    subjects = _read_vector(
        dataset_root / split / f"subject_{split}.txt",
        np.int64,
    ).reshape(-1)
    return features, labels, subjects


def load_msncvga_uci_har(
    dataset_root: str | Path,
    acc_source: str = "total",
    output_length: int = 500,
) -> dict[str, object]:
    """Load and combine the official train/test partitions for 5-fold CV."""
    if acc_source not in {"total", "body"}:
        raise ValueError("acc_source must be either 'total' or 'body'")

    dataset_root = Path(dataset_root)
    train_x, train_y, train_subjects = _load_split(
        dataset_root,
        "train",
        acc_source,
        output_length,
    )
    test_x, test_y, test_subjects = _load_split(
        dataset_root,
        "test",
        acc_source,
        output_length,
    )

    features = np.concatenate((train_x, test_x), axis=0)
    labels = np.concatenate((train_y, test_y), axis=0)
    subjects = np.concatenate((train_subjects, test_subjects), axis=0)

    if features.shape != (10299, 8, output_length):
        raise ValueError(
            "unexpected paper-protocol UCI-HAR shape: "
            f"{features.shape}; expected (10299, 8, {output_length})"
        )
    if not np.isfinite(features).all():
        raise ValueError("preprocessed UCI-HAR features contain non-finite values")

    return {
        "activities": ACTIVITIES,
        "X": features,
        "y": labels,
        "subjects": subjects,
        "acc_source": acc_source,
        "input_length": output_length,
    }
