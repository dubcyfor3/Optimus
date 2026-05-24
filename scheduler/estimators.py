#!/usr/bin/env python3
"""Clean chunk-scheduler estimators with explicit offline/runtime split.

Stage 1:
    Build JSON artifacts from source data.
Stage 2:
    Load those JSON artifacts to construct lightweight runtime estimators.
Stage 3:
    Call the runtime estimators inside the scheduler for each iteration.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DEFAULT_DECODING_TIME_CSV_PATH = Path("share/0323_decoding_time_extend32.csv")
DEFAULT_UNMASK_ARTIFACT_PATH = Path("scheduler/estimator_configs/unmask_default.json")
DEFAULT_FORWARD_TIME_ARTIFACT_PATH = Path("scheduler/estimator_configs/fwd_default.json")
DEFAULT_UNMASK_STATS_DIR = Path(
    "output/all_streaming/JetLM/SDAR-8B-Chat-b32/anon8231489123/ShareGPT_Vicuna_unfiltered"
)
DEFAULT_FORWARD_TIME_MID_SPLIT_THRESHOLD = 256.0
DEFAULT_FORWARD_TIME_UPPER_SPLIT_THRESHOLD = 512.0
DEFAULT_FORWARD_TIME_TRANSITION_HALF_WIDTH = 32.0

def _write_json(path: Path, payload: dict) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
    return payload


def _load_forward_time_rows(csv_path: Path) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    required_fields = (
        "chunk_size",
        "extended_window_chunk_size",
        "mean_tokens_per_fwd_per_seq",
        "bs",
        "total_output_tokens",
        "decode_time_sec",
        "mean_tokens_per_fwd",
    )
    with open(csv_path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                parsed = {field: float(row[field]) for field in required_fields}
            except (KeyError, TypeError, ValueError):
                continue
            rows.append(parsed)
    return rows


def _load_unmask_points_from_stats_dir(stats_dir: Path) -> dict[int, float]:
    """Load chunk_size -> unmasked_mean from forward-pass summary JSON files."""
    point_map: dict[int, float] = {}
    for json_path in sorted(stats_dir.glob("forward_pass_records_chunk_*.json")):
        chunk_size_text = json_path.stem.split("forward_pass_records_chunk_")[-1]
        try:
            chunk_size = int(chunk_size_text)
        except ValueError:
            continue
        try:
            with open(json_path, encoding="utf-8") as f:
                payload = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        unmasked_mean = payload.get("mask_unmask_pairs", {}).get("stats", {}).get("unmasked_mean")
        if unmasked_mean is None:
            continue
        point_map[chunk_size] = float(unmasked_mean)
    return point_map


def _fit_forward_time_segment(rows: list[tuple[float, float, float]]) -> np.ndarray:
    """Fit bias + total_tokens on one token segment."""
    if not rows:
        raise ValueError("Need at least one row to fit a forward-time segment")
    total_tokens_vec = np.array([row[0] for row in rows], dtype=float)
    target_vec = np.array([row[2] for row in rows], dtype=float)
    design = np.column_stack((
        np.ones_like(total_tokens_vec),
        total_tokens_vec,
    ))
    coeffs, _, _, _ = np.linalg.lstsq(design, target_vec, rcond=None)
    return coeffs


def _segment_predictions(rows: list[tuple[float, float, float]], coeffs: np.ndarray) -> np.ndarray:
    """Return predicted forward time for one segment."""
    total_tokens_vec = np.array([row[0] for row in rows], dtype=float)
    return coeffs[0] + coeffs[1] * total_tokens_vec


def _fit_positive_line(
    x_values: np.ndarray,
    y_values: np.ndarray,
    *,
    min_slope: float = 1e-9,
) -> tuple[float, float]:
    """Fit y = intercept + slope * x with slope constrained to be positive."""
    x_centered = x_values - float(np.mean(x_values))
    y_centered = y_values - float(np.mean(y_values))
    denom = float(np.dot(x_centered, x_centered))
    unconstrained_slope = 0.0 if denom <= 0 else float(np.dot(x_centered, y_centered) / denom)
    slope = max(min_slope, unconstrained_slope)
    intercept = float(np.mean(y_values) - slope * np.mean(x_values))
    return intercept, slope


def _fit_positive_anchored_slope(
    x_values: np.ndarray,
    y_values: np.ndarray,
    *,
    anchor_x: float,
    anchor_y: float,
    min_slope: float = 1e-9,
) -> float:
    """Fit y = anchor_y + slope * (x - anchor_x) with positive slope."""
    dx = x_values - anchor_x
    denom = float(np.dot(dx, dx))
    unconstrained_slope = 0.0 if denom <= 0 else float(np.dot(dx, y_values - anchor_y) / denom)
    return max(min_slope, unconstrained_slope)


def _blend_linear(
    left_value: float | np.ndarray,
    right_value: float | np.ndarray,
    alpha: float | np.ndarray,
) -> float | np.ndarray:
    """Blend between two values with alpha in [0, 1]."""
    alpha = np.clip(np.asarray(alpha, dtype=float), 0.0, 1.0)
    return (1.0 - alpha) * left_value + alpha * right_value


def build_unmask_estimator_artifact(
    output_path: str | Path = DEFAULT_UNMASK_ARTIFACT_PATH,
    stats_dir: str | Path = DEFAULT_UNMASK_STATS_DIR,
    points: dict[int, float] | None = None,
) -> dict:
    """Stage 1: save the full interpolated chunk-size curve."""
    point_map = dict(
        _load_unmask_points_from_stats_dir(Path(stats_dir)) if points is None else points
    )
    if not point_map:
        raise ValueError(f"No unmask points found in {stats_dir}")
    point_map[0] = 0.0
    source_points = sorted((int(chunk_size), float(point_map[chunk_size])) for chunk_size in point_map)
    chunk_grid = np.arange(source_points[0][0], source_points[-1][0] + 1)
    interp_values = np.interp(
        chunk_grid,
        [point[0] for point in source_points],
        [point[1] for point in source_points],
    )
    payload = {
        "artifact_type": "dense_unmask_estimator",
        "source": str(Path(stats_dir)),
        "source_points": [
            {"chunk_size": chunk_size, "expected_unmask": expected_unmask}
            for chunk_size, expected_unmask in source_points
        ],
        "values": [
            {"chunk_size": int(chunk_size), "expected_unmask": float(expected_unmask)}
            for chunk_size, expected_unmask in zip(chunk_grid, interp_values)
        ],
    }
    return _write_json(Path(output_path), payload)


def build_forward_time_estimator_artifact(
    csv_path: str | Path = DEFAULT_DECODING_TIME_CSV_PATH,
    output_path: str | Path = DEFAULT_FORWARD_TIME_ARTIFACT_PATH,
    mid_split_threshold: float = DEFAULT_FORWARD_TIME_MID_SPLIT_THRESHOLD,
    upper_split_threshold: float = DEFAULT_FORWARD_TIME_UPPER_SPLIT_THRESHOLD,
    transition_half_width: float = DEFAULT_FORWARD_TIME_TRANSITION_HALF_WIDTH,
) -> dict:
    """Stage 1: fit a positive-slope continuous piecewise-linear forward-time model."""
    csv_path = Path(csv_path)
    rows = _load_forward_time_rows(csv_path)

    samples: list[tuple[float, float, float]] = []
    for row in rows:
        batch_size = row["bs"]
        mean_tokens_per_fwd = row["mean_tokens_per_fwd"]
        mean_tokens_per_fwd_per_seq = row["mean_tokens_per_fwd_per_seq"]
        total_output_tokens = row["total_output_tokens"]
        if batch_size <= 0 or mean_tokens_per_fwd <= 0 or mean_tokens_per_fwd_per_seq <= 0 or total_output_tokens <= 0:
            continue

        tokens_per_sequence = mean_tokens_per_fwd / mean_tokens_per_fwd_per_seq
        if tokens_per_sequence <= 0:
            continue

        num_forwards = total_output_tokens / tokens_per_sequence
        if num_forwards <= 0:
            continue

        total_tokens = mean_tokens_per_fwd
        forward_time_ms = row["decode_time_sec"] / num_forwards * 1000.0
        samples.append((total_tokens, batch_size, forward_time_ms))

    if not samples:
        raise ValueError(f"No usable regression samples found in {csv_path}")

    mid_split_threshold = float(mid_split_threshold)
    upper_split_threshold = float(upper_split_threshold)
    transition_half_width = float(transition_half_width)
    if not (0 < mid_split_threshold < upper_split_threshold):
        raise ValueError("Expected 0 < mid_split_threshold < upper_split_threshold")
    if transition_half_width < 0:
        raise ValueError("Expected non-negative transition_half_width")

    tiny_samples = [sample for sample in samples if sample[0] <= mid_split_threshold]
    small_samples = [
        sample for sample in samples
        if mid_split_threshold < sample[0] <= upper_split_threshold
    ]
    large_samples = [sample for sample in samples if sample[0] > upper_split_threshold]
    if not tiny_samples or not small_samples or not large_samples:
        raise ValueError("Configured thresholds do not leave samples in all three segments")

    tiny_x = np.array([sample[0] for sample in tiny_samples], dtype=float)
    tiny_y = np.array([sample[2] for sample in tiny_samples], dtype=float)
    small_x = np.array([sample[0] for sample in small_samples], dtype=float)
    small_y = np.array([sample[2] for sample in small_samples], dtype=float)
    large_x = np.array([sample[0] for sample in large_samples], dtype=float)
    large_y = np.array([sample[2] for sample in large_samples], dtype=float)

    low_intercept, low_slope = _fit_positive_line(tiny_x, tiny_y)
    mid_anchor_y = low_intercept + low_slope * mid_split_threshold
    middle_slope = _fit_positive_anchored_slope(
        small_x,
        small_y,
        anchor_x=mid_split_threshold,
        anchor_y=mid_anchor_y,
    )
    high_anchor_y = mid_anchor_y + middle_slope * (upper_split_threshold - mid_split_threshold)
    high_slope = _fit_positive_anchored_slope(
        large_x,
        large_y,
        anchor_x=upper_split_threshold,
        anchor_y=high_anchor_y,
    )

    payload = {
        "artifact_type": "smooth_positive_piecewise_linear_forward_time_estimator",
        "source": str(csv_path),
        "thresholds": {
            "tiny_to_small": mid_split_threshold,
            "small_to_large": upper_split_threshold,
        },
        "transition_half_width": transition_half_width,
        "features": [
            "low_intercept",
            "low_slope",
            "middle_slope",
            "high_slope",
        ],
        "coefficients": [
            low_intercept,
            low_slope,
            middle_slope,
            high_slope,
        ],
        "region_sample_counts": {
            "tiny_tokens": len(tiny_samples),
            "small_tokens": len(small_samples),
            "large_tokens": len(large_samples),
        },
        "sample_count": len(samples),
        "notes": [
            "Derived from share/0323_decoding_time_extend32.csv.",
            "forward_time_ms = decode_time_sec / num_forwards * 1000.",
            "num_forwards = total_output_tokens / (mean_tokens_per_fwd / mean_tokens_per_fwd_per_seq).",
            "total_tokens uses mean_tokens_per_fwd from the CSV.",
            "Batch size is intentionally excluded from this model.",
            "Each region slope is constrained to stay positive.",
            f"A smooth continuous piecewise-linear model is used with fixed knots at {int(mid_split_threshold)} and {int(upper_split_threshold)} total tokens.",
            f"A transition half width of {transition_half_width:g} tokens is used to blend neighboring regions.",
        ],
    }
    return _write_json(Path(output_path), payload)


def build_scheduler_estimator_artifacts(
    unmask_output_path: str | Path = DEFAULT_UNMASK_ARTIFACT_PATH,
    forward_time_output_path: str | Path = DEFAULT_FORWARD_TIME_ARTIFACT_PATH,
    csv_path: str | Path = DEFAULT_DECODING_TIME_CSV_PATH,
) -> tuple[dict, dict]:
    """Stage 1: build both scheduler estimator artifacts."""
    unmask_payload = build_unmask_estimator_artifact(unmask_output_path)
    forward_payload = build_forward_time_estimator_artifact(csv_path, forward_time_output_path)
    return unmask_payload, forward_payload


@dataclass
class InterpolatingUnmaskEstimator:
    """Stage 2/3: load chunk datapoints and interpolate cheaply at runtime."""

    points: list[tuple[int, float]]

    def __post_init__(self) -> None:
        self._x = np.array([point[0] for point in self.points], dtype=float)
        self._y = np.array([point[1] for point in self.points], dtype=float)
        self._lookup_min_chunk = int(self.points[0][0]) if self.points else 0
        self._lookup_max_chunk = int(self.points[-1][0]) if self.points else -1
        self._has_dense_lookup = bool(self.points) and all(
            point[0] == self._lookup_min_chunk + idx
            for idx, point in enumerate(self.points)
        )
        self._lookup_values = self._y if self._has_dense_lookup else None

    @classmethod
    def from_json(cls, path: str | Path) -> "InterpolatingUnmaskEstimator":
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
        raw_points = payload.get("values") or payload.get("points") or []
        points = sorted(
            (int(point["chunk_size"]), float(point["expected_unmask"]))
            for point in raw_points
        )
        if not points:
            raise ValueError(f"No interpolation points found in {path}")
        return cls(points=points)

    def __call__(self, chunk_size: float | np.ndarray) -> float | np.ndarray:
        if not self.points:
            return float(chunk_size) if np.isscalar(chunk_size) else np.asarray(chunk_size, dtype=float)
        if self._has_dense_lookup:
            if np.isscalar(chunk_size):
                chunk_idx = int(float(chunk_size))
                if float(chunk_size).is_integer():
                    chunk_idx = min(self._lookup_max_chunk, max(self._lookup_min_chunk, chunk_idx))
                    return float(self._lookup_values[chunk_idx - self._lookup_min_chunk])
            else:
                chunk_array = np.asarray(chunk_size)
                if np.issubdtype(chunk_array.dtype, np.integer):
                    clipped = np.clip(chunk_array, self._lookup_min_chunk, self._lookup_max_chunk)
                    return self._lookup_values[clipped - self._lookup_min_chunk]
        x = np.asarray(chunk_size, dtype=float)
        y = np.interp(x, self._x, self._y, left=self._y[0], right=self._y[-1])
        return float(y) if np.isscalar(chunk_size) else y


@dataclass
class LinearForwardTimeEstimator:
    """Stage 2/3: lightweight smooth positive piecewise-linear model."""

    tiny_to_small_threshold: float
    small_to_large_threshold: float
    transition_half_width: float
    low_intercept: float
    low_slope: float
    middle_slope: float
    high_slope: float

    def __post_init__(self) -> None:
        self._mid_anchor_y = self.low_intercept + self.low_slope * self.tiny_to_small_threshold
        self._high_anchor_y = self._mid_anchor_y + self.middle_slope * (
            self.small_to_large_threshold - self.tiny_to_small_threshold
        )
        self._middle_intercept = self._mid_anchor_y - self.middle_slope * self.tiny_to_small_threshold
        self._high_intercept = self._high_anchor_y - self.high_slope * self.small_to_large_threshold
        self._first_left = self.tiny_to_small_threshold - self.transition_half_width
        self._first_right = self.tiny_to_small_threshold + self.transition_half_width
        self._second_left = self.small_to_large_threshold - self.transition_half_width
        self._second_right = self.small_to_large_threshold + self.transition_half_width
        self._first_width_inv = 1.0 / max(1e-9, self._first_right - self._first_left)
        self._second_width_inv = 1.0 / max(1e-9, self._second_right - self._second_left)

    @classmethod
    def from_json(cls, path: str | Path) -> "LinearForwardTimeEstimator":
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
        thresholds = payload.get("thresholds", {})
        tiny_to_small_threshold = thresholds.get("tiny_to_small")
        small_to_large_threshold = thresholds.get("small_to_large")
        transition_half_width = payload.get("transition_half_width", 0.0)
        coeffs = payload.get("coefficients", [])
        if tiny_to_small_threshold is None or small_to_large_threshold is None:
            raise ValueError(f"Expected thresholds in {path}")
        if len(coeffs) != 4:
            raise ValueError(f"Expected 4 coefficients in {path}, got {len(coeffs)}")
        return cls(
            tiny_to_small_threshold=float(tiny_to_small_threshold),
            small_to_large_threshold=float(small_to_large_threshold),
            transition_half_width=float(transition_half_width),
            low_intercept=float(coeffs[0]),
            low_slope=float(coeffs[1]),
            middle_slope=float(coeffs[2]),
            high_slope=float(coeffs[3]),
        )

    def __call__(
        self,
        total_tokens: float | np.ndarray,
        batch_size: float | np.ndarray,
    ) -> float | np.ndarray:
        total_tokens_arr = np.asarray(total_tokens, dtype=float)
        del batch_size  # The runtime signature is preserved, but the model is token-only.
        low_value = self.low_intercept + self.low_slope * total_tokens_arr
        middle_value = self._middle_intercept + self.middle_slope * total_tokens_arr
        high_value = self._high_intercept + self.high_slope * total_tokens_arr

        transition_half_width = self.transition_half_width
        if transition_half_width <= 0:
            pred = np.where(
                total_tokens_arr <= self.tiny_to_small_threshold,
                low_value,
                np.where(
                    total_tokens_arr <= self.small_to_large_threshold,
                    middle_value,
                    high_value,
                ),
            )
            pred = np.maximum(1e-9, pred)
            return float(pred) if np.isscalar(total_tokens) else pred

        first_alpha = (total_tokens_arr - self._first_left) * self._first_width_inv
        second_alpha = (total_tokens_arr - self._second_left) * self._second_width_inv
        pred = np.where(
            total_tokens_arr <= self._first_left,
            low_value,
            np.where(
                total_tokens_arr < self._first_right,
                _blend_linear(low_value, middle_value, first_alpha),
                np.where(
                    total_tokens_arr <= self._second_left,
                    middle_value,
                    np.where(
                        total_tokens_arr < self._second_right,
                        _blend_linear(middle_value, high_value, second_alpha),
                        high_value,
                    ),
                ),
            ),
        )
        pred = np.maximum(1e-9, pred)
        return float(pred) if np.isscalar(total_tokens) else pred


if __name__ == "__main__":
    build_scheduler_estimator_artifacts()
