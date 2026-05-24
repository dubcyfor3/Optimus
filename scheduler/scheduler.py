#!/usr/bin/env python3
"""Chunked decode scheduler driven by estimators."""

import re
from pathlib import Path

import numpy as np

from scheduler.estimators import (
    DEFAULT_FORWARD_TIME_ARTIFACT_PATH,
    DEFAULT_UNMASK_ARTIFACT_PATH,
    InterpolatingUnmaskEstimator,
    LinearForwardTimeEstimator,
)

ESTIMATOR_CONFIG_DIR = Path(__file__).resolve().parent / 'estimator_configs'


def _ordered_unique_non_null(*values: str | None) -> tuple[str, ...]:
    ordered: list[str] = []
    seen: set[str] = set()
    for value in values:
        if value is None or value in seen:
            continue
        seen.add(value)
        ordered.append(value)
    return tuple(ordered)


def _normalize_dataset_key(raw_dataset: str | None) -> str | None:
    if not raw_dataset:
        return None
    dataset = raw_dataset.lower()
    if 'sharegpt' in dataset or 'vicuna_unfiltered' in dataset:
        return 'sharegpt'
    if 'lmsys' in dataset:
        return 'lmsys'
    if 'longbench' in dataset:
        return 'longbench'
    return None


def _normalize_model_keys(raw_model: str | None) -> tuple[str, ...]:
    if not raw_model:
        return ()
    model = raw_model.lower()
    specific_key = None
    family_key = None
    if 'sdar' in model:
        family_key = 'sdar'
        if '30b' in model or 'a3b' in model:
            specific_key = 'sdar_30b'
        elif '8b' in model:
            specific_key = 'sdar_8b'
    elif 'llada' in model:
        family_key = 'llada'
        if 'flash' in model:
            specific_key = 'llada_flash'
        elif 'mini' in model:
            specific_key = 'llada_mini'
    elif 'qwen' in model:
        family_key = 'qwen'
    return _ordered_unique_non_null(specific_key, family_key)


def _extract_scenario_label(scenario_name: str | None) -> str | None:
    if not scenario_name:
        return None
    scenario_name = str(scenario_name).strip()
    if not scenario_name:
        return None
    return Path(scenario_name).name


def _extract_scheduling_version_from_label(scenario_label: str | None) -> str | None:
    if not scenario_label:
        return None
    version_match = re.search(r'\.sched_(v[0-9A-Za-z_-]+)$', scenario_label)
    if version_match is None:
        return None
    return version_match.group(1).lower()


def _extract_tp_from_label(scenario_label: str | None) -> int | None:
    if not scenario_label:
        return None
    tp_match = re.search(r'(?:^|\.)tp_(\d+)(?:\.|$)', scenario_label)
    if tp_match is None:
        return None
    tp_value = int(tp_match.group(1))
    return tp_value if tp_value > 0 else None


def _extract_scheduling_version_from_scenario(scenario_name: str | None) -> str | None:
    return _extract_scheduling_version_from_label(_extract_scenario_label(scenario_name))


def _extract_tp_from_scenario(scenario_name: str | None) -> int | None:
    return _extract_tp_from_label(_extract_scenario_label(scenario_name))


def _extract_model_dataset_from_scenario(
    scenario_name: str | None,
) -> tuple[tuple[str, ...], str | None]:
    scenario_label = _extract_scenario_label(scenario_name)
    if not scenario_label:
        return (), None

    dataset_match = re.search(r'dataset_(.+?)\.model_', scenario_label)
    model_match = re.search(
        r'model_(.+?)(?:\.(?:tp|chunk|sched|rate|concurrency)_|$)',
        scenario_label,
    )

    dataset_key = _normalize_dataset_key(dataset_match.group(1) if dataset_match else None)
    model_keys = _normalize_model_keys(model_match.group(1) if model_match else None)
    return model_keys, dataset_key


def _resolve_existing_artifact_path(*candidate_paths: Path) -> str | None:
    for candidate_path in candidate_paths:
        if candidate_path.exists():
            return str(candidate_path)
    return None


def _resolve_forward_artifact_path(
    model_keys: tuple[str, ...],
    tp: int | None,
    fallback_path: str,
) -> str:
    if not model_keys:
        return fallback_path
    resolved_tp = 1 if tp is None else tp
    candidate_paths = []
    for model_key in model_keys:
        candidate_paths.append(ESTIMATOR_CONFIG_DIR / f'fwd_{model_key}_tp{resolved_tp}.json')
        candidate_paths.append(ESTIMATOR_CONFIG_DIR / f'fwd_{model_key}.json')
    resolved_path = _resolve_existing_artifact_path(
        *candidate_paths,
    )
    return resolved_path or fallback_path


def _resolve_unmask_artifact_path(
    model_keys: tuple[str, ...],
    dataset_key: str | None,
    scheduling_version: str | None,
    fallback_path: str,
) -> str:
    if not model_keys or dataset_key is None:
        return fallback_path

    candidate_paths = []
    for model_key in model_keys:
        if scheduling_version is not None:
            candidate_paths.append(
                ESTIMATOR_CONFIG_DIR / f'unmask_{model_key}_{dataset_key}_{scheduling_version}.json'
            )
        candidate_paths.append(ESTIMATOR_CONFIG_DIR / f'unmask_{model_key}_{dataset_key}.json')

    resolved_path = _resolve_existing_artifact_path(*candidate_paths)
    return resolved_path or fallback_path


def _resolve_estimator_artifact_paths(
    scenario_name: str | None,
    *,
    unmask_artifact_path: str,
    forward_time_artifact_path: str,
) -> tuple[str, str]:
    model_keys, dataset_key = _extract_model_dataset_from_scenario(scenario_name)
    scheduling_version = _extract_scheduling_version_from_scenario(scenario_name)
    tp = _extract_tp_from_scenario(scenario_name)

    resolved_fwd_path = _resolve_forward_artifact_path(
        model_keys,
        tp,
        forward_time_artifact_path,
    )
    resolved_unmask_path = _resolve_unmask_artifact_path(
        model_keys,
        dataset_key,
        scheduling_version,
        unmask_artifact_path,
    )
    return resolved_fwd_path, resolved_unmask_path


class ChunkedDecodeScheduler:
    """Choose a batch-wide chunk size for each decode forward."""

    def __init__(
        self,
        fwd_estimator: LinearForwardTimeEstimator,
        unmask_estimator: InterpolatingUnmaskEstimator,
        min_chunk_size: int = 1,
        max_chunk_size: int = 32,
        *,
        use_fix_scheduling: bool = False,
        fix_chunk_size: int = 32,
    ):
        self._min_chunk_size = int(min_chunk_size)
        self._max_chunk_size = int(max_chunk_size)
        self._use_fix_scheduling = use_fix_scheduling
        self._fix_chunk_size = int(fix_chunk_size)
        self._chunk_sizes = np.arange(self._min_chunk_size, self._max_chunk_size + 1, dtype=np.int32)
        self._fwd_estimator = fwd_estimator
        self._unmask_estimator = unmask_estimator

    def _clamp_chunk_size(self, chunk_size: int) -> int:
        return max(self._min_chunk_size, min(self._max_chunk_size, int(chunk_size)))

    def schedule(
        self,
        batch_size: int,
    ) -> int:
        """Return a single chunk size for the whole decode batch."""
        if batch_size <= 0:
            return self._max_chunk_size

        # Fix scheduling: always use the configured chunk size.
        if self._use_fix_scheduling:
            return self._clamp_chunk_size(self._fix_chunk_size)

        best_chunk_size = self._max_chunk_size
        batch_size_f = float(batch_size)

        chunk_sizes = self._chunk_sizes
        total_tokens = batch_size_f * chunk_sizes
        forward_time_ms = self._fwd_estimator(total_tokens, batch_size_f)
        total_unmask = batch_size_f * self._unmask_estimator(chunk_sizes)

        valid_mask = forward_time_ms > 0
        if np.any(valid_mask):
            throughput = np.full_like(forward_time_ms, float("-inf"), dtype=float)
            throughput[valid_mask] = total_unmask[valid_mask] / forward_time_ms[valid_mask]
            best_chunk_size = int(chunk_sizes[int(np.argmax(throughput))])

        return self._clamp_chunk_size(best_chunk_size)


def build_chunked_decode_scheduler(
    *,
    use_fix_scheduling: bool = False,
    fix_mask_per_seq: int = 32,
    unmask_artifact_path: str = str(DEFAULT_UNMASK_ARTIFACT_PATH),
    forward_time_artifact_path: str = str(DEFAULT_FORWARD_TIME_ARTIFACT_PATH),
    scenario_name: str | None = None,
) -> ChunkedDecodeScheduler | None:
    """Build a long-lived batch-wide chunk-size scheduler."""
    try:
        forward_time_artifact_path, unmask_artifact_path = _resolve_estimator_artifact_paths(
            scenario_name,
            unmask_artifact_path=unmask_artifact_path,
            forward_time_artifact_path=forward_time_artifact_path,
        )
        fwd_estimator = LinearForwardTimeEstimator.from_json(forward_time_artifact_path)
        unmask_estimator = InterpolatingUnmaskEstimator.from_json(unmask_artifact_path)
        scheduler = ChunkedDecodeScheduler(
            fwd_estimator,
            unmask_estimator,
            use_fix_scheduling=use_fix_scheduling,
            fix_chunk_size=fix_mask_per_seq,
        )
        print(
            '[scheduler] Created chunked decode scheduler '
            f'(forward_time_artifact_path={forward_time_artifact_path}, '
            f'unmask_artifact_path={unmask_artifact_path})'
        )
        return scheduler
    except Exception:
        return None
