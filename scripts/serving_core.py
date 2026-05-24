import asyncio
import csv
import json
import os
import time
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, AsyncGenerator, Dict, List, Optional

import numpy as np
from transformers import PreTrainedTokenizerBase


@dataclass
class RequestFuncOutput:
    generated_text: str = ''
    success: bool = False
    latency: float = 0.0
    ttft: float = 0.0
    itl: List[float] = field(default_factory=list)
    prompt_len: int = 0
    output_len: int = 0
    error: str = ''
    started_at: float = 0.0
    first_token_at: Optional[float] = None
    completed_at: Optional[float] = None
    stream_event_timestamps: List[float] = field(default_factory=list)
    stream_event_texts: List[str] = field(default_factory=list)
    returned_token_ids: List[int] = field(default_factory=list)
    returned_token_id_chunk_counts: List[int] = field(default_factory=list)
    returned_token_id_timestamps: List[float] = field(default_factory=list)
    cancelled: bool = False
    finish_reason: Optional[str] = None


@dataclass
class BenchmarkMetrics:
    completed: int
    total_input: int
    total_input_text: int
    total_input_vision: int
    total_output: int
    total_output_retokenized: int
    request_throughput: float
    input_throughput: float
    output_throughput: float
    output_throughput_retokenized: float
    mean_ttft_ms: float
    median_ttft_ms: float
    std_ttft_ms: float
    p90_ttft_ms: float
    p95_ttft_ms: float
    p99_ttft_ms: float
    mean_tpot_ms: float
    median_tpot_ms: float
    std_tpot_ms: float
    p90_tpot_ms: float
    p95_tpot_ms: float
    p99_tpot_ms: float
    tpot_slo_attainment_100ms_pct: float
    tpot_slo_attainment_150ms_pct: float
    tpot_slo_attainment_200ms_pct: float
    mean_itl_ms: float
    median_itl_ms: float
    std_itl_ms: float
    p90_itl_ms: float
    p95_itl_ms: float
    p99_itl_ms: float
    mean_e2e_latency_ms: float
    median_e2e_latency_ms: float
    p99_e2e_latency_ms: float


@dataclass
class CutoffSummary:
    enabled: bool = False
    target_completed_requests: Optional[int] = None
    cutoff_timestamp: Optional[float] = None
    cutoff_duration: Optional[float] = None
    first_sent_requests: int = 0
    first_sent_input_tokens: int = 0
    first_sent_expected_output_tokens: int = 0
    requests_started: int = 0
    actual_request_rate: Optional[float] = None
    completed_requests_at_cutoff: int = 0
    requests_started_before_cutoff: int = 0
    requests_completed_before_cutoff: int = 0
    requests_with_ttft_before_cutoff: int = 0
    cancelled_inflight_requests: int = 0
    total_wall_time: Optional[float] = None


@dataclass
class DatasetRow:
    prompt: str
    prompt_len: int
    output_len: int
    text_prompt_len: Optional[int] = None
    vision_prompt_len: Optional[int] = None
    image_data: Optional[List[str]] = None

    def __post_init__(self):
        if self.text_prompt_len is None:
            self.text_prompt_len = self.prompt_len
        if self.vision_prompt_len is None:
            self.vision_prompt_len = 0


SERVING_CSV_FIELD_NAMES = [
    'backend',
    'mode',
    'benchmark_type',
    'baseline',
    'chunked_decode',
    'chunk_size',
    'use_scheduler',
    'bs',
    'max_new_tokens',
    'fixed_output_len',
    'num_prompts',
    'chat_template',
    'repeat_block_detect',
    'repeat_block_window',
    'repeat_block_threshold',
    'mean_tokens_per_fwd',
    'mean_tokens_per_fwd_per_seq',
    'mean_unmasked_per_fwd',
    'mean_unmasked_per_fwd_per_seq',
    'request_rate',
    'actual_request_rate',
    'dataset_name',
    'model',
    'requests_started',
    'target_completed_requests',
    'first_sent_requests',
    'first_sent_input_tokens',
    'first_sent_expected_output_tokens',
    'completed_requests_at_cutoff',
    'requests_started_before_cutoff',
    'requests_with_ttft_before_cutoff',
    'requests_completed_before_cutoff',
    'cancelled_inflight_requests',
    'cutoff_duration',
    'wall_duration',
    'completed',
    'total_input_tokens',
    'total_output_tokens',
    'duration',
    'request_throughput',
    'input_throughput',
    'output_throughput',
    'mean_e2e_latency_ms',
    'median_e2e_latency_ms',
    'p99_e2e_latency_ms',
    'mean_ttft_ms',
    'median_ttft_ms',
    'p90_ttft_ms',
    'p95_ttft_ms',
    'p99_ttft_ms',
    'mean_tpot_ms',
    'median_tpot_ms',
    'p90_tpot_ms',
    'p95_tpot_ms',
    'p99_tpot_ms',
    'tpot_slo_attainment_100ms_pct',
    'tpot_slo_attainment_150ms_pct',
    'tpot_slo_attainment_200ms_pct',
    'mean_itl_ms',
    'median_itl_ms',
    'p90_itl_ms',
    'p95_itl_ms',
    'p99_itl_ms',
]


async def get_request(
    input_requests,
    request_rate: float,
    seed: int,
    benchmark_start_time: float,
) -> AsyncGenerator[Any, None]:
    input_requests = iter(input_requests)
    if request_rate == float('inf'):
        for request in input_requests:
            yield request
        return

    rng = np.random.default_rng(seed)
    next_send_offset = 0.0

    for request in input_requests:
        target_time = benchmark_start_time + next_send_offset
        sleep_time = target_time - time.perf_counter()
        if sleep_time > 0:
            await asyncio.sleep(sleep_time)
        yield request
        next_send_offset += float(rng.exponential(1.0) / request_rate)


def _observed_returned_token_count(output: RequestFuncOutput, cutoff_timestamp: Optional[float]) -> int:
    if cutoff_timestamp is None:
        if output.output_len > 0:
            return output.output_len
        if output.returned_token_ids:
            return len(output.returned_token_ids)
        return 0

    observed_count = 0
    for chunk_count, receive_timestamp in zip(output.returned_token_id_chunk_counts, output.returned_token_id_timestamps):
        if receive_timestamp <= cutoff_timestamp:
            observed_count += chunk_count
    return observed_count


def _compute_metrics_from_lists(total_input: int,
                                total_input_text: int,
                                total_input_vision: int,
                                total_output: int,
                                total_output_retokenized: int,
                                completed: int,
                                ttfts: List[float],
                                tpots: List[float],
                                itls: List[float],
                                e2e_latencies: List[float],
                                dur_s: float) -> BenchmarkMetrics:
    zero_array = np.array([0.0], dtype=np.float64)
    ttft_arr = np.array(ttfts, dtype=np.float64) if ttfts else zero_array
    tpot_arr = np.array(tpots, dtype=np.float64) if tpots else zero_array
    itl_arr = np.array(itls, dtype=np.float64) if itls else zero_array
    e2e_arr = np.array(e2e_latencies, dtype=np.float64) if e2e_latencies else zero_array
    safe_dur = max(dur_s, 1e-12)
    if tpots:
        tpot_slo_attainment_100ms_pct = float(np.mean(tpot_arr <= 0.100) * 100.0)
        tpot_slo_attainment_150ms_pct = float(np.mean(tpot_arr <= 0.150) * 100.0)
        tpot_slo_attainment_200ms_pct = float(np.mean(tpot_arr <= 0.200) * 100.0)
    else:
        tpot_slo_attainment_100ms_pct = 0.0
        tpot_slo_attainment_150ms_pct = 0.0
        tpot_slo_attainment_200ms_pct = 0.0
    return BenchmarkMetrics(
        completed=completed,
        total_input=total_input,
        total_input_text=total_input_text,
        total_input_vision=total_input_vision,
        total_output=total_output,
        total_output_retokenized=total_output_retokenized,
        request_throughput=completed / safe_dur,
        input_throughput=total_input / safe_dur,
        output_throughput=total_output / safe_dur,
        output_throughput_retokenized=total_output_retokenized / safe_dur,
        mean_ttft_ms=float(np.mean(ttft_arr) * 1000),
        median_ttft_ms=float(np.median(ttft_arr) * 1000),
        std_ttft_ms=float(np.std(ttft_arr) * 1000),
        p90_ttft_ms=float(np.percentile(ttft_arr, 90) * 1000),
        p95_ttft_ms=float(np.percentile(ttft_arr, 95) * 1000),
        p99_ttft_ms=float(np.percentile(ttft_arr, 99) * 1000),
        mean_tpot_ms=float(np.mean(tpot_arr) * 1000),
        median_tpot_ms=float(np.median(tpot_arr) * 1000),
        std_tpot_ms=float(np.std(tpot_arr) * 1000),
        p90_tpot_ms=float(np.percentile(tpot_arr, 90) * 1000),
        p95_tpot_ms=float(np.percentile(tpot_arr, 95) * 1000),
        p99_tpot_ms=float(np.percentile(tpot_arr, 99) * 1000),
        tpot_slo_attainment_100ms_pct=tpot_slo_attainment_100ms_pct,
        tpot_slo_attainment_150ms_pct=tpot_slo_attainment_150ms_pct,
        tpot_slo_attainment_200ms_pct=tpot_slo_attainment_200ms_pct,
        mean_itl_ms=float(np.mean(itl_arr) * 1000),
        median_itl_ms=float(np.median(itl_arr) * 1000),
        std_itl_ms=float(np.std(itl_arr) * 1000),
        p90_itl_ms=float(np.percentile(itl_arr, 90) * 1000),
        p95_itl_ms=float(np.percentile(itl_arr, 95) * 1000),
        p99_itl_ms=float(np.percentile(itl_arr, 99) * 1000),
        mean_e2e_latency_ms=float(np.mean(e2e_arr) * 1000),
        median_e2e_latency_ms=float(np.median(e2e_arr) * 1000),
        p99_e2e_latency_ms=float(np.percentile(e2e_arr, 99) * 1000),
    )


def observed_request_stats(output: RequestFuncOutput,
                           input_request: DatasetRow,
                           tokenizer: PreTrainedTokenizerBase,
                           cutoff_timestamp: Optional[float]) -> Dict[str, Any]:
    observed_returned_token_count = _observed_returned_token_count(output, cutoff_timestamp)

    if cutoff_timestamp is None:
        retokenized_output_len = len(tokenizer.encode(output.generated_text, add_special_tokens=False))
        output_len = observed_returned_token_count if observed_returned_token_count > 0 else retokenized_output_len
        return {
            'started_before_cutoff': True,
            'completed_before_cutoff': output.success,
            'has_ttft_before_cutoff': output.ttft > 0,
            'ttft': output.ttft if output.ttft > 0 else None,
            'tpot': ((output.latency - output.ttft) / (output_len - 1)) if output.success and output_len > 1 else None,
            'itls': list(output.itl),
            'e2e_latency': output.latency if output.success else None,
            'input_tokens': input_request.prompt_len if output.success else 0,
            'input_text_tokens': input_request.text_prompt_len if output.success else 0,
            'input_vision_tokens': input_request.vision_prompt_len if output.success else 0,
            'output_tokens': output_len if output.success else 0,
            'output_tokens_retokenized': retokenized_output_len if output.success else 0,
            'returned_output_len': output_len if output.success else 0,
        }

    started_before_cutoff = output.started_at > 0 and output.started_at <= cutoff_timestamp
    event_pairs = [(ts, text) for ts, text in zip(output.stream_event_timestamps, output.stream_event_texts)
                   if ts <= cutoff_timestamp]
    observed_text = ''.join(text for _, text in event_pairs)
    observed_retokenized_output_len = len(tokenizer.encode(observed_text, add_special_tokens=False))
    observed_event_times = [ts for ts, _ in event_pairs]
    ttft = (observed_event_times[0] - output.started_at) if observed_event_times else None
    observed_itls = [
        observed_event_times[idx] - observed_event_times[idx - 1]
        for idx in range(1, len(observed_event_times))
    ]
    tpot = None
    if observed_event_times:
        effective_output_len = observed_returned_token_count if observed_returned_token_count > 0 else observed_retokenized_output_len
        if effective_output_len > 1:
            tpot = (observed_event_times[-1] - observed_event_times[0]) / (effective_output_len - 1)
    completed_before_cutoff = bool(output.success and output.completed_at is not None and output.completed_at <= cutoff_timestamp)
    e2e_latency = (output.completed_at - output.started_at) if completed_before_cutoff and output.completed_at is not None else None
    return {
        'started_before_cutoff': started_before_cutoff,
        'completed_before_cutoff': completed_before_cutoff,
        'has_ttft_before_cutoff': bool(observed_event_times),
        'ttft': ttft,
        'tpot': tpot,
        'itls': observed_itls,
        'e2e_latency': e2e_latency,
        'input_tokens': input_request.prompt_len if started_before_cutoff else 0,
        'input_text_tokens': input_request.text_prompt_len if started_before_cutoff else 0,
        'input_vision_tokens': input_request.vision_prompt_len if started_before_cutoff else 0,
        'output_tokens': observed_returned_token_count,
        'output_tokens_retokenized': observed_retokenized_output_len,
        'returned_output_len': observed_returned_token_count,
    }


def calculate_metrics(
    input_requests: List[DatasetRow],
    outputs: List[RequestFuncOutput],
    dur_s: float,
    tokenizer: PreTrainedTokenizerBase,
    cutoff_timestamp: Optional[float] = None,
) -> tuple[BenchmarkMetrics, List[int], List[Dict[str, Any]]]:
    output_lens: List[int] = []
    total_input = 0
    total_input_text = 0
    total_input_vision = 0
    total_output = 0
    total_output_retokenized = 0
    completed = 0
    itls: List[float] = []
    tpots: List[float] = []
    ttfts: List[float] = []
    e2e_latencies: List[float] = []
    request_source_stats: List[Dict[str, Any]] = []

    for i, output in enumerate(outputs):
        observed_stats = observed_request_stats(
            output=output,
            input_request=input_requests[i],
            tokenizer=tokenizer,
            cutoff_timestamp=cutoff_timestamp,
        )
        request_source_stats.append({
            'request_index': i,
            'success': output.success,
            'cancelled': output.cancelled,
            'error': output.error,
            'finish_reason': output.finish_reason,
            'started_at': output.started_at,
            'first_token_at': output.first_token_at,
            'completed_at': output.completed_at,
            **observed_stats,
        })
        output_lens.append(observed_stats['returned_output_len'])
        total_input += observed_stats['input_tokens']
        total_input_text += observed_stats['input_text_tokens']
        total_input_vision += observed_stats['input_vision_tokens']
        total_output += observed_stats['output_tokens']
        total_output_retokenized += observed_stats['output_tokens_retokenized']
        if observed_stats['tpot'] is not None:
            tpots.append(observed_stats['tpot'])
        itls += observed_stats['itls']
        if observed_stats['ttft'] is not None:
            ttfts.append(observed_stats['ttft'])
        if observed_stats['e2e_latency'] is not None:
            e2e_latencies.append(observed_stats['e2e_latency'])
            completed += 1

    if completed == 0:
        warnings.warn(
            'All requests failed. This is likely due to a misconfiguration on the benchmark arguments.',
            stacklevel=2,
        )
    metrics = _compute_metrics_from_lists(
        total_input=total_input,
        total_input_text=total_input_text,
        total_input_vision=total_input_vision,
        total_output=total_output,
        total_output_retokenized=total_output_retokenized,
        completed=completed,
        ttfts=ttfts,
        tpots=tpots,
        itls=itls,
        e2e_latencies=e2e_latencies,
        dur_s=dur_s,
    )
    return metrics, output_lens, request_source_stats


def build_cutoff_summary(input_requests: List[DatasetRow],
                         outputs: List[RequestFuncOutput],
                         tokenizer: PreTrainedTokenizerBase,
                         benchmark_start_time: float,
                         benchmark_end_time: float,
                         target_completed_requests: Optional[int],
                         cutoff_timestamp: Optional[float],
                         cancelled_inflight_requests: int) -> CutoffSummary:
    summary = CutoffSummary(
        enabled=cutoff_timestamp is not None,
        target_completed_requests=target_completed_requests,
        cutoff_timestamp=cutoff_timestamp,
        cutoff_duration=(cutoff_timestamp - benchmark_start_time) if cutoff_timestamp is not None else None,
        cancelled_inflight_requests=cancelled_inflight_requests,
        total_wall_time=benchmark_end_time - benchmark_start_time,
    )
    if target_completed_requests is not None:
        first_sent_requests = min(target_completed_requests, len(input_requests))
        first_sent_slice = input_requests[:first_sent_requests]
        summary.first_sent_requests = first_sent_requests
        summary.first_sent_input_tokens = sum(req.prompt_len for req in first_sent_slice)
        summary.first_sent_expected_output_tokens = sum(req.output_len for req in first_sent_slice)
    summary.requests_started = sum(1 for output in outputs if output.started_at > 0)
    effective_duration = summary.cutoff_duration if cutoff_timestamp is not None else summary.total_wall_time
    if effective_duration and effective_duration > 0:
        summary.actual_request_rate = summary.requests_started / effective_duration

    for input_request, output in zip(input_requests, outputs):
        observed_stats = observed_request_stats(
            output=output,
            input_request=input_request,
            tokenizer=tokenizer,
            cutoff_timestamp=cutoff_timestamp,
        )
        if cutoff_timestamp is not None and observed_stats['started_before_cutoff']:
            summary.requests_started_before_cutoff += 1
        if observed_stats['has_ttft_before_cutoff']:
            summary.requests_with_ttft_before_cutoff += 1
        if observed_stats['completed_before_cutoff']:
            summary.requests_completed_before_cutoff += 1

    if cutoff_timestamp is not None:
        summary.completed_requests_at_cutoff = summary.requests_completed_before_cutoff
        if effective_duration and effective_duration > 0:
            summary.actual_request_rate = summary.requests_started_before_cutoff / effective_duration
    return summary


def mode_csv_values(mode: str, chunk_size: int = 0, use_scheduler: bool = False) -> Dict[str, Any]:
    if mode == 'chunked_decode':
        return {
            'baseline': 'false',
            'chunked_decode': 'true',
            'chunk_size': chunk_size,
            'use_scheduler': str(use_scheduler).lower(),
        }
    if mode == 'dllm_baseline':
        return {
            'baseline': 'true',
            'chunked_decode': 'false',
            'chunk_size': 0,
            'use_scheduler': 'false',
        }
    return {
        'baseline': '-',
        'chunked_decode': 'false',
        'chunk_size': '',
        'use_scheduler': 'false',
    }


def build_serving_result_row(*,
                             backend: str,
                             mode: str,
                             dataset_name: str,
                             model_id: str,
                             chat_template_name: str,
                             sampled_num_prompts: int,
                             request_rate: float,
                             concurrency: Optional[int],
                             fixed_output_len: Optional[int],
                             metrics: BenchmarkMetrics,
                             benchmark_duration: float,
                             cutoff_summary: Optional[CutoffSummary] = None,
                             chunk_size: int = 0,
                             use_scheduler: bool = False,
                             repeat_block_detect: bool = False,
                             repeat_block_window: Optional[int] = None,
                             repeat_block_threshold: Optional[int] = None,
                             mean_tokens_per_fwd: Optional[float] = None,
                             mean_tokens_per_fwd_per_seq: Optional[float] = None,
                             mean_unmasked_per_fwd: Optional[float] = None,
                             mean_unmasked_per_fwd_per_seq: Optional[float] = None) -> Optional[Dict[str, Any]]:
    if metrics.completed <= 0 or not np.isfinite(metrics.output_throughput):
        return None
    cutoff_summary = cutoff_summary or CutoffSummary()
    row = {
        'backend': backend,
        'mode': mode,
        'benchmark_type': 'serving_closed_loop' if concurrency else 'serving_open_loop',
        'bs': concurrency if concurrency is not None else '',
        'max_new_tokens': fixed_output_len if fixed_output_len is not None else '',
        'fixed_output_len': fixed_output_len if fixed_output_len is not None else '',
        'num_prompts': sampled_num_prompts,
        'chat_template': chat_template_name,
        'repeat_block_detect': str(repeat_block_detect).lower(),
        'repeat_block_window': repeat_block_window if repeat_block_window is not None else '-',
        'repeat_block_threshold': repeat_block_threshold if repeat_block_threshold is not None else '-',
        'mean_tokens_per_fwd': mean_tokens_per_fwd if mean_tokens_per_fwd is not None else '',
        'mean_tokens_per_fwd_per_seq': mean_tokens_per_fwd_per_seq if mean_tokens_per_fwd_per_seq is not None else '',
        'mean_unmasked_per_fwd': mean_unmasked_per_fwd if mean_unmasked_per_fwd is not None else '',
        'mean_unmasked_per_fwd_per_seq': mean_unmasked_per_fwd_per_seq if mean_unmasked_per_fwd_per_seq is not None else '',
        'request_rate': request_rate if np.isfinite(request_rate) else 'inf',
        'actual_request_rate': cutoff_summary.actual_request_rate if cutoff_summary.actual_request_rate is not None else '',
        'dataset_name': dataset_name,
        'model': model_id,
        'requests_started': cutoff_summary.requests_started or '',
        'target_completed_requests': cutoff_summary.target_completed_requests or '',
        'first_sent_requests': cutoff_summary.first_sent_requests or '',
        'first_sent_input_tokens': cutoff_summary.first_sent_input_tokens or '',
        'first_sent_expected_output_tokens': cutoff_summary.first_sent_expected_output_tokens or '',
        'completed_requests_at_cutoff': cutoff_summary.completed_requests_at_cutoff or '',
        'requests_started_before_cutoff': cutoff_summary.requests_started_before_cutoff or '',
        'requests_with_ttft_before_cutoff': cutoff_summary.requests_with_ttft_before_cutoff or '',
        'requests_completed_before_cutoff': cutoff_summary.requests_completed_before_cutoff or '',
        'cancelled_inflight_requests': cutoff_summary.cancelled_inflight_requests or '',
        'cutoff_duration': cutoff_summary.cutoff_duration if cutoff_summary.cutoff_duration is not None else '',
        'wall_duration': cutoff_summary.total_wall_time if cutoff_summary.total_wall_time is not None else benchmark_duration,
        'completed': metrics.completed,
        'total_input_tokens': metrics.total_input,
        'total_output_tokens': metrics.total_output,
        'duration': benchmark_duration,
        'request_throughput': metrics.request_throughput,
        'input_throughput': metrics.input_throughput,
        'output_throughput': metrics.output_throughput,
        'mean_e2e_latency_ms': metrics.mean_e2e_latency_ms,
        'median_e2e_latency_ms': metrics.median_e2e_latency_ms,
        'p99_e2e_latency_ms': metrics.p99_e2e_latency_ms,
        'mean_ttft_ms': metrics.mean_ttft_ms,
        'median_ttft_ms': metrics.median_ttft_ms,
        'p90_ttft_ms': metrics.p90_ttft_ms,
        'p95_ttft_ms': metrics.p95_ttft_ms,
        'p99_ttft_ms': metrics.p99_ttft_ms,
        'mean_tpot_ms': metrics.mean_tpot_ms,
        'median_tpot_ms': metrics.median_tpot_ms,
        'p90_tpot_ms': metrics.p90_tpot_ms,
        'p95_tpot_ms': metrics.p95_tpot_ms,
        'p99_tpot_ms': metrics.p99_tpot_ms,
        'tpot_slo_attainment_100ms_pct': metrics.tpot_slo_attainment_100ms_pct,
        'tpot_slo_attainment_150ms_pct': metrics.tpot_slo_attainment_150ms_pct,
        'tpot_slo_attainment_200ms_pct': metrics.tpot_slo_attainment_200ms_pct,
        'mean_itl_ms': metrics.mean_itl_ms,
        'median_itl_ms': metrics.median_itl_ms,
        'p90_itl_ms': metrics.p90_itl_ms,
        'p95_itl_ms': metrics.p95_itl_ms,
        'p99_itl_ms': metrics.p99_itl_ms,
    }
    row.update(mode_csv_values(mode, chunk_size=chunk_size, use_scheduler=use_scheduler))
    return row


def default_output_file_name(*,
                             requested_output_file: Optional[str],
                             backend: str,
                             mode: str,
                             dataset_name: str,
                             num_prompts: int,
                             random_input_len: Optional[int] = None,
                             random_output_len: Optional[int] = None) -> str:
    if requested_output_file:
        return requested_output_file
    now = datetime.now().strftime('%m%d')
    if dataset_name == 'random':
        return f'{backend}_{mode}_{now}_{num_prompts}_{random_input_len}_{random_output_len}.csv'
    return f'{backend}_{mode}_{now}_{num_prompts}_sharegpt.csv'


def tpot_debug_file_name(output_file_name: str,
                         mode: str,
                         request_rate: float,
                         target_completed_requests: Optional[int]) -> str:
    output_dir = os.path.dirname(output_file_name) or '.'
    log_dir = os.getenv('LOG_DIR') or os.path.join(output_dir, 'logs')
    os.makedirs(log_dir, exist_ok=True)
    base_name = os.path.splitext(os.path.basename(output_file_name))[0]
    rate_tag = 'inf' if request_rate == float('inf') else str(request_rate).replace('.', 'p')
    target_tag = target_completed_requests if target_completed_requests is not None else 'none'
    timestamp_tag = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    file_name = (
        f'{base_name}.mode_{mode}.rate_{rate_tag}.target_{target_tag}.{timestamp_tag}.tpot_debug.json'
    )
    return os.path.join(log_dir, file_name)


def source_stats_file_name(output_file_name: str, mode: str, request_rate: float) -> str:
    output_dir = os.path.dirname(output_file_name) or '.'
    source_stats_dir = os.getenv('SOURCE_STATS_DIR') or os.path.join(output_dir, 'source_stats')
    os.makedirs(source_stats_dir, exist_ok=True)
    base_name = os.path.splitext(os.path.basename(output_file_name))[0]
    rate_tag = 'inf' if request_rate == float('inf') else str(request_rate).replace('.', 'p')
    timestamp_tag = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    file_name = f'{base_name}.mode_{mode}.rate_{rate_tag}.{timestamp_tag}.source_stats.json'
    return os.path.join(source_stats_dir, file_name)


def append_result_row(output_file_name: str, result_row: Dict[str, Any]) -> None:
    output_dir = os.path.dirname(output_file_name)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    file_exists = os.path.isfile(output_file_name)
    with open(output_file_name, mode='a', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=SERVING_CSV_FIELD_NAMES)
        if not file_exists:
            writer.writeheader()
        writer.writerow(result_row)


def write_json_file(output_file_name: str, payload: Dict[str, Any]) -> None:
    output_dir = os.path.dirname(output_file_name)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(output_file_name, 'w') as file:
        file.write(json.dumps(payload, indent=2))
        file.write('\n')
