#!/usr/bin/env python3
"""Optimus online serving evaluation.

Measures throughput and latency for diffusion LLMs under realistic serving
conditions using open-loop (rate-based) or closed-loop (concurrency-based)
traffic patterns.

Open-loop  — requests arrive at a configured Poisson rate. Use this to
             measure latency-throughput tradeoffs at a specific load level.

Closed-loop — a fixed number of concurrent requests are always in flight.
              Use this for peak-throughput measurement with latency tracking.

Supported models: SDAR (e.g. JetLM/SDAR-8B-Chat-b32)
                  LLaDA 2.0 (e.g. inclusionAI/LLaDA2.0-mini)

Examples
--------
# Open-loop: 4 req/s with default chunk size
python scripts/run_online_eval.py JetLM/SDAR-8B-Chat-b32 --request-rate 4

# Open-loop with elastic chunk-size scheduler
python scripts/run_online_eval.py JetLM/SDAR-8B-Chat-b32 --request-rate 4 --use-scheduler

# Closed-loop: 64 concurrent requests
python scripts/run_online_eval.py JetLM/SDAR-8B-Chat-b32 --concurrency 64

# Sweep request rates
for rate in 2 4 8 16; do
    python scripts/run_online_eval.py JetLM/SDAR-8B-Chat-b32 --request-rate $rate
done
"""
import argparse
import asyncio
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

from tqdm import tqdm

try:
    from dataset_utils import sample_requests
    import serving_core
except ImportError:
    from scripts.dataset_utils import sample_requests
    from scripts import serving_core

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from lmdeploy.messages import GenerationConfig, PytorchEngineConfig
from lmdeploy.tokenizer import DetokenizeState, Tokenizer
from lmdeploy.utils import get_logger

get_logger('lmdeploy').setLevel('ERROR')
os.environ['TM_LOG_LEVEL'] = 'ERROR'

DEFAULT_DATASET = 'anon8231489123/ShareGPT_Vicuna_unfiltered'
DEFAULT_BLOCK_LENGTH = 32


def _resolve_chat_template(model_path: str):
    from lmdeploy.model import ChatTemplateConfig, MODELS
    chat_template_name = 'base'
    for name, model_cls in MODELS.module_dict.items():
        if getattr(model_cls, 'match', None) and model_cls.match(model_path):
            chat_template_name = name
            break
    chat_template = ChatTemplateConfig(
        model_name=chat_template_name, model_path=model_path).chat_template
    return chat_template_name, chat_template


class ServingEngine:
    """Chunked-decode diffusion LLM serving engine (PyTorch backend)."""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.model_path = args.model
        self.tokenizer = Tokenizer(args.model)
        self.chat_template_name, self.chat_template = _resolve_chat_template(args.model)
        self.max_batch_size = self._effective_max_batch_size()
        self.tm_model = self._create_engine()
        self._session_id = 0
        self._session_lock = asyncio.Lock()

    def _effective_max_batch_size(self) -> int:
        if self.args.max_batch_size is not None:
            return self.args.max_batch_size
        if self.args.concurrency is not None:
            return max(1, self.args.concurrency)
        return max(1, self.args.max_in_flight)

    def _create_engine(self):
        from lmdeploy.pytorch.engine import Engine as PytorchEngine
        args = self.args
        ext_size = 32 if args.extended_window else 0
        effective_ext_max = ext_size if (args.chunk_size >= 1 and ext_size > 0) else 0
        effective_ext = effective_ext_max
        engine_config = PytorchEngineConfig(
            cache_max_entry_count=args.cache_max_entry_count,
            max_batch_size=self.max_batch_size,
            tp=args.tp,
            eager_mode=True,
            enable_prefix_caching=False,
            quant_policy=args.quant_policy,
            dtype=args.dtype,
            dllm_block_length=args.block_length,
            dllm_denoising_steps=args.block_length,
            dllm_confidence_threshold=0.9,
            dllm_enable_delayed_cache=True,
            dllm_chunked_decode_enabled=True,
            dllm_chunk_size=args.chunk_size,
            dllm_extended_window_chunk_size=effective_ext,
            dllm_extended_window_max_chunk_size=effective_ext_max,
            dllm_chunked_decode_use_scheduler=args.use_scheduler,
            max_prefill_token_num=max(self.max_batch_size * args.block_length, 8192),
        )
        return PytorchEngine.from_pretrained(self.model_path, engine_config=engine_config)

    async def _next_session_id(self) -> int:
        async with self._session_lock:
            sid = self._session_id
            self._session_id += 1
            return sid

    async def run_request(
        self,
        request: serving_core.DatasetRow,
        max_new_tokens: Optional[int] = None,
        pbar: Optional[tqdm] = None,
    ) -> serving_core.RequestFuncOutput:
        session_id = await self._next_session_id()
        model_inst = self.tm_model.create_instance()
        output = serving_core.RequestFuncOutput(prompt_len=request.prompt_len)
        output.started_at = time.perf_counter()

        input_ids = self.tokenizer(request.prompt).input_ids
        detokenize_state = DetokenizeState(len(input_ids))
        token_ids = input_ids.copy()
        most_recent_timestamp = output.started_at
        generator = None

        requested_output_len = max_new_tokens if max_new_tokens is not None else request.output_len
        if not requested_output_len or requested_output_len <= 0:
            requested_output_len = self.args.max_new_tokens

        try:
            generator = model_inst.async_stream_infer(
                session_id,
                input_ids=input_ids,
                gen_config=GenerationConfig(
                    max_new_tokens=requested_output_len,
                    temperature=1.0,
                    top_p=0.8,
                    top_k=1,
                    stop_token_ids=[],
                    ignore_eos=True,
                ),
                sequence_start=True,
                sequence_end=True,
                stream_output=True,
            )
            async for outputs in generator:
                receive_timestamp = time.perf_counter()
                chunk_token_ids = list(outputs.token_ids)
                if chunk_token_ids:
                    output.returned_token_ids.extend(chunk_token_ids)
                    output.returned_token_id_chunk_counts.append(len(chunk_token_ids))
                    output.returned_token_id_timestamps.append(receive_timestamp)
                    output.output_len += len(chunk_token_ids)
                    token_ids.extend(chunk_token_ids)
                    text_chunk, detokenize_state = self.tokenizer.detokenize_incrementally(
                        token_ids, detokenize_state)
                    output.generated_text += text_chunk
                    output.stream_event_timestamps.append(receive_timestamp)
                    output.stream_event_texts.append(text_chunk)
                    if output.first_token_at is None:
                        output.first_token_at = receive_timestamp
                        output.ttft = receive_timestamp - output.started_at
                    else:
                        output.itl.append(receive_timestamp - most_recent_timestamp)
                    most_recent_timestamp = receive_timestamp
                finish_reason = getattr(outputs, 'finish_reason', None)
                if finish_reason is not None:
                    output.finish_reason = finish_reason
            output.completed_at = time.perf_counter()
            output.latency = output.completed_at - output.started_at
            output.success = True
        except Exception as exc:
            output.completed_at = time.perf_counter()
            output.latency = output.completed_at - output.started_at
            output.error = str(exc)
        finally:
            if generator is not None:
                await generator.aclose()
            await model_inst.async_end(session_id)
            if pbar is not None:
                pbar.update(1)
        return output


def _sample_dataset(engine: ServingEngine,
                    args: argparse.Namespace) -> List[serving_core.DatasetRow]:
    requests = sample_requests(
        dataset_path=args.dataset,
        num_requests=args.num_prompts,
        tokenizer=engine.tokenizer.model.model,
        chat_template=engine.chat_template,
        output_len_model=args.model,
        dataset_format='auto',
        hf_split='train',
        hf_streaming=False,
        hf_data_file=None,
        hf_revision=None,
        max_scan_examples=None,
        max_input_len=8192,
        seed=args.seed,
        include_output_len=True,
        repeat=True,
        sort=False,
        round_up_value=args.block_length,
    )
    rows = [
        serving_core.DatasetRow(
            prompt=prompt,
            prompt_len=prompt_len,
            output_len=int(output_len or 0),
        )
        for prompt, prompt_len, output_len in requests
    ]
    print(f'#Input tokens:  {sum(r.prompt_len for r in rows)}')
    print(f'#Output tokens: {sum(r.output_len for r in rows)}')
    return rows


async def _run_warmup(engine: ServingEngine,
                      input_requests: List[serving_core.DatasetRow],
                      args: argparse.Namespace) -> None:
    warmup_target = args.concurrency or args.max_in_flight or 1
    warmup_count = min(len(input_requests), max(1, min(8, warmup_target)))
    warmup_output_len = max(1, args.warmup_output_len)
    print(f'Warming up with {warmup_count} request(s), max output {warmup_output_len} tokens ...')
    t0 = time.perf_counter()
    results = await asyncio.gather(*[
        engine.run_request(input_requests[i],
                           max_new_tokens=min(input_requests[i].output_len, warmup_output_len))
        for i in range(warmup_count)
    ])
    failures = [r.error for r in results if not r.success]
    if failures:
        raise RuntimeError(f'Warmup failed: {failures[0]}')
    print(f'Warmup done in {time.perf_counter() - t0:.2f}s. Starting benchmark ...')
    await asyncio.sleep(1.5)


async def _benchmark(engine: ServingEngine,
                     input_requests: List[serving_core.DatasetRow],
                     request_rate: float,
                     args: argparse.Namespace) -> Dict[str, Any]:
    await _run_warmup(engine, input_requests, args)

    pbar = tqdm(total=len(input_requests))
    benchmark_start_time = time.perf_counter()
    outputs: List[Optional[serving_core.RequestFuncOutput]] = [None] * len(input_requests)
    cutoff_timestamp: Optional[float] = None
    completed_before_cutoff = 0
    cancelled_inflight_requests = 0

    effective_request_rate = float('inf') if args.concurrency is not None else request_rate
    effective_max_in_flight = max(1, args.concurrency or args.max_in_flight)

    completion_queue: asyncio.Queue = asyncio.Queue()
    pending: set = set()
    stop_submission = asyncio.Event()
    in_flight_slots = asyncio.Semaphore(effective_max_in_flight)

    async def _run_one(index: int, request: serving_core.DatasetRow):
        t0 = time.perf_counter()
        try:
            out = await engine.run_request(request=request, pbar=pbar)
        except asyncio.CancelledError:
            out = serving_core.RequestFuncOutput(
                prompt_len=request.prompt_len,
                error='cancelled',
                started_at=t0,
                cancelled=True,
            )
            raise
        return index, out

    def _on_done(task):
        pending.discard(task)
        in_flight_slots.release()
        completion_queue.put_nowait(task)

    async def _submit():
        try:
            async for idx, request in serving_core.get_request(
                    list(enumerate(input_requests)),
                    effective_request_rate,
                    seed=args.seed,
                    benchmark_start_time=benchmark_start_time):
                if stop_submission.is_set():
                    break
                await in_flight_slots.acquire()
                if stop_submission.is_set():
                    in_flight_slots.release()
                    break
                task = asyncio.create_task(_run_one(idx, request))
                pending.add(task)
                task.add_done_callback(_on_done)
        except asyncio.CancelledError:
            return

    sender_task = asyncio.create_task(_submit())

    while pending or not sender_task.done():
        if sender_task.done():
            if not pending:
                break
            completed_task = await completion_queue.get()
        else:
            queue_get = asyncio.create_task(completion_queue.get())
            done, _ = await asyncio.wait({queue_get, sender_task},
                                         return_when=asyncio.FIRST_COMPLETED)
            if queue_get in done:
                completed_task = queue_get.result()
            else:
                queue_get.cancel()
                try:
                    await queue_get
                except asyncio.CancelledError:
                    pass
                await sender_task
                if not pending:
                    break
                continue

        out_idx, output = await completed_task
        outputs[out_idx] = output
        if (args.target_completed_requests is not None
                and cutoff_timestamp is None
                and output.success
                and output.completed_at is not None):
            completed_before_cutoff += 1
            if completed_before_cutoff >= args.target_completed_requests:
                cutoff_timestamp = output.completed_at
                stop_submission.set()
                if not sender_task.done():
                    sender_task.cancel()

    await sender_task
    benchmark_end_time = time.perf_counter()
    pbar.close()

    finalized = [
        out if out is not None else serving_core.RequestFuncOutput(
            prompt_len=input_requests[i].prompt_len, error='not_started')
        for i, out in enumerate(outputs)
    ]

    benchmark_duration = (
        (cutoff_timestamp - benchmark_start_time)
        if cutoff_timestamp is not None
        else (benchmark_end_time - benchmark_start_time)
    )
    cutoff_summary = serving_core.build_cutoff_summary(
        input_requests=input_requests,
        outputs=finalized,
        tokenizer=engine.tokenizer.model.model,
        benchmark_start_time=benchmark_start_time,
        benchmark_end_time=benchmark_end_time,
        target_completed_requests=args.target_completed_requests,
        cutoff_timestamp=cutoff_timestamp,
        cancelled_inflight_requests=cancelled_inflight_requests,
    )
    metrics, output_lens, _ = serving_core.calculate_metrics(
        input_requests=input_requests,
        outputs=finalized,
        dur_s=benchmark_duration,
        tokenizer=engine.tokenizer.model.model,
        cutoff_timestamp=cutoff_timestamp,
    )

    # Print results
    print('\n{:=^60}'.format('  Online Serving Results  '))
    if args.concurrency is not None:
        print(f'{"Closed-loop concurrency:":<40} {args.concurrency}')
    else:
        print(f'{"Request rate (req/s):":<40} {request_rate}')
    if cutoff_summary.actual_request_rate is not None:
        print(f'{"Actual request rate (req/s):":<40} {cutoff_summary.actual_request_rate:.2f}')
    print(f'{"Requests started:":<40} {cutoff_summary.requests_started}')
    print(f'{"Successful requests:":<40} {metrics.completed}')
    print(f'{"Duration (s):":<40} {benchmark_duration:.2f}')
    print(f'{"Total input tokens:":<40} {metrics.total_input}')
    print(f'{"Total output tokens:":<40} {metrics.total_output}')
    print(f'{"Output throughput (tok/s):":<40} {metrics.output_throughput:.2f}')
    print(f'{"Request throughput (req/s):":<40} {metrics.request_throughput:.2f}')
    print('{:-^60}'.format('  Latency  '))
    print(f'{"Mean E2E latency (ms):":<40} {metrics.mean_e2e_latency_ms:.2f}')
    print(f'{"P99  E2E latency (ms):":<40} {metrics.p99_e2e_latency_ms:.2f}')
    print(f'{"Mean TTFT (ms):":<40} {metrics.mean_ttft_ms:.2f}')
    print(f'{"P99  TTFT (ms):":<40} {metrics.p99_ttft_ms:.2f}')
    print(f'{"Mean TPOT (ms):":<40} {metrics.mean_tpot_ms:.2f}')
    print(f'{"P99  TPOT (ms):":<40} {metrics.p99_tpot_ms:.2f}')
    print(f'{"Mean ITL  (ms):":<40} {metrics.mean_itl_ms:.2f}')
    print('=' * 60)

    # Save CSV
    result_row = serving_core.build_serving_result_row(
        backend='pytorch',
        mode='chunked_decode',
        dataset_name=os.path.basename(args.dataset),
        model_id=args.model,
        chat_template_name=engine.chat_template_name,
        sampled_num_prompts=len(input_requests),
        request_rate=request_rate,
        concurrency=args.concurrency,
        fixed_output_len=None,
        metrics=metrics,
        benchmark_duration=benchmark_duration,
        cutoff_summary=cutoff_summary,
        chunk_size=args.chunk_size,
        use_scheduler=args.use_scheduler,
    )
    output_file = _resolve_output_file(args, request_rate)
    if result_row is not None:
        serving_core.append_result_row(output_file, result_row)
        print(f'Results saved to {output_file}')

    return {
        'duration': benchmark_duration,
        'completed': metrics.completed,
        'output_throughput': metrics.output_throughput,
        'mean_ttft_ms': metrics.mean_ttft_ms,
        'mean_tpot_ms': metrics.mean_tpot_ms,
        'mean_e2e_latency_ms': metrics.mean_e2e_latency_ms,
    }


def _resolve_output_file(args: argparse.Namespace, request_rate: float) -> str:
    if args.output_file:
        return args.output_file
    os.makedirs(args.output_dir, exist_ok=True)
    model_tag = args.model.replace('/', '_')
    rate_tag = f'concurrency_{args.concurrency}' if args.concurrency else f'rate_{request_rate}'
    return os.path.join(args.output_dir, f'{model_tag}_{rate_tag}.csv')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Optimus online serving evaluation with chunked decode.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument('model',
                        help='Model path or HuggingFace repo ID '
                             '(e.g. JetLM/SDAR-8B-Chat-b32).')

    # Traffic mode (mutually exclusive)
    traffic = parser.add_argument_group('Traffic mode (choose one)')
    traffic_ex = traffic.add_mutually_exclusive_group()
    traffic_ex.add_argument('--request-rate', type=float, default=4.0,
                            help='Open-loop: request arrival rate (req/s, Poisson). '
                                 'Default: 4.')
    traffic_ex.add_argument('--concurrency', type=int, default=None,
                            help='Closed-loop: number of concurrent requests '
                                 '(overrides --request-rate).')

    # Dataset
    data_group = parser.add_argument_group('Dataset')
    data_group.add_argument('--dataset', default=DEFAULT_DATASET,
                            help=f'Dataset path or HuggingFace ID. '
                                 f'Default: ShareGPT ({DEFAULT_DATASET}).')
    data_group.add_argument('--num-prompts', '-n', type=int, default=2000,
                            help='Number of prompts to sample. Default: 2000.')
    data_group.add_argument('--target-completed-requests', type=int, default=256,
                            help='Stop benchmark after this many requests complete '
                                 '(avoids measuring a long tail). Default: 256.')
    data_group.add_argument('--max-in-flight', type=int, default=512,
                            help='Max concurrent requests in open-loop mode. Default: 512.')

    # Chunked decode options
    cd_group = parser.add_argument_group('Chunked decode')
    cd_group.add_argument('--chunk-size', type=int, default=32,
                          help='Chunked-decode chunk size. Default: 32.')
    cd_group.add_argument('--extended-window', action='store_true',
                          help='Enable extended decoding window (chunk size 32 for the '
                               'extended region beyond the current block).')
    cd_group.add_argument('--block-length', type=int, default=DEFAULT_BLOCK_LENGTH,
                          help=f'Diffusion block length. Default: {DEFAULT_BLOCK_LENGTH}.')
    cd_group.add_argument('--use-scheduler', action='store_true', default=False,
                          help='Enable elastic chunk-size scheduler (selects chunk size '
                               'dynamically based on current batch size).')

    # Engine
    engine_group = parser.add_argument_group('Engine')
    engine_group.add_argument('--max-batch-size', type=int, default=None,
                              help='Engine max batch size. Default: derived from '
                                   '--concurrency or --max-in-flight.')
    engine_group.add_argument('--tp', type=int, default=1,
                              help='Tensor parallelism degree. Default: 1.')
    engine_group.add_argument('--cache-max-entry-count', type=float, default=0.9,
                              help='Fraction of GPU memory for KV cache. Default: 0.9.')
    engine_group.add_argument('--dtype', type=str, default='auto',
                              help='Model weight dtype. Default: auto.')
    engine_group.add_argument('--quant-policy', type=int, default=0,
                              help='KV quantization policy (0 = disabled). Default: 0.')

    # Output
    out_group = parser.add_argument_group('Output')
    out_group.add_argument('--output-dir', default='results/online',
                           help='Directory for result CSV. Default: results/online.')
    out_group.add_argument('--output-file', default=None,
                           help='CSV output path. Default: auto-generated.')
    out_group.add_argument('--seed', type=int, default=0,
                           help='Random seed. Default: 0.')
    out_group.add_argument('--max-new-tokens', type=int, default=16384,
                           help='Upper bound on new tokens per request. Default: 16384.')
    out_group.add_argument('--warmup-output-len', type=int, default=256,
                           help='Max output length during warmup. Default: 256.')

    args = parser.parse_args()
    if args.concurrency is not None and args.concurrency <= 0:
        parser.error('--concurrency must be a positive integer.')
    if args.max_in_flight <= 0:
        parser.error('--max-in-flight must be a positive integer.')
    return args


def main() -> None:
    args = parse_args()
    random.seed(args.seed)

    import uvloop
    asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())

    request_rate = float('inf') if args.concurrency is not None else args.request_rate

    print('=' * 60)
    print('Optimus online serving evaluation')
    print(f'  Model         : {args.model}')
    print(f'  Dataset       : {args.dataset}')
    print(f'  Traffic       : '
          + (f'closed-loop (concurrency={args.concurrency})'
             if args.concurrency else f'open-loop (rate={args.request_rate} req/s)'))
    print(f'  Chunk size    : {args.chunk_size}')
    print(f'  Block length  : {args.block_length}')
    print(f'  Ext window    : {"enabled (32)" if args.extended_window else "disabled"}')
    print(f'  Scheduler     : {"enabled" if args.use_scheduler else "disabled"}')
    print(f'  TP            : {args.tp}')
    print('=' * 60)

    engine = ServingEngine(args)
    input_requests = _sample_dataset(engine, args)
    asyncio.run(_benchmark(engine, input_requests, request_rate, args))


if __name__ == '__main__':
    main()
