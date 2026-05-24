#!/usr/bin/env python3
"""Optimus offline throughput evaluation.

Measures output tokens-per-second for diffusion LLMs (SDAR, LLaDA 2.0)
using chunked decoding. Keeps --concurrency requests in flight and stops
once the dataset's unique-token budget is reached, avoiding the
low-batch tail effect on throughput numbers.

Supported models
  SDAR      — JetLM/SDAR-8B-Chat-b32
  LLaDA 2.0 — inclusionAI/LLaDA2.0-mini

Examples
--------
# SDAR on GSM8K, default concurrency
python scripts/run_offline_eval.py JetLM/SDAR-8B-Chat-b32 gsm8k

# LLaDA 2.0 on HumanEval, concurrency 64
python scripts/run_offline_eval.py inclusionAI/LLaDA2.0-mini humaneval --concurrency 64

# Enable extended decoding window
python scripts/run_offline_eval.py JetLM/SDAR-8B-Chat-b32 gsm8k --extended-window

# Sweep chunk sizes
for size in 32 16 8; do
    python scripts/run_offline_eval.py JetLM/SDAR-8B-Chat-b32 gsm8k --chunk-size $size
done
"""
import argparse
import asyncio
import csv
import os
import random
import time
from dataclasses import dataclass
from queue import Queue
from typing import Dict, List, Optional, Tuple

from tqdm import tqdm

try:
    from dataset_utils import sample_requests
except ImportError:
    from scripts.dataset_utils import sample_requests
from lmdeploy.messages import GenerationConfig, PytorchEngineConfig
from lmdeploy.profiler import Profiler, Session
from lmdeploy.tokenizer import Tokenizer
from lmdeploy.utils import get_logger

get_logger('lmdeploy').setLevel('ERROR')
os.environ['TM_LOG_LEVEL'] = 'ERROR'

# Dataset alias -> (HuggingFace path / dataset key, default num_prompts)
DATASET_CONFIGS: Dict[str, Tuple[str, int]] = {
    'gsm8k':     ('gsm8k_gen',                                 2048),
    'humaneval': ('humaneval_gen',                              1024),
    'ifeval':    ('ifeval_gen',                                 1024),
    'mbpp':      ('sanitized_mbpp_gen',                         1024),
    'sharegpt':  ('anon8231489123/ShareGPT_Vicuna_unfiltered', 2048),
}

DEFAULT_BLOCK_LENGTH = 32


@dataclass
class _CutoffState:
    """Token budget tracker for tail-cutoff profiling.

    Throughput is measured until `target_tokens` output tokens have been
    generated. After that, in-flight requests are cancelled so the benchmark
    does not include the low-utilisation tail.
    """
    enabled: bool = True
    target_tokens: int = 0
    generated_tokens: int = 0
    cutoff_time: Optional[float] = None
    started_requests: int = 0
    started_input_tokens: int = 0
    completed_requests: int = 0
    truncated_requests: int = 0

    @property
    def reached(self) -> bool:
        return self.cutoff_time is not None

    @property
    def effective_finished(self) -> int:
        return self.completed_requests + self.truncated_requests

    def register_session(self, input_len: int) -> None:
        self.started_requests += 1
        self.started_input_tokens += input_len

    def add_tokens(self, count: int) -> bool:
        """Record generated tokens; return True the moment the budget is reached."""
        if not self.enabled or count <= 0 or self.reached:
            return False
        remaining = self.target_tokens - self.generated_tokens
        self.generated_tokens += min(count, remaining)
        if self.generated_tokens >= self.target_tokens and self.cutoff_time is None:
            self.cutoff_time = time.perf_counter()
            return True
        return False


def _apply_cutoff_metrics(profiler: Profiler, cutoff: _CutoffState) -> None:
    """Override profiler metrics with cutoff-aware values."""
    elapsed = max((cutoff.cutoff_time or time.perf_counter()) - profiler.t_start, 1e-12)
    profiler.elapsed_time = elapsed
    profiler.success = cutoff.effective_finished
    profiler.total_input = cutoff.started_input_tokens
    profiler.total_output = cutoff.generated_tokens
    profiler.input_throughput = profiler.total_input / elapsed
    profiler.output_throughput = profiler.total_output / elapsed
    profiler.total_throughput = (profiler.total_input + profiler.total_output) / elapsed
    profiler.rps = profiler.success / elapsed
    profiler.e2e_mean = float('nan')
    profiler.ttft_mean = float('nan')
    profiler.tpot_mean = float('nan')
    profiler.itls_mean = float('nan')


def _print_results(profiler: Profiler, cutoff: _CutoffState, num_planned: int) -> None:
    print(f'\n{"  Offline Throughput Results  ":=^80}')
    print(f'Duration (s)                         {profiler.elapsed_time:>12.3f}')
    print(f'Planned requests                     {num_planned:>12}')
    print(f'Started requests                     {cutoff.started_requests:>12}')
    print(f'Completed / truncated                '
          f'{cutoff.completed_requests} / {cutoff.truncated_requests}')
    print(f'Total input tokens                   {profiler.total_input:>12}')
    print(f'Total output tokens                  {profiler.total_output:>12}')
    print(f'Input throughput  (tok/s)            {profiler.input_throughput:>12.3f}')
    print(f'Output throughput (tok/s)            {profiler.output_throughput:>12.3f}')
    print(f'Total throughput  (tok/s)            {profiler.total_throughput:>12.3f}')
    print(f'Request throughput (req/s)           {profiler.rps:>12.3f}')
    print('=' * 80)


class Engine:
    """Chunked-decode diffusion LLM serving engine (PyTorch backend)."""

    def __init__(self, model_path: str, engine_config: PytorchEngineConfig):
        self.tokenizer = Tokenizer(model_path)
        self.engine_config = engine_config
        self.dllm_processed_tokens = 0
        self.dllm_decode_steps = 0
        self.pbar: Optional[tqdm] = None

        from lmdeploy.model import ChatTemplateConfig, MODELS
        chat_template_name = 'base'
        for name, model_cls in MODELS.module_dict.items():
            if model_cls.match(model_path):
                chat_template_name = name
                break
        self.chat_template_config = ChatTemplateConfig(
            model_name=chat_template_name, model_path=model_path)
        self.chat_template = self.chat_template_config.chat_template

        from lmdeploy.pytorch.engine import Engine as PytorchEngine
        self.tm_model = PytorchEngine.from_pretrained(model_path, engine_config=engine_config)

    async def _infer_session(self, req_queue: Queue, session_id: int,
                             concurrency: int, max_new_tokens: int,
                             cutoff: _CutoffState) -> None:
        model_inst = self.tm_model.create_instance()
        for prompt_ids, input_len, req_max_tokens, sess in iter(req_queue.get_nowait, None):
            if cutoff.reached:
                break
            cutoff.register_session(input_len)
            sess.tick(0)

            n_token = 0
            last_dllm_stats = None
            stop_due_to_cutoff = False

            generator = model_inst.async_stream_infer(
                session_id,
                input_ids=prompt_ids,
                gen_config=GenerationConfig(
                    max_new_tokens=req_max_tokens,
                    temperature=1.0,
                    stop_token_ids=[],
                    ignore_eos=True,
                ),
                sequence_start=True,
                sequence_end=True,
                stream_output=True,
            )
            try:
                async for outputs in generator:
                    n_token += len(outputs.token_ids)
                    sess.tick(n_token)
                    if outputs.req_metrics:
                        stats = getattr(outputs.req_metrics, 'dllm_stats', None)
                        if stats:
                            last_dllm_stats = stats
                    if cutoff.add_tokens(len(outputs.token_ids)):
                        stop_due_to_cutoff = True
                        await model_inst.async_cancel(session_id)
                        break
                    if cutoff.reached and not stop_due_to_cutoff:
                        stop_due_to_cutoff = True
                        await model_inst.async_cancel(session_id)
                        break
                if last_dllm_stats:
                    self.dllm_processed_tokens += last_dllm_stats.get('processed_tokens', 0)
                    self.dllm_decode_steps += last_dllm_stats.get('decode_steps', 0)
                sess.finish(Session.SUCCESS)
                if stop_due_to_cutoff:
                    cutoff.truncated_requests += 1
                else:
                    cutoff.completed_requests += 1
            except Exception:
                sess.finish(Session.FAIL)
                raise
            finally:
                await generator.aclose()
                await model_inst.async_end(session_id)

            self.pbar.update(1)
            session_id += concurrency

    def run(self, requests: List, profiler: Profiler, concurrency: int,
            max_new_tokens: int, cutoff: _CutoffState) -> None:
        req_queue: Queue = Queue()
        self.dllm_processed_tokens = 0
        self.dllm_decode_steps = 0

        for req_item in requests:
            prompt, input_len = req_item[0], req_item[1]
            req_max_tokens = (req_item[2] if len(req_item) > 2 and req_item[2] is not None
                              else max_new_tokens)
            sess = profiler.new_session(input_len, req_max_tokens)
            prompt_ids = self.tokenizer.encode(prompt)
            req_queue.put((prompt_ids, input_len, req_max_tokens, sess))
        for _ in range(concurrency):
            req_queue.put(None)

        tasks = [
            self._infer_session(req_queue, i, concurrency, max_new_tokens, cutoff)
            for i in range(concurrency)
        ]

        async def _run_all() -> None:
            profiler.start()
            await asyncio.gather(*tasks)
            profiler.finish()

        self.pbar = tqdm(total=len(requests))
        asyncio.run(_run_all())
        self.pbar.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Optimus offline throughput evaluation with chunked decode.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument('model',
                        help='Model path or HuggingFace repo ID '
                             '(e.g. JetLM/SDAR-8B-Chat-b32).')
    parser.add_argument('dataset', choices=list(DATASET_CONFIGS),
                        help='Evaluation dataset alias.')

    # Core evaluation parameters
    eval_group = parser.add_argument_group('Evaluation')
    eval_group.add_argument('--concurrency', '-c', type=int, default=256,
                            help='Max concurrent requests (batch size). Default: 256.')
    eval_group.add_argument('--chunk-size', type=int, default=32,
                            help='Chunked-decode chunk size. Default: 32.')
    eval_group.add_argument('--extended-window', action='store_true',
                            help='Enable extended decoding window (chunk size 32 for the '
                                 'extended region beyond the current block).')
    eval_group.add_argument('--block-length', type=int, default=DEFAULT_BLOCK_LENGTH,
                            help=f'Diffusion block length. Default: {DEFAULT_BLOCK_LENGTH}.')
    eval_group.add_argument('--num-prompts', type=int, default=None,
                            help='Number of prompts to evaluate. Default: dataset-specific '
                                 '(gsm8k/sharegpt: 2048; humaneval/ifeval/mbpp: 1024).')

    # Engine options
    engine_group = parser.add_argument_group('Engine')
    engine_group.add_argument('--tp', type=int, default=1,
                              help='Tensor parallelism degree. Default: 1.')
    engine_group.add_argument('--cache-max-entry-count', type=float, default=0.9,
                              help='Fraction of GPU memory for KV cache. Default: 0.9.')
    engine_group.add_argument('--dtype', type=str, default='auto',
                              help='Model weight dtype. Default: auto.')
    engine_group.add_argument('--quant-policy', type=int, default=0,
                              help='KV cache quantization policy (0 = disabled). Default: 0.')

    # Output options
    out_group = parser.add_argument_group('Output')
    out_group.add_argument('--output-dir', default='results/offline',
                           help='Directory for result CSV. Default: results/offline.')
    out_group.add_argument('--csv', default=None,
                           help='CSV output path. '
                                'Default: <output-dir>/<model>_<dataset>.csv.')
    out_group.add_argument('--seed', type=int, default=0,
                           help='Random seed for dataset sampling. Default: 0.')
    out_group.add_argument('--max-new-tokens', type=int, default=16384,
                           help='Upper bound on new tokens per request. Default: 16384.')

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)

    dataset_key, default_num_prompts = DATASET_CONFIGS[args.dataset]
    num_prompts = args.num_prompts if args.num_prompts is not None else default_num_prompts
    ext_window_size = 32 if args.extended_window else 0

    os.makedirs(args.output_dir, exist_ok=True)
    if args.csv is None:
        model_tag = args.model.replace('/', '_')
        csv_path = os.path.join(args.output_dir, f'{model_tag}_{args.dataset}.csv')
    else:
        csv_path = args.csv

    print('=' * 60)
    print('Optimus offline throughput evaluation')
    print(f'  Model        : {args.model}')
    print(f'  Dataset      : {args.dataset}  ({num_prompts} prompts)')
    print(f'  Concurrency  : {args.concurrency}')
    print(f'  Chunk size   : {args.chunk_size}')
    print(f'  Block length : {args.block_length}')
    print(f'  Ext window   : {"enabled (32)" if args.extended_window else "disabled"}')
    print(f'  TP           : {args.tp}')
    print(f'  Output       : {csv_path}')
    print('=' * 60)

    engine_config = PytorchEngineConfig(
        cache_max_entry_count=args.cache_max_entry_count,
        max_batch_size=args.concurrency,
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
        dllm_extended_window_chunk_size=ext_window_size,
        dllm_extended_window_max_chunk_size=ext_window_size,
        max_prefill_token_num=max(args.concurrency * args.block_length, 8192),
    )

    import uvloop
    asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())

    engine = Engine(args.model, engine_config)

    requests, request_stats = sample_requests(
        dataset_path=dataset_key,
        num_requests=num_prompts,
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
        sort=True,
        return_stats=True,
        round_up_value=args.block_length,
    )

    profiler = Profiler(stream_output=True, percentages=[50, 75, 95, 99])

    # Submit slightly more than concurrency so the GPU stays fully utilised.
    submit_concurrency = min(args.concurrency + max(args.concurrency // 8, 2), num_prompts)

    # Tail-cutoff: stop once the non-repeated dataset output tokens are generated.
    cutoff_target = request_stats.get('total_output_tokens_no_repeat') if request_stats else None
    cutoff_enabled = bool(cutoff_target and cutoff_target > 0)
    if not cutoff_enabled:
        print('[INFO] No token budget from dataset stats; running full dataset.')
    cutoff = _CutoffState(enabled=cutoff_enabled, target_tokens=cutoff_target or 0)

    engine.run(requests, profiler,
               concurrency=submit_concurrency,
               max_new_tokens=args.max_new_tokens,
               cutoff=cutoff)

    if cutoff.reached:
        _apply_cutoff_metrics(profiler, cutoff)
        _print_results(profiler, cutoff, len(requests))
    else:
        print('[INFO] Token budget not reached; using full-run metrics.')
        profiler.compute_metrics()
        profiler.summarize(title='Offline Throughput')

    if engine.dllm_decode_steps > 0:
        total_gen = getattr(profiler, 'total_output', 0) or 1
        print('\nChunked decode stats')
        print(f'  Decode steps        : {engine.dllm_decode_steps}')
        print(f'  Processed tokens    : {engine.dllm_processed_tokens}')
        print(f'  Processed/generated : {engine.dllm_processed_tokens / total_gen:.3f}')

    # Append result row to CSV.
    file_exists = os.path.isfile(csv_path)
    with open(csv_path, 'a', newline='') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow([
                'model', 'dataset', 'concurrency', 'chunk_size', 'block_length',
                'extended_window', 'tp',
                'started_requests', 'completed_requests', 'truncated_requests',
                'total_input_tokens', 'total_output_tokens', 'duration_s',
                'input_throughput', 'output_throughput', 'total_throughput',
                'request_throughput',
            ])
        writer.writerow([
            args.model,
            args.dataset,
            args.concurrency,
            args.chunk_size,
            args.block_length,
            'true' if args.extended_window else 'false',
            args.tp,
            cutoff.started_requests,
            cutoff.completed_requests,
            cutoff.truncated_requests,
            profiler.total_input,
            profiler.total_output,
            f'{profiler.elapsed_time:.3f}',
            f'{profiler.input_throughput:.3f}',
            f'{profiler.output_throughput:.3f}',
            f'{profiler.total_throughput:.3f}',
            f'{profiler.rps:.3f}',
        ])
    print(f'\nResults saved to {csv_path}')


if __name__ == '__main__':
    main()
