#!/usr/bin/env python3
"""Build the forward-time estimator artifact for the elastic scheduler.

Profiles model forward times at each (batch_size, chunk_size) combination
using fixed-length synthetic I/O requests. Fits a smooth piecewise-linear
model and saves the JSON artifact that the online scheduler loads at startup.

One engine is created per chunk size. All batch sizes are swept with the same
engine before recreating it for the next chunk size.

Output
------
  <output-dir>/fwd_<model_key>.json        — scheduler artifact (loaded at runtime)
  <output-dir>/fwd_profile_<model_key>.csv — intermediate profiling data

where model_key is "sdar" for SDAR models and "llada" for LLaDA models.

Examples
--------
# SDAR 8B — default sweep
python scheduler/build_fwd_estimator.py JetLM/SDAR-8B-Chat-b32

# LLaDA 2.0 mini
python scheduler/build_fwd_estimator.py inclusionAI/LLaDA2.0-mini

# Custom sweep
python scheduler/build_fwd_estimator.py JetLM/SDAR-8B-Chat-b32 \\
    --batch-sizes 1 4 16 64 256 --chunk-sizes 4 8 16 32
"""
import argparse
import asyncio
import csv
import os
import re
import sys
import time
from pathlib import Path
from typing import List

import uvloop

from lmdeploy.messages import GenerationConfig, PytorchEngineConfig
from lmdeploy.utils import get_logger

get_logger('lmdeploy').setLevel('ERROR')
os.environ['TM_LOG_LEVEL'] = 'ERROR'

DEFAULT_BATCH_SIZES = [1, 2, 4, 8, 16, 32, 64, 128, 256]
DEFAULT_CHUNK_SIZES = [1, 4, 8, 12, 16, 24, 32]
DEFAULT_FIXED_INPUT_LEN = 32
DEFAULT_FIXED_OUTPUT_LEN = 512
DEFAULT_BLOCK_LENGTH = 32
DEFAULT_NUM_REPEATS = 2
DEFAULT_OUTPUT_DIR = 'scheduler/estimator_configs'

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _model_key(model_path: str) -> str:
    lc = model_path.lower()
    if 'sdar' in lc:
        return 'sdar'
    if 'llada' in lc:
        return 'llada'
    return re.sub(r'[^a-z0-9]+', '_', Path(model_path).name.lower()).strip('_')


def _create_engine(model_path: str, chunk_size: int, max_batch_size: int,
                   tp: int, block_length: int):
    from lmdeploy.pytorch.engine import Engine as PytorchEngine
    engine_config = PytorchEngineConfig(
        cache_max_entry_count=0.9,
        max_batch_size=max_batch_size,
        tp=tp,
        eager_mode=True,
        dllm_block_length=block_length,
        dllm_chunked_decode_enabled=True,
        dllm_enable_delayed_cache=True,
        dllm_chunk_size=chunk_size,
    )
    return PytorchEngine.from_pretrained(model_path, engine_config=engine_config)


async def _run_session(engine, session_id: int, input_ids: List[int],
                       gen_config: GenerationConfig) -> None:
    inst = engine.create_instance()
    try:
        async for _ in inst.async_stream_infer(
            session_id,
            input_ids=input_ids,
            gen_config=gen_config,
            sequence_start=True,
            sequence_end=True,
            stream_output=True,
        ):
            pass
    finally:
        await inst.async_end(session_id)


async def _time_batch(engine, batch_size: int, sid_start: int,
                      input_ids: List[int], gen_config: GenerationConfig) -> float:
    """Run batch_size concurrent sessions; return elapsed seconds."""
    tasks = [
        _run_session(engine, sid_start + i, input_ids, gen_config)
        for i in range(batch_size)
    ]
    t0 = time.perf_counter()
    await asyncio.gather(*tasks)
    return time.perf_counter() - t0


async def _profile_chunk_size_async(
    engine,
    chunk_size: int,
    batch_sizes: List[int],
    fixed_input_len: int,
    fixed_output_len: int,
    num_repeats: int,
) -> List[dict]:
    """Profile all batch sizes for one chunk size. Returns list of row dicts."""
    input_ids = [1] * fixed_input_len
    gen_config = GenerationConfig(
        max_new_tokens=fixed_output_len,
        ignore_eos=True,
        temperature=1.0,
        top_k=1,
        stop_token_ids=[],
    )

    sid = 0  # session-ID counter (must be unique within this engine instance)

    # Warmup with batch_size=1
    print(f'  [warmup] batch=1 ...', end='', flush=True)
    elapsed = await _time_batch(engine, 1, sid, input_ids, gen_config)
    sid += 1
    print(f' {elapsed:.2f}s')

    rows = []
    for batch_size in batch_sizes:
        times = []
        for _ in range(num_repeats):
            elapsed = await _time_batch(engine, batch_size, sid, input_ids, gen_config)
            sid += batch_size
            times.append(elapsed)
        avg_time = sum(times) / len(times)
        total_output = batch_size * fixed_output_len
        print(f'  batch={batch_size:<4} chunk={chunk_size:<3}  {avg_time:.3f}s  '
              f'({total_output / avg_time:.0f} tok/s)')
        rows.append({
            'chunk_size': chunk_size,
            'extended_window_chunk_size': 0,
            'bs': batch_size,
            'total_output_tokens': total_output,
            'decode_time_sec': f'{avg_time:.6f}',
            'mean_tokens_per_fwd': batch_size * chunk_size,
            'mean_tokens_per_fwd_per_seq': chunk_size,
        })
    return rows


def _profile_one_chunk(
    model_path: str,
    chunk_size: int,
    batch_sizes: List[int],
    fixed_input_len: int,
    fixed_output_len: int,
    num_repeats: int,
    tp: int,
    block_length: int,
) -> List[dict]:
    """Create engine, profile one chunk size, close engine. Uses its own event loop."""
    max_batch = max(batch_sizes)

    async def _inner():
        engine = _create_engine(model_path, chunk_size, max_batch, tp, block_length)
        try:
            return await _profile_chunk_size_async(
                engine, chunk_size, batch_sizes,
                fixed_input_len, fixed_output_len, num_repeats)
        finally:
            engine.close()

    rows = asyncio.run(_inner())

    import gc
    import torch
    gc.collect()
    torch.cuda.empty_cache()
    return rows


def _profile_all(args: argparse.Namespace, csv_path: Path) -> None:
    """Run profiling for all chunk sizes and write CSV."""
    all_rows: List[dict] = []

    for chunk_size in args.chunk_sizes:
        print(f'\n=== Chunk size: {chunk_size} (max_batch={max(args.batch_sizes)}) ===')
        rows = _profile_one_chunk(
            args.model, chunk_size, args.batch_sizes,
            args.fixed_input_len, args.fixed_output_len,
            args.num_repeats, args.tp, args.block_length)
        all_rows.extend(rows)

    if not all_rows:
        print('ERROR: No profiling data collected.', file=sys.stderr)
        sys.exit(1)

    fieldnames = list(all_rows[0].keys())
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)
    print(f'\nProfiling data saved to: {csv_path}  ({len(all_rows)} rows)')


def _fit_and_save(csv_path: Path, output_path: Path) -> None:
    sys.path.insert(0, str(_REPO_ROOT))
    from scheduler.estimators import build_forward_time_estimator_artifact

    artifact = build_forward_time_estimator_artifact(
        csv_path=csv_path,
        output_path=output_path,
    )
    thresholds = artifact.get('thresholds', {})
    counts = artifact.get('region_sample_counts', {})
    print(f'\n{"Forward-time estimator":=^60}')
    print(f'  Samples        : {artifact.get("sample_count", "?")}')
    print(f'  Region counts  : {counts}')
    print(f'  Knots          : {thresholds.get("tiny_to_small")} / '
          f'{thresholds.get("small_to_large")} tokens')
    print(f'  Artifact saved : {output_path}')
    print('=' * 60)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build the forward-time estimator for the elastic scheduler.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument('model', help='Model path or HuggingFace repo ID.')
    parser.add_argument(
        '--batch-sizes', type=int, nargs='+', default=DEFAULT_BATCH_SIZES,
        metavar='N',
        help=f'Batch sizes to sweep. Default: {DEFAULT_BATCH_SIZES}')
    parser.add_argument(
        '--chunk-sizes', type=int, nargs='+', default=DEFAULT_CHUNK_SIZES,
        metavar='N',
        help=f'Chunk sizes to sweep. Default: {DEFAULT_CHUNK_SIZES}')
    parser.add_argument(
        '--fixed-input-len', type=int, default=DEFAULT_FIXED_INPUT_LEN,
        help=f'Fixed input length in tokens. Default: {DEFAULT_FIXED_INPUT_LEN}.')
    parser.add_argument(
        '--fixed-output-len', type=int, default=DEFAULT_FIXED_OUTPUT_LEN,
        help=f'Fixed output length in tokens. Default: {DEFAULT_FIXED_OUTPUT_LEN}.')
    parser.add_argument(
        '--block-length', type=int, default=DEFAULT_BLOCK_LENGTH,
        help=f'Diffusion block length. Default: {DEFAULT_BLOCK_LENGTH}.')
    parser.add_argument(
        '--num-repeats', type=int, default=DEFAULT_NUM_REPEATS,
        help=f'Timing repeats per (batch, chunk) point. Default: {DEFAULT_NUM_REPEATS}.')
    parser.add_argument(
        '--tp', type=int, default=1,
        help='Tensor parallelism degree. Default: 1.')
    parser.add_argument(
        '--output-dir', default=DEFAULT_OUTPUT_DIR,
        help=f'Output directory for the artifact. Default: {DEFAULT_OUTPUT_DIR}.')
    parser.add_argument(
        '--csv', default=None,
        help='Override intermediate CSV path. '
             'Default: <output-dir>/fwd_profile_<model_key>.csv.')
    return parser.parse_args()


def main() -> None:
    uvloop.install()
    args = parse_args()
    model_key = _model_key(args.model)
    output_dir = Path(args.output_dir)
    artifact_path = output_dir / f'fwd_{model_key}.json'
    csv_path = (Path(args.csv) if args.csv
                else output_dir / f'fwd_profile_{model_key}.csv')

    print('=========================================')
    print('Forward-time estimator profiling')
    print(f'  Model          : {args.model}')
    print(f'  Model key      : {model_key}')
    print(f'  Chunk sizes    : {args.chunk_sizes}')
    print(f'  Batch sizes    : {args.batch_sizes}')
    print(f'  Fixed I/O      : {args.fixed_input_len} in / '
          f'{args.fixed_output_len} out tokens')
    print(f'  Repeats/point  : {args.num_repeats}')
    print(f'  Artifact       : {artifact_path}')
    print('=========================================')

    _profile_all(args, csv_path)
    _fit_and_save(csv_path, artifact_path)


if __name__ == '__main__':
    main()
