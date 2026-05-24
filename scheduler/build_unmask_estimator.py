#!/usr/bin/env python3
"""Build the unmask estimator artifact for the elastic scheduler.

Runs chunked-decode inference on ShareGPT for each chunk size and measures
how many tokens get unmasked (decoded to their final value) per forward pass
per sequence. Fits an interpolating curve over chunk sizes and saves the
JSON artifact that the online scheduler loads at startup.

One engine is created per chunk size. The global mask/unmask histogram is
cleared between chunk sizes so each measurement is independent.

Output
------
  <output-dir>/unmask_<model_key>_sharegpt.json    — scheduler artifact
  <output-dir>/unmask_raw_<model_key>_sharegpt/    — per-chunk JSON records

where model_key is "sdar" for SDAR models and "llada" for LLaDA models.

Examples
--------
# SDAR 8B — default chunk sweep on ShareGPT
python scheduler/build_unmask_estimator.py JetLM/SDAR-8B-Chat-b32

# LLaDA 2.0 mini
python scheduler/build_unmask_estimator.py inclusionAI/LLaDA2.0-mini

# Custom chunk sizes and fewer prompts
python scheduler/build_unmask_estimator.py JetLM/SDAR-8B-Chat-b32 \\
    --chunk-sizes 8 16 32 --num-prompts 256
"""
import argparse
import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path
from queue import Queue
from typing import Dict, List, Optional, Tuple

import uvloop
from tqdm import tqdm

import importlib.util as _ilu
_ds_spec = _ilu.spec_from_file_location(
    'dataset_utils',
    Path(__file__).resolve().parent.parent / 'scripts' / 'dataset_utils.py')
_ds_mod = _ilu.module_from_spec(_ds_spec)
_ds_spec.loader.exec_module(_ds_mod)
sample_requests = _ds_mod.sample_requests

from transformers import AutoTokenizer

from lmdeploy.messages import GenerationConfig, PytorchEngineConfig
from lmdeploy.tokenizer import Tokenizer
from lmdeploy.utils import get_logger

get_logger('lmdeploy').setLevel('ERROR')
os.environ['TM_LOG_LEVEL'] = 'ERROR'

DEFAULT_CHUNK_SIZES = [1, 4, 8, 12, 16, 24, 32]
DEFAULT_DATASET = 'anon8231489123/ShareGPT_Vicuna_unfiltered'
DEFAULT_NUM_PROMPTS = 512
DEFAULT_CONCURRENCY = 256
DEFAULT_BLOCK_LENGTH = 32
DEFAULT_OUTPUT_DIR = 'scheduler/estimator_configs'

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _model_key(model_path: str) -> str:
    lc = model_path.lower()
    if 'sdar' in lc:
        return 'sdar'
    if 'llada' in lc:
        return 'llada'
    return re.sub(r'[^a-z0-9]+', '_', Path(model_path).name.lower()).strip('_')


def _create_engine(model_path: str, chunk_size: int, concurrency: int,
                   tp: int, block_length: int):
    from lmdeploy.pytorch.engine import Engine as PytorchEngine
    engine_config = PytorchEngineConfig(
        cache_max_entry_count=0.9,
        max_batch_size=concurrency,
        tp=tp,
        eager_mode=True,
        dllm_block_length=block_length,
        dllm_chunked_decode_enabled=True,
        dllm_enable_delayed_cache=True,
        dllm_chunk_size=chunk_size,
        enable_forward_pass_profiling=True,
    )
    return PytorchEngine.from_pretrained(model_path, engine_config=engine_config)


async def _infer_session(engine, req_queue: Queue, session_id: int,
                         concurrency: int, pbar: tqdm) -> None:
    inst = engine.create_instance()
    for prompt_ids, max_new_tokens in iter(req_queue.get_nowait, None):
        gen_config = GenerationConfig(
            max_new_tokens=max_new_tokens,
            temperature=1.0,
            top_p=0.8,
            top_k=1,
            ignore_eos=True,
            stop_token_ids=[],
        )
        try:
            async for _ in inst.async_stream_infer(
                session_id,
                input_ids=prompt_ids,
                gen_config=gen_config,
                sequence_start=True,
                sequence_end=True,
                stream_output=True,
            ):
                pass
        finally:
            await inst.async_end(session_id)
        pbar.update(1)
        session_id += concurrency


async def _run_inference(engine, requests: List[Tuple], concurrency: int,
                         tokenizer: Tokenizer) -> float:
    """Run all requests with fixed concurrency. Returns elapsed seconds."""
    req_queue: Queue = Queue()
    for prompt, _, max_new_tokens in requests:
        prompt_ids = tokenizer.encode(prompt)
        req_queue.put((prompt_ids, max_new_tokens or 512))
    for _ in range(concurrency):
        req_queue.put(None)

    pbar = tqdm(total=len(requests), desc='  Requests')
    tasks = [
        _infer_session(engine, req_queue, i, concurrency, pbar)
        for i in range(concurrency)
    ]
    t0 = time.perf_counter()
    await asyncio.gather(*tasks)
    elapsed = time.perf_counter() - t0
    pbar.close()
    return elapsed


def _collect_hist_stats(chunk_size: int) -> Optional[Dict]:
    """Read the global mask/unmask histogram and compute stats."""
    try:
        from lmdeploy.pytorch.models.sdar import (
            get_dllm_mask_unmasked_pairs_hist,
            compute_dllm_mask_unmasked_pairs_stats,
        )
    except ImportError:
        return None

    hist = get_dllm_mask_unmasked_pairs_hist()
    if not hist:
        return None

    stats = compute_dllm_mask_unmasked_pairs_stats(hist)
    counts_serializable = {f'{k[0]},{k[1]}': v for k, v in sorted(hist.items())}
    return {
        'chunk_size': chunk_size,
        'mask_unmask_pairs': {
            'counts': counts_serializable,
            'stats': stats,
        },
    }


def _clear_hist() -> None:
    try:
        from lmdeploy.pytorch.models.sdar import clear_dllm_mask_unmasked_pairs_log
        clear_dllm_mask_unmasked_pairs_log()
    except ImportError:
        pass


def _profile_chunk_size(
    model_path: str,
    chunk_size: int,
    requests: List[Tuple],
    concurrency: int,
    tp: int,
    block_length: int,
    tokenizer: Tokenizer,
    raw_dir: Path,
) -> Optional[float]:
    """Run inference for one chunk size; return unmasked_mean or None."""
    import gc
    import torch

    _clear_hist()

    engine = _create_engine(model_path, chunk_size, concurrency, tp, block_length)
    try:
        elapsed = asyncio.run(_run_inference(engine, requests, concurrency, tokenizer))
    finally:
        engine.close()
        del engine
        gc.collect()
        torch.cuda.empty_cache()

    payload = _collect_hist_stats(chunk_size)
    if payload is None:
        print(f'  WARNING: No mask/unmask histogram collected for chunk_size={chunk_size}.',
              file=sys.stderr)
        return None

    stats = payload['mask_unmask_pairs']['stats']
    unmasked_mean = stats.get('unmasked_mean')
    mask_mean = stats.get('mask_processed_mean')
    print(f'  chunk={chunk_size:<3}  unmasked_mean={unmasked_mean:.4f}'
          f'  mask_processed_mean={mask_mean:.4f}'
          f'  elapsed={elapsed:.1f}s')

    # Save per-chunk JSON for inspection
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_path = raw_dir / f'forward_pass_records_chunk_{chunk_size}.json'
    with open(raw_path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2)

    _clear_hist()
    return unmasked_mean


def _build_and_save(points: Dict[int, float], output_path: Path,
                    raw_dir: Path) -> None:
    sys.path.insert(0, str(_REPO_ROOT))
    from scheduler.estimators import build_unmask_estimator_artifact

    artifact = build_unmask_estimator_artifact(
        output_path=output_path,
        points=points,
    )
    print(f'\n{"Unmask estimator":=^60}')
    print(f'  Source points  : {len(artifact.get("source_points", []))}')
    print(f'  Dense values   : {len(artifact.get("values", []))}')
    print(f'  Raw records    : {raw_dir}')
    print(f'  Artifact saved : {output_path}')
    print('=' * 60)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build the unmask estimator for the elastic scheduler.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument('model', help='Model path or HuggingFace repo ID.')
    parser.add_argument(
        '--chunk-sizes', type=int, nargs='+', default=DEFAULT_CHUNK_SIZES,
        metavar='N',
        help=f'Chunk sizes to profile. Default: {DEFAULT_CHUNK_SIZES}')
    parser.add_argument(
        '--dataset', default=DEFAULT_DATASET,
        help=f'Dataset path or HuggingFace ID. Default: ShareGPT.')
    parser.add_argument(
        '--num-prompts', type=int, default=DEFAULT_NUM_PROMPTS,
        help=f'Prompts to sample per chunk size. Default: {DEFAULT_NUM_PROMPTS}.')
    parser.add_argument(
        '--concurrency', type=int, default=DEFAULT_CONCURRENCY,
        help=f'Concurrent requests. Default: {DEFAULT_CONCURRENCY}.')
    parser.add_argument(
        '--block-length', type=int, default=DEFAULT_BLOCK_LENGTH,
        help=f'Diffusion block length. Default: {DEFAULT_BLOCK_LENGTH}.')
    parser.add_argument(
        '--tp', type=int, default=1,
        help='Tensor parallelism degree. Default: 1.')
    parser.add_argument(
        '--output-dir', default=DEFAULT_OUTPUT_DIR,
        help=f'Output directory for the artifact. Default: {DEFAULT_OUTPUT_DIR}.')
    return parser.parse_args()


def main() -> None:
    uvloop.install()
    args = parse_args()
    model_key = _model_key(args.model)
    output_dir = Path(args.output_dir)
    artifact_path = output_dir / f'unmask_{model_key}_sharegpt.json'
    raw_dir = output_dir / f'unmask_raw_{model_key}_sharegpt'

    print('=========================================')
    print('Unmask estimator profiling')
    print(f'  Model          : {args.model}')
    print(f'  Model key      : {model_key}')
    print(f'  Chunk sizes    : {args.chunk_sizes}')
    print(f'  Dataset        : {args.dataset}')
    print(f'  Prompts/chunk  : {args.num_prompts}')
    print(f'  Concurrency    : {args.concurrency}')
    print(f'  Artifact       : {artifact_path}')
    print('=========================================')

    lmdeploy_tokenizer = Tokenizer(args.model)
    hf_tokenizer = AutoTokenizer.from_pretrained(args.model)

    print(f'\nLoading {args.num_prompts} prompts from dataset ...')
    requests = sample_requests(
        args.dataset,
        args.num_prompts,
        hf_tokenizer,
        dataset_format='sharegpt',
        include_output_len=True,
        seed=0,
    )
    print(f'Loaded {len(requests)} prompts.')

    points: Dict[int, float] = {0: 0.0}

    for chunk_size in args.chunk_sizes:
        print(f'\n=== Chunk size: {chunk_size} ===')
        unmasked_mean = _profile_chunk_size(
            args.model, chunk_size, requests, args.concurrency,
            args.tp, args.block_length, lmdeploy_tokenizer, raw_dir)
        if unmasked_mean is not None:
            points[chunk_size] = unmasked_mean

    if len(points) <= 1:
        print('ERROR: No unmask data collected. '
              'Check that enable_forward_pass_profiling is supported.', file=sys.stderr)
        sys.exit(1)

    output_dir.mkdir(parents=True, exist_ok=True)
    _build_and_save(points, artifact_path, raw_dir)


if __name__ == '__main__':
    main()
