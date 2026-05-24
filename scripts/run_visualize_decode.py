#!/usr/bin/env python3
"""Visualize the chunked decoding process on one dataset sample.

Runs one inference with step tracing enabled, then renders a heatmap where
rows are decode steps and columns are token positions. Each cell shows
whether a token was part of the active chunk (orange = mask token waiting,
red = mask token decoded this step, blue = non-mask / prompt token).

Output (all saved to --output-dir):
  <stem>.json           raw step-trace data
  <stem>_grid.png       step × position heatmap
  <stem>_decoded.txt    per-position decoded tokens, sorted by position

Supported models: SDAR (e.g. JetLM/SDAR-8B-Chat-b32)
                  LLaDA 2.0 (e.g. inclusionAI/LLaDA2.0-mini)

Examples
--------
# GSM8K sample 0, default chunk size
python scripts/run_visualize_decode.py JetLM/SDAR-8B-Chat-b32

# Different dataset and sample
python scripts/run_visualize_decode.py JetLM/SDAR-8B-Chat-b32 humaneval --sample-index 3

# Smaller chunk size
python scripts/run_visualize_decode.py JetLM/SDAR-8B-Chat-b32 gsm8k --chunk-size 16

# LLaDA 2.0 with extended window
python scripts/run_visualize_decode.py inclusionAI/LLaDA2.0-mini gsm8k --extended-window
"""
import argparse
import asyncio
import enum
import json
import os
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

try:
    from dataset_utils import sample_requests
except ImportError:
    from scripts.dataset_utils import sample_requests

from lmdeploy.messages import DLLMStepTrace, GenerationConfig, PytorchEngineConfig
from lmdeploy.tokenizer import Tokenizer
from lmdeploy.utils import get_logger

get_logger('lmdeploy').setLevel('ERROR')
os.environ['TM_LOG_LEVEL'] = 'ERROR'

# Dataset alias → HuggingFace path / dataset key
DATASET_ALIASES: Dict[str, str] = {
    'gsm8k':     'gsm8k_gen',
    'humaneval': 'humaneval_gen',
    'mbpp':      'sanitized_mbpp_gen',
}

DEFAULT_BLOCK_LENGTH = 32

# ---------------------------------------------------------------------------
# Grid cell types and colors
# ---------------------------------------------------------------------------
_CELL_EMPTY       = 0  # not in this step's active chunk
_CELL_NON_MASK    = 1  # non-mask (prompt) token processed
_CELL_MASK_WAIT   = 2  # mask token in chunk, not decoded yet
_CELL_MASK_DECODE = 3  # mask token decoded this step

_CELL_COLORS = ['#ffffff', '#4c78a8', '#f2cf5b', '#e45756']
_CELL_LABELS = {
    _CELL_NON_MASK:    'non-mask token (prompt)',
    _CELL_MASK_WAIT:   'mask token in chunk, waiting',
    _CELL_MASK_DECODE: 'mask token decoded this step',
}


# ---------------------------------------------------------------------------
# Inference engine with step tracing
# ---------------------------------------------------------------------------

class _TraceEngine:

    def __init__(self, model_path: str, engine_config: PytorchEngineConfig):
        self.model_path = model_path
        self.tokenizer = Tokenizer(model_path)

        from lmdeploy.model import ChatTemplateConfig, MODELS
        chat_name = 'base'
        for name, cls in MODELS.module_dict.items():
            if cls.match(model_path):
                chat_name = name
                break
        self.chat_template_name = chat_name
        self.chat_config = ChatTemplateConfig(model_name=chat_name, model_path=model_path)

        from lmdeploy.pytorch.engine import Engine as PytorchEngine
        self.engine = PytorchEngine.from_pretrained(model_path, engine_config=engine_config)

    def format_prompt(self, raw_prompt: str) -> str:
        """Apply chat template via HuggingFace to match the evaluation pipeline."""
        hf_tok = self.tokenizer.model.model
        messages = [{'role': 'user', 'content': raw_prompt}]
        text = hf_tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        bos = getattr(hf_tok, 'bos_token', None)
        if bos and text.startswith(bos):
            text = text[len(bos):]
        return text

    def load_sample(self, dataset_path: str, index: int) -> Tuple[str, int]:
        requests = sample_requests(
            dataset_path=dataset_path,
            num_requests=index + 1,
            tokenizer=self.tokenizer.model.model,
            output_len_model=self.model_path,
            chat_template=None,  # applied separately via format_prompt
            include_output_len=True,
            repeat=False,
            sort=False,
            print_length_stats=False,
        )
        if len(requests) <= index:
            raise IndexError(
                f'Sample {index} not found in {dataset_path!r} '
                f'(only {len(requests)} samples available).')
        raw_prompt, _, output_len = requests[index]
        return raw_prompt, int(output_len or 0)

    def _tok_strings(self, ids: List[int]) -> List[str]:
        return [self.tokenizer.decode([t], skip_special_tokens=False) for t in ids]

    def _trace_to_dict(self, trace: DLLMStepTrace) -> Dict[str, Any]:
        data = asdict(trace)
        for seq in data['sequences']:
            seq['row_token_text']      = self._tok_strings(seq['row_token_ids'])
            seq['forward_token_text']  = self._tok_strings(seq['forward_token_ids'])
            seq['sampled_token_text']  = self._tok_strings(seq['sampled_token_ids'])
            seq['unmasked_token_text'] = self._tok_strings(seq['unmasked_token_ids'])
        return data

    async def run(self, prompt: str, max_new_tokens: int) -> Dict[str, Any]:
        model_inst = self.engine.create_instance()
        input_ids = self.tokenizer(prompt).input_ids
        generator = model_inst.async_stream_infer(
            0,
            input_ids=input_ids,
            gen_config=GenerationConfig(
                max_new_tokens=max_new_tokens,
                min_new_tokens=1,
                temperature=1.0,
                top_p=1.0,
                top_k=0,
                stop_token_ids=[self.tokenizer.eos_token_id],
            ),
            sequence_start=True,
            sequence_end=True,
            stream_output=True,
        )
        generated_ids: List[int] = []
        step_traces: List[DLLMStepTrace] = []
        try:
            async for outputs in generator:
                generated_ids.extend(outputs.token_ids)
                if outputs.req_metrics and outputs.req_metrics.dllm_step_traces:
                    for trace in outputs.req_metrics.dllm_step_traces:
                        trace.step_index = len(step_traces)
                        step_traces.append(trace)
        finally:
            await generator.aclose()
            await model_inst.async_end(0)

        prompt_ids = list(input_ids)
        return dict(
            prompt=prompt,
            prompt_token_ids=prompt_ids,
            prompt_token_text=self._tok_strings(prompt_ids),
            generated_token_ids=generated_ids,
            generated_text=self.tokenizer.decode(generated_ids, skip_special_tokens=False),
            step_traces=[self._trace_to_dict(t) for t in step_traces],
        )


# ---------------------------------------------------------------------------
# Grid construction
# ---------------------------------------------------------------------------

def _find_mask_token_ids(payload: Dict) -> Set[int]:
    """Detect mask token IDs by looking for '<|MASK|>' / '<|mask|>' text tokens."""
    mask_texts = {'<|MASK|>', '<|mask|>'}
    ids: Set[int] = set()
    trace = payload.get('trace', {})
    for tid, txt in zip(trace.get('prompt_token_ids', []), trace.get('prompt_token_text', [])):
        if txt in mask_texts:
            ids.add(int(tid))
    for step in trace.get('step_traces', []):
        for seq in step.get('sequences', []):
            for id_key, txt_key in (('row_token_ids', 'row_token_text'),
                                    ('forward_token_ids', 'forward_token_text'),
                                    ('sampled_token_ids', 'sampled_token_text')):
                for tid, txt in zip(seq.get(id_key, []), seq.get(txt_key, [])):
                    if txt in mask_texts:
                        ids.add(int(tid))
    return ids


def _build_grid(step_traces: List[Dict], mask_ids: Set[int]) -> np.ndarray:
    max_pos = -1
    for step in step_traces:
        for seq in step.get('sequences', []):
            for key in ('forward_positions_abs', 'unmasked_positions_abs'):
                pos_list = seq.get(key, [])
                if pos_list:
                    max_pos = max(max_pos, max(int(p) for p in pos_list))

    width = max_pos + 1 if max_pos >= 0 else 0
    grid = np.zeros((len(step_traces), width), dtype=np.uint8)

    for step_idx, step in enumerate(step_traces):
        for seq in step.get('sequences', []):
            decoded = {int(p) for p in seq.get('unmasked_positions_abs', [])}
            for pos, tid in zip(seq.get('forward_positions_abs', []),
                                seq.get('forward_token_ids', [])):
                pos, tid = int(pos), int(tid)
                if pos in decoded:
                    grid[step_idx, pos] = _CELL_MASK_DECODE
                elif tid in mask_ids:
                    grid[step_idx, pos] = _CELL_MASK_WAIT
                else:
                    grid[step_idx, pos] = _CELL_NON_MASK
    return grid


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def _render_grid(grid: np.ndarray, title: str, block_length: int) -> plt.Figure:
    height, width = grid.shape
    fig_w = max(12, min(30, width * 0.18))
    fig_h = max(6, min(28, height * 0.18))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), constrained_layout=True)

    cmap = ListedColormap(_CELL_COLORS)
    ax.imshow(grid, aspect='auto', interpolation='nearest', cmap=cmap,
              vmin=0, vmax=len(_CELL_COLORS) - 1, origin='upper')
    ax.set_title(title, pad=10)
    ax.set_xlabel('Token position')
    ax.set_ylabel('Decode step')

    def _tick_step(n: int, breakpoints: List[Tuple[int, int]]) -> int:
        for threshold, step in breakpoints:
            if n <= threshold:
                return step
        return breakpoints[-1][1]

    xtick = _tick_step(width,  [(64, 4), (160, 8), (320, 16), (10**9, 32)])
    ytick = _tick_step(height, [(40, 1), (120, 5), (240, 10), (10**9, 20)])

    xs = list(range(0, width, xtick))
    if width > 0 and xs[-1] != width - 1:
        xs.append(width - 1)
    ax.set_xticks(xs)

    ys = list(range(0, height, ytick))
    if height > 0 and ys[-1] != height - 1:
        ys.append(height - 1)
    ax.set_yticks(ys)

    ax.set_xlim(-0.5, max(width - 0.5, 0.5))
    ax.set_ylim(height - 0.5, -0.5)

    # Dashed vertical lines at block boundaries
    for boundary in range(block_length, width, block_length):
        ax.axvline(boundary - 0.5, color='#666666', linestyle='--', linewidth=0.8, alpha=0.7)

    legend_handles = [
        Patch(facecolor=_CELL_COLORS[cid], edgecolor='none', label=lbl)
        for cid, lbl in _CELL_LABELS.items()
    ]
    ax.legend(handles=legend_handles, loc='upper left',
              bbox_to_anchor=(1.01, 1.0), borderaxespad=0.0)
    return fig


def _decoded_tokens_text(payload: Dict) -> str:
    step_traces = payload.get('trace', {}).get('step_traces', [])
    points: List[Tuple[int, int, int, str]] = []
    for step_idx, step in enumerate(step_traces):
        for seq in step.get('sequences', []):
            for pos, tid, txt in zip(seq.get('unmasked_positions_abs', []),
                                     seq.get('unmasked_token_ids', []),
                                     seq.get('unmasked_token_text', [])):
                points.append((int(pos), step_idx, int(tid), str(txt)))
    points.sort()

    generated_text = payload.get('trace', {}).get('generated_text', '')
    lines = ['# Decoded tokens (sorted by position)', '']
    for i, (pos, step, _, txt) in enumerate(points):
        escaped = txt.replace('\n', '\\n').replace('\t', '\\t')
        lines.append(f'{i:04d} | pos={pos:>4} | step={step:>4} | {escaped}')
    lines += ['', '# Generated text', '', generated_text, '']
    return '\n'.join(lines)


# ---------------------------------------------------------------------------
# CLI and main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Visualize chunked decoding on one dataset sample.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument('model',
                        help='Model path or HuggingFace repo ID.')
    parser.add_argument('dataset',
                        choices=list(DATASET_ALIASES),
                        nargs='?',
                        default='gsm8k',
                        help='Dataset alias. Default: gsm8k.')
    parser.add_argument('--sample-index', '-i', type=int, default=0,
                        help='Dataset sample index to trace. Default: 0.')
    parser.add_argument('--chunk-size', type=int, default=32,
                        help='Chunked-decode chunk size. Default: 32.')
    parser.add_argument('--extended-window', action='store_true',
                        help='Enable extended decoding window.')
    parser.add_argument('--block-length', type=int, default=DEFAULT_BLOCK_LENGTH,
                        help=f'Diffusion block length. Default: {DEFAULT_BLOCK_LENGTH}.')
    parser.add_argument('--max-new-tokens', type=int, default=None,
                        help='Override max output tokens (default: from dataset reference).')
    parser.add_argument('--tp', type=int, default=1,
                        help='Tensor parallelism degree. Default: 1.')
    parser.add_argument('--output-dir', default='output/decode_trace',
                        help='Directory for all outputs. Default: output/decode_trace.')
    return parser.parse_args()


def _json_default(obj: Any) -> str:
    if isinstance(obj, enum.Enum):
        return obj.name
    return str(obj)


async def _main_async(args: argparse.Namespace) -> None:
    dataset_path = DATASET_ALIASES[args.dataset]
    ext_size = 32 if args.extended_window else 0
    effective_ext = ext_size if (args.chunk_size >= 1 and ext_size > 0) else 0

    engine_config = PytorchEngineConfig(
        cache_max_entry_count=0.9,
        max_batch_size=1,
        tp=args.tp,
        eager_mode=True,
        enable_prefix_caching=False,
        dllm_block_length=args.block_length,
        dllm_denoising_steps=args.block_length,
        dllm_confidence_threshold=0.9,
        dllm_enable_delayed_cache=True,
        dllm_trace=True,
        dllm_chunked_decode_enabled=True,
        dllm_chunk_size=args.chunk_size,
        dllm_extended_window_chunk_size=effective_ext,
        dllm_extended_window_max_chunk_size=effective_ext,
        max_prefill_token_num=max(args.block_length, 8192),
    )

    engine = _TraceEngine(args.model, engine_config)
    raw_prompt, ref_output_len = engine.load_sample(dataset_path, args.sample_index)
    prompt = engine.format_prompt(raw_prompt)
    prompt_len = len(engine.tokenizer(prompt).input_ids)
    max_new_tokens = args.max_new_tokens or ref_output_len
    if max_new_tokens <= 0:
        raise ValueError('Cannot determine output length — pass --max-new-tokens explicitly.')

    print(f'Dataset          : {args.dataset}  (sample {args.sample_index})')
    print(f'Prompt tokens    : {prompt_len}')
    print(f'Max output tokens: {max_new_tokens}')
    print(f'Chunk size       : {args.chunk_size}')
    print(f'Extended window  : {"enabled (32)" if args.extended_window else "disabled"}')
    print('Running inference ...')

    result = await engine.run(prompt, max_new_tokens)
    n_generated = len(result['generated_token_ids'])
    n_steps = len(result['step_traces'])
    print(f'Generated tokens : {n_generated}')
    print(f'Decode steps     : {n_steps}')

    # Build output paths
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mode_tag = f'chunk{args.chunk_size}' + ('_extwin' if args.extended_window else '')
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    stem = f'{args.dataset}_{mode_tag}_sample{args.sample_index}_{timestamp}'
    json_path    = out_dir / f'{stem}.json'
    grid_path    = out_dir / f'{stem}_grid.png'
    decoded_path = out_dir / f'{stem}_decoded.txt'

    # Save raw trace JSON
    payload = dict(
        model=args.model,
        dataset=args.dataset,
        sample_index=args.sample_index,
        chunk_size=args.chunk_size,
        block_length=args.block_length,
        extended_window=args.extended_window,
        prompt_len=prompt_len,
        max_new_tokens=max_new_tokens,
        trace=result,
    )
    json_path.write_text(json.dumps(payload, indent=2, default=_json_default), encoding='utf-8')

    # Build and save heatmap
    mask_ids = _find_mask_token_ids(payload)
    grid = _build_grid(result['step_traces'], mask_ids)
    if grid.shape[1] == 0:
        print('[WARN] No token positions found in trace — grid skipped.')
    else:
        model_tag = args.model.split('/')[-1]
        title = (f'Chunked decode | {args.dataset} sample {args.sample_index} | '
                 f'chunk={args.chunk_size} | {model_tag}')
        fig = _render_grid(grid, title, args.block_length)
        fig.savefig(grid_path, dpi=200, bbox_inches='tight')
        plt.close(fig)

    # Save per-position decoded tokens
    decoded_path.write_text(_decoded_tokens_text(payload), encoding='utf-8')

    print()
    print(f'JSON trace    → {json_path}')
    print(f'Grid image    → {grid_path}')
    print(f'Decoded text  → {decoded_path}')
    if grid.shape[1] > 0:
        print(f'Grid size     : {n_steps} steps × {grid.shape[1]} positions')


def main() -> None:
    args = parse_args()
    asyncio.run(_main_async(args))


if __name__ == '__main__':
    main()
