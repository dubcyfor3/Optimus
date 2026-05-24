# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
import json
import re
import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, fields
from pathlib import Path
from multiprocessing.reduction import ForkingPickler
from os import getenv
from typing import Any, Dict, List, Optional

import numpy as np
import pybase64
import torch
import torch.distributed as dist
from torch.profiler import ProfilerActivity, profile, record_function

from lmdeploy.messages import DLLMSequenceTrace, DLLMStepTrace, ForwardPassRecord
from lmdeploy.pytorch.consts import DLLM_MASKED, DLLM_META_PROCESSED_TOKENS, DLLM_UNMASKED
from lmdeploy.pytorch.disagg.config import EngineRole
from lmdeploy.pytorch.utils import wait_for_async_tasks
from lmdeploy.serve.openai.protocol import UpdateParamsRequest
from lmdeploy.tokenizer import Tokenizer
from lmdeploy.utils import FlattenedTensorBucket, FlattenedTensorMetadata, get_logger

from ..backends import get_backend
from ..config import BackendConfig, CacheConfig, MiscConfig, ModelConfig, SpecDecodeConfig
from ..devices import DeviceContext, get_device_manager
from ..distributed import DistContext, get_dist_manager
from ..model_inputs import ModelInputs, step_ctx_manager
from ..models.patch import BuildModelContext, add_adapters, build_patched_model, update_custom_module_map
from ..spec_decode import build_spec_agent
from ..strategies import build_strategy_factory
from ..strategies.base.model_agent import ExtraInputs, ExtraOutputs, StoppingCriteria
from ..utils import get_gpu_memory, monkey_patch_hf_modules_cache
from ..weight_loader.model_weight_loader import ModelWeightLoader, load_model_weights
from .cache_engine import CacheEngine, StateCacheEngine
from .guided_process import GuidedDecodingManager
from .logits_process import FusedLogitsProcessor, SamplingInputs

logger = get_logger('lmdeploy')


def _reshape_dllm_masks_for_stats(inputs: ModelInputs, old_dllm_mask: torch.Tensor,
                                  new_dllm_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Reshape flattened DLLM masks into per-sequence rows for profiling stats."""
    batch_size = int(inputs.seq_length.numel()) if inputs.seq_length is not None else 0
    if batch_size <= 0:
        batch_size = 1
    total = int(old_dllm_mask.numel())
    row_width = max(1, total // batch_size)
    if row_width * batch_size != total or new_dllm_mask.numel() != total:
        raise ValueError(
            f'Invalid DLLM mask shape for stats: old={tuple(old_dllm_mask.shape)} '
            f'new={tuple(new_dllm_mask.shape)} batch_size={batch_size}')
    return old_dllm_mask.view(batch_size, row_width), new_dllm_mask.view(batch_size, row_width)


def _build_step_trace(inputs: ModelInputs, phase: str, old_dllm_mask: Optional[torch.Tensor] = None,
                      new_dllm_mask: Optional[torch.Tensor] = None,
                      sampled_token_ids: Optional[torch.Tensor] = None) -> DLLMStepTrace:
    """Build a per-step prefill/decode trace from the model inputs."""
    seq_lens = inputs.seq_length.tolist()
    history_lengths = inputs.history_lengths.tolist()
    proc_q_lens = inputs.processing_q_lens.tolist() if inputs.processing_q_lens is not None else seq_lens
    proc_indices_flat = inputs.processing_indices.tolist() if inputs.processing_indices is not None else None

    input_rows = inputs.input_ids.view(-1).tolist()
    sampled_flat = sampled_token_ids.view(-1).tolist() if sampled_token_ids is not None else []
    old_mask_rows = old_dllm_mask.view(-1).tolist() if old_dllm_mask is not None else None
    new_mask_rows = new_dllm_mask.view(-1).tolist() if new_dllm_mask is not None else None

    total_row_tokens = sum(seq_lens)
    if len(sampled_flat) == total_row_tokens:
        sampled_mode = 'row'
    elif len(sampled_flat) == len(seq_lens):
        sampled_mode = 'per_seq'
    else:
        sampled_mode = 'other'

    seq_offset = 0
    proc_offset = 0
    sequences: List[DLLMSequenceTrace] = []
    for batch_index, row_width in enumerate(seq_lens):
        row_token_ids = input_rows[seq_offset:seq_offset + row_width]
        if sampled_mode == 'row':
            sampled_row = sampled_flat[seq_offset:seq_offset + row_width]
        elif sampled_mode == 'per_seq':
            sampled_row = [sampled_flat[batch_index]]
        elif sampled_mode == 'other' and batch_index == 0:
            sampled_row = sampled_flat
        else:
            sampled_row = []
        old_mask_row = None if old_mask_rows is None else old_mask_rows[seq_offset:seq_offset + row_width]
        new_mask_row = None if new_mask_rows is None else new_mask_rows[seq_offset:seq_offset + row_width]

        q_len = int(proc_q_lens[batch_index]) if batch_index < len(proc_q_lens) else row_width
        if proc_indices_flat is None:
            forward_local = list(range(q_len))
        else:
            forward_local = proc_indices_flat[proc_offset:proc_offset + q_len]
        proc_offset += q_len

        base_abs = int(history_lengths[batch_index])
        forward_abs = [base_abs + pos for pos in forward_local]
        forward_token_ids = [row_token_ids[pos] for pos in forward_local if 0 <= pos < len(row_token_ids)]

        unmasked_local: List[int] = []
        unmasked_abs: List[int] = []
        unmasked_token_ids: List[int] = []
        if old_mask_row is not None and new_mask_row is not None:
            for pos, (old_val, new_val) in enumerate(zip(old_mask_row, new_mask_row)):
                if old_val == DLLM_MASKED and new_val == DLLM_UNMASKED:
                    unmasked_local.append(pos)
                    unmasked_abs.append(base_abs + pos)
                    if pos < len(sampled_row):
                        unmasked_token_ids.append(sampled_row[pos])

        sequences.append(
            DLLMSequenceTrace(
                batch_index=batch_index,
                history_length=base_abs,
                row_width=row_width,
                row_token_ids=row_token_ids,
                dllm_mask_before=old_mask_row,
                dllm_mask_after=new_mask_row,
                forward_positions_local=forward_local,
                forward_positions_abs=forward_abs,
                forward_token_ids=forward_token_ids,
                sampled_token_ids=sampled_row,
                unmasked_positions_local=unmasked_local,
                unmasked_positions_abs=unmasked_abs,
                unmasked_token_ids=unmasked_token_ids,
            ))
        seq_offset += row_width

    return DLLMStepTrace(phase=phase, is_decoding=inputs.is_decoding, sequences=sequences)


@dataclass
class BatchedLogProbs:
    vals: torch.Tensor
    indices: torch.Tensor

    def to_cpu(self):
        """To cpu."""
        return BatchedLogProbs(vals=self.vals.cpu(), indices=self.indices.cpu())

    def to_numpy(self):
        """To numpy."""
        if self.vals.dtype == torch.bfloat16:
            np_vals = self.vals
        else:
            np_vals = self.vals.detach().numpy()
        return BatchedLogProbs(vals=np_vals, indices=self.indices.detach().numpy())

    def to_tensor(self):
        """To tensor."""
        if isinstance(self.vals, torch.Tensor):
            vals = self.vals
        else:
            vals = torch.from_numpy(self.vals)
        return BatchedLogProbs(vals=vals, indices=torch.from_numpy(self.indices))


@dataclass
class BatchedOutputs:
    next_token_ids: torch.Tensor
    stopped: torch.Tensor
    stop_pos: Optional[torch.Tensor] = None
    logits: Optional[torch.Tensor] = None
    model_metas: List[Dict[str, Any]] = None
    logprobs: Optional[BatchedLogProbs] = None
    new_token_timestamp: int = 0
    extra_outputs: Optional[ExtraOutputs] = None
    all_routed_experts: Optional[torch.Tensor] = None
    forward_pass_record: Optional[ForwardPassRecord] = None
    # Decode-phase only: tensor([total_tokens, batch_size]) for this forward.
    decode_forward_tokens: Optional[torch.Tensor] = None
    # Decode-phase only: tensor([total_output_token_count, batch_size]) before stop-pos trimming.
    decode_output_token_counts: Optional[torch.Tensor] = None
    # Decode-phase only: scalar tensor total_unmasked_token_count before stop-pos trimming.
    decode_unmasked_token_counts: Optional[torch.Tensor] = None
    dllm_step_trace: Optional[DLLMStepTrace] = None

    def to_cpu(self):
        """To cpu."""
        out = dict()
        for f in fields(self):
            k = f.name
            v = getattr(self, k)
            if isinstance(v, torch.Tensor):
                v = v.cpu()
            elif hasattr(v, 'to_cpu'):
                v = v.to_cpu()
            out[k] = v
        return BatchedOutputs(**out)

    def to_numpy(self):
        """To numpy."""
        out = dict()
        for f in fields(self):
            k = f.name
            v = getattr(self, k)
            if isinstance(v, torch.Tensor) and v.dtype != torch.bfloat16:
                v = v.detach().numpy()
            elif hasattr(v, 'to_numpy'):
                v = v.to_numpy()
            out[k] = v
        return BatchedOutputs(**out)

    def to_tensor(self):
        """To tensor."""
        out = dict()
        for f in fields(self):
            k = f.name
            v = getattr(self, k)
            if isinstance(v, np.ndarray):
                v = torch.from_numpy(v)
            elif hasattr(v, 'to_tensor'):
                v = v.to_tensor()
            out[k] = v
        return BatchedOutputs(**out)


class AgentProfiler:

    def __init__(self, dist_ctx: DistContext, stream: torch.Stream):
        from lmdeploy.pytorch import envs
        self.rank = dist_ctx.rank
        self.dp_rank = dist_ctx.dp_rank
        self.dp = dist_ctx.dist_config.dp
        self.stream = stream
        self.profiler = None
        self.name = f'rank[{self.rank}]'

        self.delay = envs.torch_profile_delay
        self.duration = envs.torch_profile_duration

        self.profiler = self._build_profiler()
        self.prefix = envs.torch_profile_output_prefix
        self._task = None
        self._started = False
        if self.dp > 1 and self.duration < 0 and self.profiler is not None:
            logger.warning('Do not support duration<=0 for dp > 1.')
            self.profiler = None

    def _build_profiler(self):
        from lmdeploy.pytorch import envs
        activities = []
        if envs.torch_profile_cpu:
            activities.append(ProfilerActivity.CPU)
        if envs.torch_profile_cuda:
            activities.append(ProfilerActivity.CUDA)
        if len(activities) > 0:
            logger.warning(f'Profiler start on {self.name}. '
                           'Please Note that profiling might harm performance.')
            profiler = profile(activities=activities)
            return profiler
        else:
            return None

    def dump(self):
        """Dump profile result."""
        if self.profiler is None:
            return

        if not self._started:
            logger.warning(f'Profiler {self.name} not started, skip dump.')
            return

        try:
            self.profiler.stop()
            rank = self.rank
            dump_path = f'{self.prefix}{rank}.json'
            self.profiler.export_chrome_trace(dump_path)
            logger.warning(f'Profiler {self.name} dump to {dump_path}.')
        except Exception as e:
            logger.error(f'Failed to dump profile {self.name} result: {e}')
        finally:
            self.profiler = None

    async def profile_task(self):
        """Profile task."""
        if self.profiler is None:
            return

        # start profiler with delay
        await asyncio.sleep(self.delay)
        self.profiler.start()
        self._started = True

        if self.duration <= 0:
            return

        # dump profiler
        await asyncio.sleep(self.duration)
        self.dump()

    def create_task(self):
        """Create task."""
        event_loop = asyncio.get_event_loop()
        self._task = event_loop.create_task(self.profile_task())


def msg_with_rank(rank: int, msg: str):
    """Return message with rank."""
    return f'rank[{rank}] - {msg}'


def cache_swapping(cache_engine: CacheEngine, swap_in_map: dict, swap_out_map: dict):
    """Perform cache swapping."""
    issued_cache_op = False
    swap_in_map = swap_in_map or dict()
    swap_out_map = swap_out_map or dict()
    if len(swap_in_map) > 0:
        cache_engine.swap_in(swap_in_map)
        issued_cache_op = True
    if len(swap_out_map) > 0:
        cache_engine.swap_out(swap_out_map)
        issued_cache_op = True

    if issued_cache_op:
        cache_engine.events.wait()


@torch.inference_mode()
def model_forward(
    model: torch.nn.Module,
    inputs: ModelInputs,
    cache_engine: CacheEngine,
    state_cache_engine: StateCacheEngine,
    stream: torch.cuda.Stream = None,
):
    """Perform model forward."""
    stream = stream or torch.cuda.current_stream()
    with torch.cuda.stream(stream), step_ctx_manager(model.ctx_mgr):
        # forward
        ctx_mgr = model.ctx_mgr
        context = ctx_mgr.build_context(
            inputs=inputs,
            model_config=cache_engine.model_config,
            cache_config=cache_engine.cache_config,
            kv_caches=cache_engine.gpu_cache,
            state_caches=state_cache_engine.state_caches,
            kv_quant_policy=cache_engine.cache_config.quant_policy,
        )

        with ctx_mgr.context(context):
            model_metas = model.update_model_metas(
                past_key_values=cache_engine.gpu_cache,
                context=context,
            )
            input_dict = model.prepare_inputs_for_generation(
                past_key_values=cache_engine.gpu_cache,
                context=context,
            )
            output = model(**input_dict)
            if not isinstance(output, Dict):
                output = dict(hidden_states=output)
            # InternVL-3.5-Flash will change the seqlen, model_metas during forward
            if context.model_metas is not None and context.model_metas[0] is not None:
                model_metas = context.model_metas
            if context.is_decoding and context.dllm_track:
                seq_lens = context.q_seqlens[:len(inputs.seq_length)]
                proc_counts = seq_lens.detach().to('cpu', dtype=torch.long).tolist()
                if model_metas is None:
                    model_metas = [None] * len(proc_counts)
                new_metas: List[Dict[str, Any]] = []
                for meta, proc in zip(model_metas, proc_counts):
                    entry = {} if meta is None else dict(meta)
                    entry[DLLM_META_PROCESSED_TOKENS] = proc
                    new_metas.append(entry)
                model_metas = new_metas
            output['model_metas'] = model_metas
            output['seq_length'] = context.q_seqlens[:len(inputs.seq_length)]
            # for draft model reuse
            output['position_ids'] = context.position_ids
            return output


def _try_to_cuda(val, non_blocking: bool = False):
    if val is None:
        return val
    elif isinstance(val, torch.Tensor):
        return val.cuda(non_blocking=non_blocking)
    elif hasattr(val, 'to_device'):
        return val.to_device('cuda', non_blocking=non_blocking)
    else:
        raise RuntimeError(f'Can not cast {type(val)} to cuda.')


class DistGatherScalar:
    """Distribute value gather."""

    def __init__(self, val, size: int, device: str = 'cpu', group: dist.ProcessGroup = None):
        self.val = val
        self.device = device
        self.group = group

        self.all_vals = torch.tensor([val] * size, device=device)
        self.worker = dist.all_gather_into_tensor(self.all_vals,
                                                  self.all_vals.new_tensor([val]),
                                                  group=group,
                                                  async_op=True)

    async def async_wait(self, timeout: float = 0.001):
        while not self.worker.is_completed():
            await asyncio.sleep(timeout)
        self.worker.wait()
        return self.all_vals


SwapMap = Dict[int, int]


class BaseModelAgent:
    """Base model agent.

    load model on local gpu

    Args:
        model_path (str): The hugging face model path.
        model_config (ModelConfig): The config of the model.
        cache_config (CacheConfig): The config of the cache info.
        trust_remote_code (bool): Trust remote code
    """

    def __init__(
        self,
        model_path: str,
        model_config: ModelConfig,
        cache_config: CacheConfig,
        backend_config: BackendConfig,
        misc_config: MiscConfig,
        dist_ctx: DistContext,
        device_ctx: DeviceContext,
        adapters: Dict[str, str] = None,
        specdecode_config: SpecDecodeConfig = None,
    ):

        self.model_config = model_config
        self.cache_config = cache_config
        # use raw tokenizer
        monkey_patch_hf_modules_cache()
        self.tokenizer = Tokenizer(model_path).model.model

        # asyncio
        self._pre_in_que = None
        self._in_que = None
        self._out_que = None
        self._background_task = None
        self._preprocess_task = None
        self.tasks = set()

        # cuda stream
        self.stream = torch.cuda.Stream()
        self.out_stream = torch.cuda.Stream()
        self.cache_stream = torch.cuda.Stream()

        self.dist_ctx = dist_ctx
        self.device_ctx = device_ctx

        device = 'cuda'
        self.backend_config = backend_config
        self.misc_config = misc_config
        self.dist_config = dist_ctx.dist_config
        rank = dist_ctx.rank

        self.model_path = model_path
        self.adapters = adapters
        self.device = device
        self.rank = rank

        tp = self.dist_config.tp
        world_size = self.dist_config.world_size
        self.tp = tp
        self.world_size = world_size
        self.need_output = rank % self.dist_config.attn_tp == 0
        self._decode_forward_counter: Counter[tuple[int, int]] = Counter()
        self._decode_forward_counter_flushed = False
        self._decode_counter_target_cache: Optional[tuple[Path, str, str]] = None
        self._decode_counter_target_checked = False

        self.patched_model = None
        self.cache_engine = None
        self.state_cache_engine = None
        self.profiler: AgentProfiler = None
        try:
            self.guided_decoding_manager = GuidedDecodingManager(self.tokenizer, model_config.vocab_size)
        except ValueError as e:
            logger.warning(f'Failed to create GuidedManager for tokenizer {type(self.tokenizer)}: {e}')
            self.guided_decoding_manager = None

        # microbatch
        self.enable_microbatch = self.dist_config.enable_microbatch
        self.enable_microbatch_prefill_batchsize_threshold = \
            int(getenv('ENABLE_MICROBATCH_PREFILL_BATCHSIZE_THRESHOLD', 2))
        self.enable_microbatch_prefill_token_threshold = \
            int(getenv('ENABLE_MICROBATCH_PREFILL_TOKEN_THRESHOLD', 2))
        self.enable_microbatch_decode_batchsize_threshold = \
            int(getenv('ENABLE_MICROBATCH_DECODE_BATCHSIZE_THRESHOLD', 2))

        # strategy
        self.strategy_factory = build_strategy_factory(model_config, misc_config, specdecode_config=specdecode_config)
        self.inputs_strategy = self.strategy_factory.build_model_inputs_strategy()
        self.agent_strategy = self.strategy_factory.build_model_agent_strategy()

        # spec decoding
        self.spec_agent = build_spec_agent(specdecode_config,
                                           backend_config,
                                           dist_ctx,
                                           self.inputs_strategy,
                                           self.agent_strategy,
                                           device=device)

    @contextmanager
    def all_context(self):
        device_mgr = get_device_manager()
        dist_mgr = get_dist_manager()
        with device_mgr.context(self.device_ctx), dist_mgr.context(self.dist_ctx):
            yield

    def _record_decode_forward_counter(self, total_tokens: int, batch_size: int) -> None:
        """Track decode-forward frequency directly at the source of truth."""
        if not self.need_output or self._decode_counter_target() is None:
            return
        total_tokens = int(total_tokens)
        batch_size = int(batch_size)
        if total_tokens <= 0 or batch_size <= 0:
            return
        self._decode_forward_counter[(total_tokens, batch_size)] += 1

    @staticmethod
    def _sanitize_scenario_name(scenario_name: Optional[str]) -> str:
        scenario_name = scenario_name or ''
        sanitized = re.sub(r'[^A-Za-z0-9._-]+', '_', scenario_name).strip('._-')
        return sanitized

    def _decode_counter_target(self) -> Optional[tuple[Path, str, str]]:
        """Resolve `scenario_name` into `(output_dir, raw_name, sanitized_name)`."""
        if self._decode_counter_target_checked:
            return self._decode_counter_target_cache

        self._decode_counter_target_checked = True
        scenario_name = getattr(self.misc_config, 'scenario_name', None)
        if scenario_name is None:
            return None

        scenario_name = str(scenario_name).strip()
        if not scenario_name:
            return None

        save_dir_raw, separator, raw_scenario_name = scenario_name.rpartition('/')
        if not separator or not save_dir_raw or not raw_scenario_name:
            logger.warning('Ignoring decode-forward counter scenario_name %r; expected "<save_dir>/<scenario_name>".',
                           scenario_name)
            return None

        sanitized_scenario_name = self._sanitize_scenario_name(raw_scenario_name)
        if not sanitized_scenario_name:
            logger.warning('Ignoring decode-forward counter scenario_name %r; scenario label became empty after '
                           'sanitization.', scenario_name)
            return None

        self._decode_counter_target_cache = (Path(save_dir_raw), raw_scenario_name, sanitized_scenario_name)
        return self._decode_counter_target_cache

    def flush_decode_forward_counter(self) -> Optional[Path]:
        """Write decode-forward frequency counts once per model-agent lifetime."""
        if self._decode_forward_counter_flushed:
            return None
        self._decode_forward_counter_flushed = True
        counter_target = self._decode_counter_target()
        if counter_target is None or not self._decode_forward_counter:
            return None

        output_dir, scenario_name, sanitized_scenario_name = counter_target
        timestamp_tag = time.strftime('%Y%m%d_%H%M%S')
        file_name = f'decode_forward_counter.{sanitized_scenario_name}.{timestamp_tag}.{time.time_ns()}.json'
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / file_name

        entries = [
            {
                'total_tokens': total_tokens,
                'batch_size': batch_size,
                'count': count,
            }
            for (total_tokens, batch_size), count in sorted(self._decode_forward_counter.items())
        ]
        payload = {
            'scenario_name': scenario_name,
            'sanitized_scenario_name': sanitized_scenario_name,
            'output_dir': str(output_dir),
            'timestamp': timestamp_tag,
            'timestamp_ns': time.time_ns(),
            'model_path': self.model_path,
            'rank': self.rank,
            'world_size': self.world_size,
            'unique_pairs': len(entries),
            'total_decode_forwards': sum(item['count'] for item in entries),
            'entries': entries,
        }

        output_path.write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')
        logger.info('Saved decode-forward counter to %s', output_path)
        return output_path

    def set_cache_config(self, cache_config: CacheConfig, spec_cache_config: CacheConfig = None):
        """Set all cache config."""
        self.cache_config = cache_config
        self.spec_agent.set_cache_config(spec_cache_config)

    def set_model_config(self, model_config: ModelConfig, spec_model_config: ModelConfig = None):
        """Set model config."""
        self.model_config = model_config
        self.spec_agent.set_model_config(spec_model_config)

    def get_free_mem(self):
        """Gather available memory."""
        with self.all_context():
            torch.cuda.empty_cache()
            gpu_mem_physical_free, _ = get_gpu_memory()
            return gpu_mem_physical_free

    def warmup(self):
        """warmup."""
        from lmdeploy.pytorch.envs import skip_warmup
        if skip_warmup:
            return

        with self.all_context(), torch.cuda.stream(self.stream):
            max_batches = self.cache_config.max_batches

            num_tokens = max_batches
            dp = self.dist_config.dp

            # warmup prefill
            inputs = self.inputs_strategy.make_dummy(max_batches,
                                                     is_decoding=False,
                                                     device='cuda',
                                                     vocab_size=self.model_config.vocab_size)
            if dp > 1:
                inputs.build_dp_meta()
            logger.debug('Warmup prefill start.')
            self._forward_impl(inputs)
            torch.cuda.synchronize()
            logger.debug('Warmup prefill done.')

            # warmup decoding(with cuda graph)
            capture_batch_sizes = self.patched_model.get_capture_batch_sizes()
            capture_batch_sizes = sorted(capture_batch_sizes, reverse=True)

            if self.cache_config.role == EngineRole.Prefill:
                # do not warmup decoding for prefill engine
                capture_batch_sizes = []
            for num_tokens in capture_batch_sizes:
                inputs = self.inputs_strategy.make_dummy(num_tokens,
                                                         is_decoding=True,
                                                         device='cuda',
                                                         vocab_size=self.model_config.vocab_size)
                if dp > 1:
                    inputs.build_dp_meta()
                logger.debug(f'Warmup decoding num_tokens={num_tokens} start.')
                self._forward_impl(inputs)
                torch.cuda.synchronize()
                logger.debug(f'Warmup decoding num_tokens={num_tokens} done.')

            # warmup draft model
            self.spec_agent.warmup(max_batches, self.model_config)

            # DLLM: clear processed-count telemetry before the first real inference.
            if self.model_config.model_paradigm == 'dllm':
                self._dllm_clear_processed_counts_before_next_forward = True

    def _slice_outs(self, inputs: torch.Tensor, seq_length: torch.LongTensor, is_decoding: bool = False):
        """Slice outputs."""
        return self.agent_strategy.slice_outputs(inputs, seq_length, is_decoding=is_decoding)

    def _postprocess_forward_output(self, output: dict, inputs: ModelInputs):
        """Post process forward output."""
        hidden_states = output['hidden_states']
        use_delayed_cache = bool(inputs.processing_indices is not None)
        seq_length = output.get('seq_length')
        hidden_tensor = hidden_states[0]
        if use_delayed_cache:
            output['seq_length'] = inputs.seq_length
            output['hidden_states'] = hidden_states
            return output
        seq_length = seq_length if seq_length is not None else inputs.seq_length
        sliced = self._slice_outs(hidden_tensor, seq_length, is_decoding=inputs.is_decoding)[None]
        output['hidden_states'] = sliced
        output['seq_length'] = seq_length
        return output

    async def _async_model_forward(
        self,
        inputs: ModelInputs,
        return_logits: bool,
        sync_long_context: bool,
        return_routed_experts: bool,
    ):
        """Model forward."""
        dist_config = get_dist_manager().current_config()
        dp = dist_config.dp
        max_prefill_token_num = self.cache_config.max_prefill_token_num
        strategy = self.agent_strategy

        class _OutputGather:
            """Output gather."""

            def __init__(self, max_seq_len):
                self._max_seq_len = max_seq_len
                self._start = 0
                self._output: torch.Tensor = None
                self._device: torch.device = None
                self._routed_experts: torch.Tensor = None
                # aux hidden states for eagle3
                self._aux_output: torch.Tensor = None

            def gather(self, output):
                """gather."""
                tmp_output = output['hidden_states']
                seq_len = tmp_output.size(-2)

                if return_routed_experts and 'all_routed_experts' in output:
                    tmp_exp_ids = output['all_routed_experts']
                    out_exp_ids = self._routed_experts
                    if out_exp_ids is None:
                        out_exp_ids = tmp_exp_ids.new_empty(self._max_seq_len, *tmp_exp_ids.shape[1:], device='cpu')
                        self._device = tmp_output.device
                    out_exp_ids[self._start:self._start + seq_len, ...].copy_(tmp_exp_ids, non_blocking=True)
                    self._routed_experts = out_exp_ids
                    if not return_logits:
                        self._start += seq_len

                if not return_logits:
                    self._output = tmp_output
                    return

                out_logits = self._output
                start = self._start

                if out_logits is None:
                    out_logits = tmp_output.new_empty(1, self._max_seq_len, tmp_output.size(-1), device='cpu')
                    self._device = tmp_output.device
                out_logits[:, start:start + seq_len].copy_(tmp_output, non_blocking=True)

                # egale3
                if 'aux_hidden_states' in output:
                    tmp_aux = output['aux_hidden_states']
                    aux_out = self._aux_output
                    if aux_out is None:
                        aux_out = tmp_aux.new_empty(1, self._max_seq_len, tmp_aux.size(-1), device='cpu')
                    aux_out[:, start:start + seq_len].copy_(tmp_aux, non_blocking=True)
                    self._aux_output = aux_out

                self._start = start + seq_len
                self._output = out_logits

            def get_output(self):
                """Get tmp_output."""
                aux_hidden_states = None
                if return_logits:
                    torch.cuda.synchronize()
                    output_hidden_states = self._output.to(self._device)
                    if self._aux_output is not None:
                        aux_hidden_states = self._aux_output.to(self._device)
                else:
                    seqlen = torch.full((1, ),
                                        self._output.numel() // self._output.size(-1),
                                        device=self._output.device,
                                        dtype=self._output.dtype)
                    output_hidden_states = strategy.slice_outputs(self._output, seqlen)
                return output_hidden_states, self._routed_experts, aux_hidden_states

        async def __forward(inputs):
            """Warp forward."""
            if sync_long_context and dp > 1:
                inputs.build_dp_meta()
            return await self.async_forward(inputs)

        async def __long_context_single_forward(new_inputs, max_seqlen: int):
            """One large sequence."""
            model_metas = new_inputs[0].model_metas
            output_gather = _OutputGather(max_seqlen)
            for inp in new_inputs:
                inp.model_metas = model_metas
                tmp_out = await __forward(inp)
                model_metas = tmp_out.get('model_metas')
                output_gather.gather(tmp_out)
                tmp_out.pop('hidden_states', None)
                tmp_out.pop('all_routed_experts', None)
                tmp_out.pop('aux_hidden_states', None)
                tmp_out.pop('position_ids', None)

            tmp_out['hidden_states'], routed_experts, aux_hidden_states = output_gather.get_output()

            if return_routed_experts:
                tmp_out['all_routed_experts'] = routed_experts

            if aux_hidden_states is not None:
                tmp_out['aux_hidden_states'] = aux_hidden_states
            return tmp_out

        origin_inputs = inputs

        # make long context inputs
        is_long_context = inputs.input_ids.numel() > max_prefill_token_num and not inputs.is_decoding
        max_seqlen = 0
        if is_long_context:
            seq_len = inputs.seq_length
            batch_size = seq_len.size(0)
            assert batch_size == 1, 'Do not support batched long context.'
            max_seqlen = inputs.seq_length[0]
            inputs = inputs.split(max_prefill_token_num)

        # get num dummy loop
        dummy_loop = 0
        if sync_long_context:
            forward_loop = 1
            if is_long_context:
                forward_loop = len(inputs)
            max_loop = torch.tensor(forward_loop, device='cuda')
            dist.all_reduce(max_loop, op=dist.ReduceOp.MAX)
            dummy_loop = max_loop - forward_loop

        if not is_long_context:
            ret = await __forward(inputs)
        else:
            ret = await __long_context_single_forward(inputs, max_seqlen)

        if not return_logits:
            ret = self._postprocess_forward_output(ret, origin_inputs)

        # compute dummy loop
        if dummy_loop > 0:
            dummy_inputs = self.inputs_strategy.make_dummy(1, False, 'cuda', vocab_size=self.model_config.vocab_size)
        for _ in range(dummy_loop):
            await __forward(dummy_inputs)

        hidden_states, ret = self.spec_agent.update_main_model_outputs(ret, origin_inputs)
        mask_rows = origin_inputs.processing_mask_row_indices
        if mask_rows is not None:
            hidden_states = hidden_states.index_select(1, mask_rows)

        logits = self.get_logits(hidden_states)
        logits = self.agent_strategy.reshape_logits(logits, origin_inputs)
        ret['logits'] = logits
        # Keep decode sampling aligned with SamplingInputs shape (DLLM repeats per block).
        # Delayed-cache sparse positions are restored by reshape_logits into full block rows.
        ret['seq_length'] = origin_inputs.seq_length
        return ret

    async def async_sampling_logits(self, logits: torch.Tensor, sampling_inputs: SamplingInputs, inputs: ModelInputs):
        """Sampling logits."""

        # record function does not support async function
        # so we can not decorate it on async_sampling_logits
        with record_function('sampling_logits'):
            if logits.size(0) == 0:
                empty = torch.empty((0, ), dtype=torch.long, device=logits.device)
                return empty, None
            if self.agent_strategy.use_sparse_sampling_logits(inputs):
                temperature = sampling_inputs.temperature
                if temperature is not None:
                    temperature_reciprocal = 1.0 / temperature[0].to(device=logits.device, dtype=logits.dtype)
                    logits = logits * temperature_reciprocal
                next_token_ids = logits.argmax(-1)
                return next_token_ids, None
            logits_processor = FusedLogitsProcessor(
                sampling_inputs,
                logprobs_mode=self.misc_config.logprobs_mode,
                guided_decoding_manager=self.guided_decoding_manager,
            )
            origin_logits = logits
            logits, raw_logprobs = await logits_processor(origin_logits)
            next_token_ids = logits_processor.sampling(logits)
            logprobs = logits_processor.compute_logprobs(raw_logprobs, next_token_ids)
            if logprobs is not None:
                logprobs = BatchedLogProbs(
                    vals=logprobs[0],
                    indices=logprobs[1],
                )

        return next_token_ids, logprobs

    def _push_output(self, output: BatchedOutputs):
        """Push output."""
        event = torch.cuda.Event()
        event.record()
        self._out_que.put_nowait((output, event))

    @contextmanager
    def _broadcast_next_token(self, next_token_ids: torch.Tensor, extra_inputs: ExtraInputs, enable: bool = True):
        if not enable:
            yield
            return

        dist_ctx = self.dist_ctx
        with self.agent_strategy.broadcast_next_token(next_token_ids, extra_inputs, dist_ctx) as handle:
            yield handle

    @record_function('prepare_dp')
    async def _prepare_dp(self, inputs: ModelInputs, sync_long_context: bool, is_dummy: bool):
        """Prepare dp."""
        world_size = self.dist_config.world_size
        is_decoding = inputs.is_decoding

        # gather dp forward metadata
        batch_size = inputs.seq_length.numel()
        dp_forward_meta = [int(is_decoding), int(is_dummy), batch_size, int(sync_long_context)]
        # check enable_microbatch
        if self.enable_microbatch:
            tokens_num = inputs.input_ids.numel()
            if is_decoding:
                enable_microbatch = batch_size >= \
                    self.enable_microbatch_decode_batchsize_threshold
            else:
                enable_microbatch = batch_size >= \
                    self.enable_microbatch_prefill_batchsize_threshold and \
                    tokens_num >= self.enable_microbatch_prefill_token_threshold
            dp_forward_meta.append(int(enable_microbatch))
        gathered_meta = DistGatherScalar(dp_forward_meta, world_size, device='cuda')
        gathered_meta = (await gathered_meta.async_wait()).cpu()

        # check is_decoding
        all_is_decoding = gathered_meta[:, 0]
        assert all_is_decoding.sum().item() in [0, world_size]

        # check if all inputs are dummy inputs
        is_all_dummy = gathered_meta[:, 1].all()
        if is_all_dummy:
            return inputs, sync_long_context, is_all_dummy

        if is_decoding:
            all_batch_sizes = gathered_meta[:, 2]
            padding_batch_size = all_batch_sizes.max().item()
            meta = self.patched_model.get_meta()
            meta.padding_batch_size = padding_batch_size
            logger.debug(f'padding_batch_size={padding_batch_size}')
        else:
            all_sync_flags = gathered_meta[:, 3].bool()
            sync_long_context = all_sync_flags.any().item()
            logger.debug(f'sync_long_context={sync_long_context}')

        # update if enable_microbatch
        if self.enable_microbatch and gathered_meta[:, 4].all():
            inputs.enable_microbatch = True

        # update dp meta
        inputs.build_dp_meta()
        inputs = self.patched_model.update_inputs(inputs)
        return inputs, sync_long_context, is_all_dummy

    async def _async_step_background(
        self,
        inputs: ModelInputs,
        loop_count: int,
        swap_in_map: Dict = None,
        swap_out_map: Dict = None,
        sampling_inputs: SamplingInputs = None,
        stopping_criteria: StoppingCriteria = None,
        return_logits: bool = False,
        return_routed_experts: bool = False,
        is_dummy: bool = False,
        sync_long_context: bool = False,
        extra_inputs: ExtraInputs = None,
    ):
        """Asyc forward task."""

        @record_function('update_inputs_for_next_step')
        def __update_inputs(next_token_ids, model_metas, extra_inputs):
            """Update inputs."""
            return self.agent_strategy.update_inputs_for_next_step(
                inputs,
                sampling_inputs,
                next_token_ids=next_token_ids,
                model_metas=model_metas,
                extra_inputs=extra_inputs,
            )

        # dist tools
        dist_ctx = get_dist_manager().current_context()
        dist_config = dist_ctx.dist_config
        rank = self.rank
        tp = dist_config.attn_tp
        dp = dist_config.dp
        sync_long_context = False if dp == 1 else sync_long_context
        is_decoding = inputs.is_decoding

        # is_all_dummy would be updated in __prepare_dp
        if dp > 1:
            inputs, sync_long_context, is_all_dummy = await self._prepare_dp(inputs, sync_long_context, is_dummy)

            # skip dummy forward.
            if is_all_dummy:
                logger.debug(f'<ForwardTask> rank[{rank}]: all inputs are dummy, skip forward.')
                return

        logger.debug(f'<ForwardTask> rank[{rank}]: '
                     f'batch_size={inputs.seq_length.size(0)} '
                     f'num_tokens={inputs.input_ids.size(-1)} '
                     f'is_decoding={inputs.is_decoding}')

        if not is_decoding:
            # init state cache for first time prefill
            # I don't know if this is necessary...
            self.state_cache_engine.init_caches(inputs.state_offsets, inputs.history_lengths == 0)
        cache_swapping(self.cache_engine, swap_in_map=swap_in_map, swap_out_map=swap_out_map)
        enable_forward_profiling = getattr(self.misc_config, 'enable_forward_pass_profiling', False)
        for idx in range(loop_count):
            # inference
            logger.debug(f'<ForwardTask> rank[{rank}]: model forward [{idx}].')
            # When profiling: sync before t0 so we don't include prior work; with CUDA graph,
            # replay() returns immediately so we must sync after forward and before t1 to
            # measure actual GPU execution time.
            if enable_forward_profiling:
                self.stream.synchronize()
            t0 = time.perf_counter()
            output = await self._async_model_forward(
                inputs,
                return_logits=return_logits,
                sync_long_context=sync_long_context,
                return_routed_experts=return_routed_experts and self.need_output,
            )
            if enable_forward_profiling:
                self.stream.synchronize()
            t1 = time.perf_counter()
            forward_pass_record = None
            if enable_forward_profiling and not is_dummy:
                if inputs.is_decoding:
                    phase = 'decode'
                    seq_length = inputs.processing_q_lens.tolist() if inputs.processing_q_lens is not None else inputs.seq_length.tolist()
                    batch_size = inputs.processing_q_lens.size(0) if inputs.processing_q_lens is not None else inputs.seq_length.size(0)
                else:
                    phase = 'prefill'
                    seq_length = inputs.seq_length.tolist()
                    batch_size = inputs.seq_length.size(0)
                kv_length = inputs.history_lengths.tolist() if inputs.history_lengths is not None else None
                forward_pass_record = ForwardPassRecord(
                    forward_time_sec=t1 - t0,
                    batch_size=batch_size,
                    seq_length=seq_length,
                    kv_length=kv_length,
                    phase=phase,
                )
            logits = output['logits'][0]  # [bs, seq, prob] -> [seq, prob]
            seq_length = output.get('seq_length', inputs.seq_length)
            use_sparse_sampling_logits = self.agent_strategy.use_sparse_sampling_logits(inputs)
            if use_sparse_sampling_logits:
                last_logits = logits
            else:
                last_logits = self._slice_outs(logits, seq_length, is_decoding=inputs.is_decoding)  # [bs, 1, prob] -> [bs, prob]
            last_loop_step = (idx == loop_count - 1)
            extra_inputs = self.agent_strategy.slice_extra_inputs(extra_inputs, inputs, output)
            model_metas = output.get('model_metas')

            # output empty for dummy inputs
            if is_dummy:
                continue

            # Decode phase only: record (total_tokens, batch_size) for this forward; always, not gated by profiling.
            # Chunked decode uses processing_indices; baseline (AR) has no processing_indices but is_decoding is True.
            decode_forward_tokens = None
            if inputs.processing_indices is not None:
                q_lens = inputs.processing_q_lens if inputs.processing_q_lens is not None else inputs.seq_length
                decode_forward_tokens = torch.stack(
                    [q_lens.sum(dtype=torch.long),
                     q_lens.new_tensor(q_lens.size(0), dtype=torch.long)])
            elif inputs.is_decoding:
                decode_forward_tokens = torch.stack(
                    [inputs.seq_length.sum(dtype=torch.long),
                     inputs.seq_length.new_tensor(inputs.seq_length.size(0), dtype=torch.long)])
            if decode_forward_tokens is not None:
                self._record_decode_forward_counter(decode_forward_tokens[0].item(), decode_forward_tokens[1].item())

            need_broadcast_next = (tp > 1 and idx < loop_count - 1)

            # sampling and stopping
            if self.need_output:
                # Save old dllm_mask before post_sampling when forward profiling or tracing so we can build detailed stats.
                old_dllm_mask = None
                if ((enable_forward_profiling or self.misc_config.enable_dllm_trace) and is_decoding
                        and getattr(extra_inputs, 'dllm_mask', None) is not None):
                    old_dllm_mask = extra_inputs.dllm_mask.clone()

                logger.debug(f'<ForwardTask> rank[{rank}]: Sampling [{idx}].')
                # sampling
                next_token_ids, logprobs = await self.async_sampling_logits(last_logits, sampling_inputs, inputs)

                # post sampling
                next_token_ids, extra_inputs = self.agent_strategy.post_sampling(inputs, last_logits, next_token_ids,
                                                                                 extra_inputs)
                # for router replay
                all_routed_experts = output.get('all_routed_experts', None)

                # spec decoding
                output_token_ids = next_token_ids
                extra_inputs = await self.spec_agent.async_model_forward(next_token_ids, inputs, extra_inputs,
                                                                         sampling_inputs)
                if self.spec_agent.is_enabled():
                    next_token_ids = extra_inputs.next_token_ids
                    output_token_ids = extra_inputs.output_token_ids
                    logits = None

                dllm_step_trace = None
                if self.misc_config.enable_dllm_trace:
                    trace_sampled_token_ids = output_token_ids
                    dllm_step_trace = _build_step_trace(
                        inputs,
                        phase='decode' if is_decoding else 'prefill',
                        old_dllm_mask=old_dllm_mask if is_decoding else None,
                        new_dllm_mask=getattr(extra_inputs, 'dllm_mask', None) if is_decoding else None,
                        sampled_token_ids=trace_sampled_token_ids,
                    )

                decode_unmasked_token_counts = None
                unmasked_count = getattr(extra_inputs, 'last_unmasked_count', None)
                if unmasked_count is not None:
                    decode_unmasked_token_counts = unmasked_count

                # Record (mask_processed, unmasked) per sequence when forward profiling is on (results saved to JSON by benchmark).
                # Use processing_indices to gather the mask and count MASKED at processed positions; if no processing_indices, use default (block_length).
                if (enable_forward_profiling and is_decoding and old_dllm_mask is not None
                        and getattr(extra_inputs, 'dllm_mask', None) is not None):
                    try:
                        from lmdeploy.pytorch.models.sdar import record_dllm_mask_unmasked_pairs
                        new_mask = extra_inputs.dllm_mask
                        proc_indices = getattr(inputs, 'processing_indices', None)
                        proc_q_lens = getattr(inputs, 'processing_q_lens', None)
                        dllm_cfg = getattr(self.misc_config, 'dllm_config', None)
                        block_length = int(getattr(dllm_cfg, 'block_length', 0)) if dllm_cfg else 0
                        if block_length <= 0:
                            block_length = old_dllm_mask.numel()  # fallback: single sequence
                        old_mask_rows, new_mask_rows = _reshape_dllm_masks_for_stats(inputs, old_dllm_mask, new_mask)
                        batch_size = old_mask_rows.size(0)
                        unmasked_per_seq = ((old_mask_rows == DLLM_MASKED)
                                            & (new_mask_rows == DLLM_UNMASKED)).sum(dim=1)
                        if proc_indices is not None and proc_q_lens is not None and proc_q_lens.numel() == batch_size:
                            # Gather mask at processing_indices per sequence and count MASKED there.
                            device = old_dllm_mask.device
                            proc_indices = proc_indices.to(device=device, dtype=torch.long)
                            proc_q_lens = proc_q_lens.to(device=device, dtype=torch.long)
                            mask_processed_per_seq = old_dllm_mask.new_zeros(batch_size, dtype=torch.long)
                            offset = 0
                            for i in range(batch_size):
                                n = int(proc_q_lens[i].item())
                                if n > 0:
                                    pos = proc_indices[offset:offset + n]
                                    mask_processed_per_seq[i] = (old_mask_rows[i].index_select(0, pos) == DLLM_MASKED).sum()
                                offset += n
                            pairs = [
                                (int(mask_processed_per_seq[i].item()), int(unmasked_per_seq[i].item()))
                                for i in range(batch_size)
                            ]
                        else:
                            # No processing_indices: default num mask processed = block_length; record unmasked as usual.
                            pairs = [
                                (block_length, int(unmasked_per_seq[i].item()))
                                for i in range(batch_size)
                            ]
                        record_dllm_mask_unmasked_pairs(pairs)
                    except ImportError:
                        pass

                decode_output_token_counts = None
                if is_decoding:
                    if inputs.seq_length is not None:
                        batch_size_tensor = inputs.seq_length.new_tensor(inputs.seq_length.size(0), dtype=torch.long)
                    else:
                        batch_size_tensor = torch.tensor(1, dtype=torch.long, device=output_token_ids.device)
                    decode_output_token_counts = torch.stack([
                        batch_size_tensor.new_tensor(int(output_token_ids.numel()), dtype=torch.long),
                        batch_size_tensor,
                    ])

                with self._broadcast_next_token(next_token_ids, extra_inputs, enable=need_broadcast_next):
                    logger.debug(f'<ForwardTask> rank[{rank}]: synchronize token ids [{idx}]')

                    # stopping criteria
                    stopped, stop_pos, stopping_criteria = stopping_criteria.step(next_token_ids,
                                                                                  sampling_inputs.stop_words,
                                                                                  inputs=inputs,
                                                                                  extra_inputs=extra_inputs)

                    # send output
                    logger.debug(f'<ForwardTask> rank[{rank}]: Output [{idx}]')
                    extra_outputs = self.agent_strategy.make_extra_outputs(extra_inputs, last_loop_step=last_loop_step)
                    self._push_output(
                        BatchedOutputs(next_token_ids=output_token_ids,
                                       logits=logits if return_logits else None,
                                       stopped=stopped,
                                       stop_pos=stop_pos,
                                       model_metas=model_metas,
                                       logprobs=logprobs,
                                       all_routed_experts=all_routed_experts,
                                       extra_outputs=extra_outputs,
                                       forward_pass_record=forward_pass_record,
                                       decode_forward_tokens=decode_forward_tokens,
                                       decode_output_token_counts=decode_output_token_counts,
                                       decode_unmasked_token_counts=decode_unmasked_token_counts,
                                       dllm_step_trace=dllm_step_trace))
            else:
                # Avoid adding the ADInplaceOrView dispatch key to `next_token_ids`,
                # as it can trigger recompilation on different ranks when using torch.compile.
                next_token_ids, extra_inputs = self.agent_strategy.make_dummy_next_token(
                    inputs, last_logits, extra_inputs)

                # broadcast next token for TP > 1
                with self._broadcast_next_token(next_token_ids, extra_inputs, enable=need_broadcast_next):
                    logger.debug(f'<ForwardTask> rank[{rank}]: synchronize token ids [{idx}]')

            # update for next loop
            if is_decoding and idx < loop_count - 1:
                inputs, extra_inputs = __update_inputs(next_token_ids, model_metas, extra_inputs)

    async def _async_loop_background(self, forward_event: asyncio.Event = None):
        """Async loop background."""
        with self.all_context(), torch.cuda.stream(self.stream), torch.inference_mode():
            dist_config = get_dist_manager().current_config()
            dp = dist_config.dp

            # for dp
            if dp > 1:
                input_maker = DPForwardInputsMaker(self)
            else:
                input_maker = DefaultForwardInputsMaker(self)

            while True:
                forward_inputs = await input_maker.get()

                await self._async_step_background(**forward_inputs, )
                if forward_event is not None:
                    forward_event.set()

                input_maker.step()

    async def _async_loop_inputs_preprocess(self, forward_event: asyncio.Event = None):
        """Async loop inputs preprocess."""
        non_blocking = True
        keys = ['inputs', 'sampling_inputs', 'stopping_criteria', 'extra_inputs']
        while True:
            forward_inputs = await self._pre_in_que.get()
            forward_inputs_cuda = {}
            forward_inputs_cuda.update(forward_inputs)
            logger.debug('preprocessing forward inputs.')
            with torch.cuda.stream(self.out_stream), torch.inference_mode(), record_function('inputs_H2D'):
                for k in keys:
                    if k not in forward_inputs_cuda:
                        continue
                    forward_inputs_cuda[k] = _try_to_cuda(forward_inputs_cuda[k], non_blocking=non_blocking)
                # Ensure the forward stream never races incomplete H2D copies.
                self.out_stream.synchronize()
            logger.debug('preprocessing forward inputs done.')
            self._in_que.put_nowait(forward_inputs_cuda)
            if forward_event is not None:
                forward_event.clear()

    def start(self, forward_event: asyncio.Event = None):
        """Start event loop."""
        event_loop = asyncio.get_event_loop()
        self._pre_in_que = asyncio.Queue()
        self._in_que = asyncio.Queue()
        self._out_que = asyncio.Queue()

        # forward task
        logger.debug('Create task ModelAgentLoop.')
        self._background_task = event_loop.create_task(self._async_loop_background(forward_event),
                                                       name='ModelAgentLoop')
        self.tasks.add(self._background_task)
        self._background_task.add_done_callback(self.tasks.discard)

        # preprocess inputs task
        logger.debug('Create task ModelAgentPreprocess.')
        self._preprocess_task = event_loop.create_task(self._async_loop_inputs_preprocess(forward_event),
                                                       name='ModelAgentPreprocess')
        self.tasks.add(self._preprocess_task)
        self._preprocess_task.add_done_callback(self.tasks.discard)

        # profiler
        self.profiler = AgentProfiler(self.dist_ctx, self.stream)
        self.profiler.create_task()

    async def wait_tasks(self):
        """Wait tasks."""
        if len(self.tasks) == 0:
            return
        tasks = self.tasks.copy()
        try:
            await wait_for_async_tasks(tasks)
        except asyncio.CancelledError:
            logger.debug(f'ModelAgent rank[{self.rank}] wait_tasks cancelled.')
            raise
        except BaseException as e:
            # we want to keep logs in both ray logs and engine logs
            msg = f'ModelAgent rank[{self.rank}] wait_tasks failed'
            logger.exception(msg)
            raise e from None
        finally:
            logger.debug(f'ModelAgent rank[{self.rank}] wait_tasks cleanup.')

    def stop(self):
        """Stop task."""
        if self.dist_config.dp > 1:
            return

        if self.profiler is not None:
            self.profiler.dump()

        for task in self.tasks.copy():
            if not task.done():
                task.cancel()

        if self.guided_decoding_manager:
            self.guided_decoding_manager.clear()

    async def stop_async(self):
        """Stop task."""
        if self.dist_config.dp > 1:
            return

        if self.profiler is not None:
            # dirty hack for profiler
            while not self.stream.query():
                logger.debug('Profiler waiting for stream finish.')
                await asyncio.sleep(1)
            self.profiler.dump()

        for task in self.tasks.copy():
            if not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    logger.debug(f'ModelAgent {task.get_name()} task cancelled.')

        if self.guided_decoding_manager:
            self.guided_decoding_manager.clear()

    def set_forward_inputs(self, inputs):
        """Set forward inputs."""
        assert self._pre_in_que is not None, ('Please start backendground task before forward.')
        self._pre_in_que.put_nowait(inputs)

    async def get_output_async(self):
        """Async get output."""
        assert self._out_que is not None, ('Please start backendground task before forward.')
        out = await self._out_que.get()
        if out is None:
            return dict()

        out, event = out
        while not event.query():
            await asyncio.sleep(0.001)
        with torch.cuda.stream(self.out_stream), torch.inference_mode(), record_function('outputs_D2H'):
            out = out.to_cpu()
            out.new_token_timestamp = time.time()
        return out

    def _build_model(self):
        """Build patched model."""
        model_path = self.model_path
        adapters = self.adapters
        device = self.device
        rank = self.rank
        custom_module_map = self.model_config.custom_module_map
        if custom_module_map is not None:
            update_custom_module_map(custom_module_map)
        logger.debug(msg_with_rank(rank, 'build model.'))
        # for router replay
        enable_return_routed_experts = self.misc_config.enable_return_routed_experts and self.need_output

        build_model_ctx = BuildModelContext(
            disable_vision_encoder=self.misc_config.disable_vision_encoder,
            dllm_config=self.misc_config.dllm_config,
            strategy_factory=self.strategy_factory,
            enable_return_routed_experts=enable_return_routed_experts,
            max_batch_size=self.cache_config.max_batches,
        )
        patched_model = build_patched_model(self.model_config,
                                            device=device,
                                            model_format=self.misc_config.model_format,
                                            build_model_ctx=build_model_ctx)
        logger.debug(msg_with_rank(rank, 'loading weights.'))
        if not self.misc_config.empty_init:
            load_model_weights(patched_model, model_path, device=device)
        if adapters is not None:
            logger.debug(msg_with_rank(rank, 'loading adapters.'))
            add_adapters(patched_model, adapters, dtype=self.model_config.dtype, device=device)
        self.patched_model = patched_model
        self.build_model_ctx = build_model_ctx

    def build_model(self):
        """Build model api."""
        with self.all_context():
            self._build_model()
            self.spec_agent.build_model(self.misc_config.empty_init,
                                        self.patched_model,
                                        model_format=self.misc_config.model_format,
                                        build_model_ctx=self.build_model_ctx)

    def build_graph_runner(self):
        """Build graph runner."""
        with self.all_context():
            backend = get_backend()
            self.patched_model = backend.build_graph_runner(self.patched_model,
                                                            model_config=self.model_config,
                                                            cache_config=self.cache_config,
                                                            backend_config=self.backend_config,
                                                            device=self.device)
            self.spec_agent.build_graph_runner()

    def build_cache_engine(self):
        """Build cache engine."""
        with self.all_context():
            dist_ctx = get_dist_manager().current_context()
            dist_cfg = self.dist_config
            tp = dist_cfg.attn_tp

            self.cache_engine = CacheEngine(self.cache_config,
                                            self.model_config,
                                            rank=self.rank,
                                            tp_rank=dist_ctx.attn_tp_group.rank,
                                            world_size=tp,
                                            cache_stream=self.cache_stream)
            self.state_cache_engine = StateCacheEngine(self.cache_config)

            self.spec_agent.build_cache_engine(self.cache_stream)

    def _forward_impl(self, inputs: ModelInputs):
        # DLLM: clear processed-count telemetry once after warmup.
        if getattr(self, '_dllm_clear_processed_counts_before_next_forward', False):
            self._dllm_clear_processed_counts_before_next_forward = False
            try:
                from lmdeploy.pytorch.models.sdar import clear_dllm_processed_counts_log
                clear_dllm_processed_counts_log()
            except ImportError:
                pass
        output = model_forward(
            self.patched_model,
            inputs,
            self.cache_engine,
            state_cache_engine=self.state_cache_engine,
            stream=self.stream,
        )
        return output

    async def async_forward(self, inputs: ModelInputs):
        """Model forward.

        Args:
            inputs (Dict): The input data comes from _make_inputs.
            swap_in_map (SwapMap): Cache maps to swap in.
            swap_out_map (SwapMap): Cache maps to swap out.
        """
        output = self._forward_impl(inputs)
        await asyncio.sleep(0)
        return output

    @record_function('get_logits')
    def get_logits(self, hidden_states: torch.Tensor):
        """Get logits of model output."""
        return self.patched_model.get_logits(hidden_states)

    def get_input_processor(self):
        """Get input processor.."""
        return self.patched_model.get_input_processor()

    def reset_graph_runner(self):
        """Reset graph runner to prevent tp hanging."""
        if hasattr(self.patched_model, 'reset'):
            self.patched_model.reset()

        self.spec_agent.reset_graph_runner()

    @torch.inference_mode()
    def update_params(self, request: UpdateParamsRequest):
        """Update params."""

        # modified from https://github.com/vllm-project/vllm/blob/v0.8.5/examples/offline_inference/rlhf_utils.py#L82
        def _construct(item):
            func, args = item
            args = list(args)
            args[6] = torch.cuda.current_device()  # device id.
            # clone() seems necessary otherwise the producer can not release the memory
            return func(*args).clone()

        with self.all_context():
            serialized_data = request.serialized_named_tensors
            if isinstance(serialized_data, list):
                serialized_data = serialized_data[self.dist_ctx.tp_group.rank]
            model = self.patched_model.get_model()
            weights = ForkingPickler.loads(pybase64.b64decode(serialized_data))
            if request.load_format == 'flattened_bucket':
                metadata: List[FlattenedTensorMetadata] = weights['metadata']
                if metadata:
                    flattened_tensor: torch.Tensor = _construct(weights['flattened_tensor'])
                    bucket = FlattenedTensorBucket(flattened_tensor=flattened_tensor, metadata=metadata)
                    weights = bucket.reconstruct_tensors()
                else:
                    # empty data
                    weights = []
            else:
                weights = [(k, _construct(v)) for k, v in weights]

            weights = ModelWeightLoader._rename_weights_iterator(weights, model)
            model.load_weights(weights)

            if request.finished:
                for _, mod in model.named_modules():
                    if not hasattr(mod, 'update_weights'):
                        continue
                    mod.update_weights()

            torch.cuda.empty_cache()

    @torch.inference_mode()
    def sleep(self, level: int = 1):
        """Sleep."""
        self.cache_engine = None
        self.reset_graph_runner()
        device = 'cpu' if level == 1 else 'meta'
        self.patched_model.get_model().to(device=device, non_blocking=True)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    @torch.inference_mode()
    def wakeup(self, tags: Optional[List[str]] = None):
        """Wakeup."""
        if tags is None:
            tags = ['weights', 'kv_cache']
        if 'weights' in tags:
            device = next(self.patched_model.get_model().parameters()).device
            assert device.type in ['cpu', 'meta']
            if device.type == 'cpu':
                self.patched_model.get_model().to(torch.cuda.current_device())
            else:
                # user should update weights after wakeup
                old_empty_init = self.misc_config.empty_init
                self.misc_config.empty_init = True
                self.build_model()
                self.build_graph_runner()
                self.misc_config.empty_init = old_empty_init
        if 'kv_cache' in tags:
            self.build_cache_engine()

    def release(self):
        """release."""
        self.flush_decode_forward_counter()
        self.reset_graph_runner()
        self.patched_model = None
        self.cache_engine = None
        torch.cuda.empty_cache()


class DefaultForwardInputsMaker:
    """Default forward inputs maker."""

    def __init__(self, model_agent: BaseModelAgent):
        self._in_que = model_agent._in_que

    async def get(self):
        """get."""
        return await self._in_que.get()

    def step(self):
        """step."""
        # No-op for default maker
        pass


class DPForwardInputsMaker:
    """Dp forward inputs maker."""

    def __init__(self, model_agent: BaseModelAgent):
        self.model_agent = model_agent
        self.dist_ctx = model_agent.dist_ctx
        self.model_config = model_agent.model_config
        self.cache_config = model_agent.cache_config
        self.misc_config = model_agent.misc_config
        self.inputs_strategy = model_agent.inputs_strategy
        self.device = model_agent.device
        self._in_que = model_agent._in_que

        # maker metas
        self._next_inputs = None
        self._is_decoding = False
        self._ready_event = torch.cuda.Event()
        self._attn_tp_cpu_group = self.dist_ctx.attn_tp_group.cpu_group

        # timeout to wait for inputs
        # if any rank has no inputs, all ranks would wait for this timeout
        # so it is very important to balance the inputs between ranks
        from lmdeploy.pytorch import envs
        self.base_timeout = envs.dp_input_timeout
        self.timeout = self.base_timeout

    def _make_dummy_forward_inputs(self):
        """Make dummy forward inputs."""
        is_decoding = self._is_decoding
        loop_count = self.misc_config.prefill_interval if is_decoding else 1
        dist_config = self.dist_ctx.dist_config
        batch_size = 2 if dist_config.enable_microbatch else 1
        batch_size = min(self.cache_config.max_batches, batch_size)
        model_inputs = self.inputs_strategy.make_dummy(batch_size,
                                                       is_decoding,
                                                       device=self.device,
                                                       vocab_size=self.model_config.vocab_size)
        forward_inputs = dict(
            inputs=model_inputs,
            loop_count=loop_count,
            is_dummy=True,
            sync_long_context=False,
        )
        return forward_inputs

    def _update_is_decoding(self, forward_inputs):
        """Update is decoding."""
        model_inputs = forward_inputs['inputs']
        assert model_inputs.is_decoding == self._is_decoding
        if self.cache_config.role != EngineRole.Prefill:
            self._is_decoding = not self._is_decoding

        if self.cache_config.role == EngineRole.Decode:
            # set timeout for next inputs
            # next inputs is ~self._is_decoding
            # and prefill is rarely happened in decoding engine
            if self._is_decoding:
                self.timeout = max(0.02, self.base_timeout / 2)
            else:
                self.timeout = self.base_timeout

    async def _gather_has_inputs(self, has_inputs: bool = False):
        """Broadcast has inputs."""
        attn_tp_group = self.dist_ctx.attn_tp_group
        attn_tp = self.dist_ctx.dist_config.attn_tp
        if attn_tp == 1:
            return has_inputs

        group = attn_tp_group.cpu_group
        has_inputs = torch.tensor((int(has_inputs), ))
        handle = dist.all_reduce(has_inputs, op=dist.ReduceOp.SUM, group=group, async_op=True)
        future = handle.get_future()
        while not future.done():
            await asyncio.sleep(0)
        future.wait()
        return (has_inputs > 0).item()

    async def _get_inputs(self):
        if self.model_agent._pre_in_que.qsize() > 0:
            forward_inputs = await self._in_que.get()
        else:
            try:
                forward_inputs = await asyncio.wait_for(self._in_que.get(), timeout=self.timeout)
            except asyncio.TimeoutError:
                forward_inputs = None

        has_inputs = await self._gather_has_inputs(forward_inputs is not None)

        # try get inputs
        if has_inputs and forward_inputs is None:
            forward_inputs = await self._in_que.get()

        return forward_inputs

    async def _try_get_inputs(self):
        """Try get inputs."""

        # initialize output
        forward_inputs = None
        need_dummy = True

        # get inputs from in_que. Rank 1 will not gather if rank 0 does not read inputs.
        forward_inputs = await self._get_inputs()

        if forward_inputs is not None:
            model_inputs = forward_inputs['inputs']
            if model_inputs.is_decoding != self._is_decoding:
                self._next_inputs = forward_inputs
            else:
                need_dummy = False

        return forward_inputs, need_dummy

    async def get(self):
        """get."""
        if self._next_inputs is not None:
            forward_inputs = self._next_inputs
            self._next_inputs = None
            self._update_is_decoding(forward_inputs)
            return forward_inputs

        # wait until has inputs or prev forward finish
        while self._in_que.qsize() == 0 and not self._ready_event.query():
            await asyncio.sleep(0.001)

        # try get inputs
        forward_inputs, need_dummy = await self._try_get_inputs()

        # make dummy inputs
        if need_dummy:
            forward_inputs = self._make_dummy_forward_inputs()

        self._update_is_decoding(forward_inputs)

        return forward_inputs

    def step(self):
        """step."""
        self._ready_event = torch.cuda.Event()
        self._ready_event.record()


def build_model_agent(
    model_path: str,
    model_config: ModelConfig,
    cache_config: CacheConfig,
    backend_config: BackendConfig,
    misc_config: MiscConfig,
    dist_ctx: DistContext = None,
    device_ctx: DeviceContext = None,
    adapters: Dict[str, str] = None,
    specdecode_config: SpecDecodeConfig = None,
):
    """Create model agent.

    Args:
        model_path (str): the path of the input model
        cache_config (CacheConfig): config of kv cache
        backend_config (BackendConfig): config of backend devices
        trust_remote_code (bool): To use the remote modeling code or not
        adapters (Dict): lora adapters
        tp (int): the number of devices to be used in tensor parallelism
        dtype (str): the data type of model weights and activations
        custom_module_map (str): customized nn module map
    """
    if device_ctx is None:
        device_mgr = get_device_manager()
        device_ctx = device_mgr.current_context()
    if dist_ctx is None:
        dist_mgr = get_dist_manager()
        dist_ctx = dist_mgr.current_context()

    model_agent = BaseModelAgent(
        model_path,
        model_config=model_config,
        cache_config=cache_config,
        backend_config=backend_config,
        misc_config=misc_config,
        adapters=adapters,
        dist_ctx=dist_ctx,
        device_ctx=device_ctx,
        specdecode_config=specdecode_config,
    )
    return model_agent
