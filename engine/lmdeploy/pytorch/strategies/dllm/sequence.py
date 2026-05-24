# Copyright (c) OpenMMLab. All rights reserved.
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
from torch import Tensor

from lmdeploy.pytorch import consts
from lmdeploy.pytorch.disagg.conn.protocol import MigrationRequest
from lmdeploy.pytorch.engine.model_agent import BatchedOutputs
from lmdeploy.pytorch.messages import (HistoryTokenIds, InputEmbeddings, MessageStatus, MultiModalInputs, SamplingParam,
                                       SchedulerSession, UpdateTokenMode, _to_ndarray)
from lmdeploy.pytorch.model_inputs import ModelInputs
from lmdeploy.pytorch.config import DLLMConfig, UnmaskingStrategy

from ..ar.sequence import SchedulerSequenceDefault
from ..base.sequence import SequenceStrategy

SeqList = List['SchedulerSequenceDLLM']

DLLM_MASKED = consts.DLLM_MASKED
DLLM_UNMASKED = consts.DLLM_UNMASKED
DLLM_CACHED = consts.DLLM_CACHED
DLLM_MASK_DTYPE = np.uint8


class HistoryDLLMMask(HistoryTokenIds):

    def __init__(self, token_ids: np.ndarray = None, dtype: np.dtype = DLLM_MASK_DTYPE):
        super().__init__(token_ids=token_ids, dtype=dtype)


@dataclass
class ProcessingPlan:
    start: int
    suffix_len: int
    num_non_mask: int
    num_mask_total: int
    last_non_mask_offset: int = -1
    first_mask_offset: int = -1
    is_masked: Optional[np.ndarray] = None
    masked_rank: Optional[np.ndarray] = None


def _use_fixed_chunk_size_one_fast_path_cfg(dllm_config: Optional[DLLMConfig]) -> bool:
    """Return whether the simplified chunk-size-1 delayed-cache path is safe."""
    return bool(
        dllm_config
        and getattr(dllm_config, 'enable_delayed_cache', False)
        and getattr(dllm_config, 'chunked_decode_enabled', False)
        and getattr(dllm_config, 'chunk_size', 0) == 1
        and getattr(dllm_config, 'unmasking_strategy', None) == UnmaskingStrategy.SEQUENTIAL
        and not getattr(dllm_config, 'original_cache', False)
        and not getattr(dllm_config, 'block_cooldown', False)
    )


def _use_extended_delayed_cache_window_cfg(dllm_config: Optional[DLLMConfig]) -> bool:
    """Return whether delayed cache should expose a lookahead processing window."""
    return bool(dllm_config and getattr(dllm_config, 'extended_window_enabled', False))


@dataclass
class DelayedCacheState:
    block_length: int
    window_length: int
    uncached_positions: torch.Tensor
    needs_warmup: bool = True
    _full_indices: torch.Tensor = None
    cooldown_triggered: bool = False
    cooldown_consumed: bool = False
    # Chunked decode: limit processing to chunk_size per block.
    chunked_decode_enabled: bool = False
    chunk_size: int = 0
    # Per-step override: when set by chunked-decode scheduler, use this many mask tokens this step only
    _this_step_num_processing_mask: Optional[int] = None
    # Original cache: only when all tokens in block are ready mark all cached; else none (matches original DLLM).
    original_cache_enabled: bool = False
    cached_prefix_len: int = 0
    _uncached_positions_np: np.ndarray = None
    _full_indices_np: np.ndarray = None
    _processing_indices_buffer: torch.Tensor = None
    _processing_indices_buffer_np: np.ndarray = None
    _processing_plan: Optional[ProcessingPlan] = None
    fixed_chunk_size_one_enabled: bool = False
    first_mask_pos: int = 0
    _chunk1_frontier_initialized: bool = False
    extended_window_enabled: bool = False

    @classmethod
    def new(cls,
            block_length: int,
            window_length: Optional[int] = None,
            chunked_decode_enabled: bool = False,
            chunk_size: int = 0,
            original_cache_enabled: bool = False,
            fixed_chunk_size_one_enabled: bool = False,
            extended_window_enabled: bool = False):
        # Keep this on regular host memory:
        # - Engine copies indices into its own pinned pool buffers anyway.
        # - Pinning per-sequence buffers adds overhead and can fragment pinned memory.
        window_length = block_length if window_length is None else int(window_length)
        uncached = torch.ones((window_length, ), dtype=torch.bool)
        full_indices = torch.arange(window_length, dtype=torch.long)
        scratch = torch.empty((window_length, ), dtype=torch.long)
        return cls(block_length=block_length,
                   window_length=window_length,
                   uncached_positions=uncached,
                   _full_indices=full_indices,
                   chunked_decode_enabled=chunked_decode_enabled,
                   chunk_size=chunk_size,
                   original_cache_enabled=original_cache_enabled,
                   fixed_chunk_size_one_enabled=fixed_chunk_size_one_enabled,
                   extended_window_enabled=extended_window_enabled,
                   _uncached_positions_np=uncached.numpy(),
                   _full_indices_np=full_indices.numpy(),
                   _processing_indices_buffer=scratch,
                   _processing_indices_buffer_np=scratch.numpy())

    def reset(self):
        self.uncached_positions.fill_(True)
        self.needs_warmup = True
        self.cooldown_triggered = False
        self.cooldown_consumed = False
        self.cached_prefix_len = 0
        self._processing_plan = None
        self.first_mask_pos = 0
        self._chunk1_frontier_initialized = False

    def prime_from_shifted_window(self, dllm_mask: np.ndarray):
        """Reset state after a window slide from the carried pre-step mask prefix."""
        self.reset()
        if not self._use_prefix_frontier():
            return
        dllm_mask = self._processing_window_view(dllm_mask)
        prefix_len = self._leading_non_mask_prefix_len(dllm_mask)
        if self._use_fixed_chunk_size_one_fast_path():
            # After a cached block slides out, preserve how much carried prefix
            # was already ready before the slide, but re-sync the first-mask
            # frontier from the live post-slide mask on the next decode step.
            self.cached_prefix_len = prefix_len
        else:
            self.cached_prefix_len = prefix_len
        self.needs_warmup = False

    def _use_prefix_frontier(self) -> bool:
        """Chunked delayed-cache only caches a contiguous prefix of the block."""
        return self.chunked_decode_enabled and not self.original_cache_enabled

    def _processing_window_view(self, dllm_mask: np.ndarray) -> np.ndarray:
        if len(dllm_mask) > self.window_length:
            return dllm_mask[:self.window_length]
        return dllm_mask

    def _current_block_view(self, dllm_mask: np.ndarray) -> np.ndarray:
        # dllm_mask = self._processing_window_view(dllm_mask)
        return dllm_mask[:self.block_length]

    @staticmethod
    def _leading_non_mask_prefix_len(dllm_mask: np.ndarray) -> int:
        if dllm_mask.size == 0:
            return 0
        masked = (dllm_mask == DLLM_MASKED)
        first_mask = int(masked.argmax())
        if masked[first_mask]:
            return first_mask
        return int(dllm_mask.size)

    def mark_cached(self, ready_mask):
        if isinstance(ready_mask, torch.Tensor):
            ready_mask = ready_mask.numpy()
        self._uncached_positions_np[ready_mask] = False

    def _store_indices(self, indices: np.ndarray) -> torch.Tensor:
        count = indices.size
        if count == 0:
            return self._processing_indices_buffer[:0]
        self._processing_indices_buffer_np[:count] = indices
        return self._processing_indices_buffer[:count]

    def _fill_stored_indices(self, dst: np.ndarray, offset: int, indices: np.ndarray) -> int:
        count = indices.size
        if count > 0:
            dst[offset:offset + count] = indices
        return count

    def _clear_processing_plan(self):
        self._processing_plan = None

    def _active_window_length(self) -> int:
        return self.window_length if self.extended_window_enabled else self.block_length

    def _cooldown_len(self) -> int:
        return min(self.block_length, self._active_window_length())

    def _build_cooldown_indices_np(self, dllm_mask: Optional[np.ndarray]) -> np.ndarray:
        """Replay the full current block plus visible non-masked tail rows."""
        cooldown_len = self._cooldown_len()
        if not self.extended_window_enabled or dllm_mask is None:
            return self._full_indices_np[:cooldown_len]
        dllm_mask = self._processing_window_view(dllm_mask)
        if dllm_mask.size <= cooldown_len:
            return self._full_indices_np[:cooldown_len]
        tail = dllm_mask[cooldown_len:]
        tail_non_mask = np.nonzero(tail != DLLM_MASKED)[0]
        if tail_non_mask.size == 0:
            return self._full_indices_np[:cooldown_len]
        tail_indices = tail_non_mask + cooldown_len
        count = cooldown_len + tail_indices.size
        self._processing_indices_buffer_np[:cooldown_len] = self._full_indices_np[:cooldown_len]
        self._processing_indices_buffer_np[cooldown_len:count] = tail_indices
        return self._processing_indices_buffer_np[:count]

    def _cooldown_indices(self, dllm_mask: Optional[np.ndarray]) -> torch.Tensor:
        cooldown_indices = self._build_cooldown_indices_np(dllm_mask)
        return self._store_indices(cooldown_indices)

    def _active_full_indices(self) -> torch.Tensor:
        return self._full_indices[:self._active_window_length()]

    def _active_full_indices_np(self) -> np.ndarray:
        return self._full_indices_np[:self._active_window_length()]

    def _arm_block_cooldown(self):
        """Force the next replay step to re-run only the current block."""
        cooldown_len = self._cooldown_len()
        self._uncached_positions_np.fill(False)
        if cooldown_len > 0:
            self._uncached_positions_np[:cooldown_len] = True
        self.cached_prefix_len = 0
        self.cooldown_triggered = True

    def _use_fixed_chunk_size_one_fast_path(self) -> bool:
        return self.fixed_chunk_size_one_enabled and self._use_prefix_frontier()

    @property
    def first_uncached_pos(self) -> int:
        return self.cached_prefix_len

    @first_uncached_pos.setter
    def first_uncached_pos(self, pos: int):
        self.cached_prefix_len = pos

    def _set_chunk1_frontier_state(self, first_uncached_pos: int, first_mask_pos: int):
        """Store the chunk-size-1 frontier state with clamped valid bounds."""
        max_len = self._active_window_length()
        self.first_uncached_pos = max(0, min(int(first_uncached_pos), max_len))
        self.first_mask_pos = max(self.first_uncached_pos, min(int(first_mask_pos), max_len))
        self._chunk1_frontier_initialized = True

    def _sync_chunk1_frontier_state(self, dllm_mask: np.ndarray):
        """Initialize chunk-size-1 frontiers lazily from the current block mask."""
        if not self._use_fixed_chunk_size_one_fast_path():
            return
        if self._chunk1_frontier_initialized:
            return
        dllm_mask = self._processing_window_view(dllm_mask) if self.extended_window_enabled else self._current_block_view(
            dllm_mask)
        first_mask_pos = self._leading_non_mask_prefix_len(dllm_mask)
        self._set_chunk1_frontier_state(self.first_uncached_pos, first_mask_pos)

    def _get_chunk1_emit_count(self) -> int:
        """Return how many contiguous query rows chunk-size-1 should materialize."""
        max_len = self._active_window_length()
        if self.first_uncached_pos >= max_len:
            return 0
        if self.first_mask_pos >= max_len:
            return max_len - self.first_uncached_pos
        return self.first_mask_pos - self.first_uncached_pos + 1

    def _fill_chunk1_processing_buffers(self,
                                        dst: np.ndarray,
                                        offset: int,
                                        processing_mask_row_indices_buffer: Optional[np.ndarray] = None,
                                        processing_mask_dense_offsets_buffer: Optional[np.ndarray] = None,
                                        processing_mask_offset: int = 0,
                                        seq_idx: int = 0) -> tuple[int, int]:
        """Emit the contiguous [first_uncached_pos, first_mask_pos] range."""
        count = self._get_chunk1_emit_count()
        if count > 0:
            start = self.first_uncached_pos
            dst[offset:offset + count] = self._full_indices_np[start:start + count]
        mask_count = 0
        if (count > 0 and processing_mask_row_indices_buffer is not None
                and processing_mask_dense_offsets_buffer is not None
                and self.first_mask_pos < self._active_window_length()):
            mask_row = self.first_mask_pos - self.first_uncached_pos
            if 0 <= mask_row < count:
                row_width = self._active_window_length()
                processing_mask_row_indices_buffer[processing_mask_offset] = offset + mask_row
                processing_mask_dense_offsets_buffer[processing_mask_offset] = (
                    seq_idx * row_width + self.first_mask_pos)
                mask_count = 1
        return count, mask_count

    def _fill_chunk1_processing_indices(self, dst: np.ndarray, offset: int) -> int:
        """Emit chunk-size-1 indices without sparse metadata."""
        count, _ = self._fill_chunk1_processing_buffers(dst, offset)
        return count

    def prepare_processing_plan(self, dllm_mask: np.ndarray) -> Optional[ProcessingPlan]:
        """Analyze the current block once and cache results for scheduler + materialization."""
        if not self._use_prefix_frontier():
            self._processing_plan = None
            return None
        plan = self._processing_plan
        if plan is not None:
            return plan

        dllm_mask = self._processing_window_view(dllm_mask)
        start = self.cached_prefix_len
        active_window_length = self._active_window_length()
        if start >= active_window_length:
            plan = ProcessingPlan(start=start, suffix_len=0, num_non_mask=0, num_mask_total=0)
            self._processing_plan = plan
            return plan

        suffix = dllm_mask[start:]
        is_masked = (suffix == DLLM_MASKED)
        suffix_len = int(suffix.size)
        num_mask_total = int(is_masked.sum())
        num_non_mask = suffix_len - num_mask_total
        last_non_mask_offset = -1
        first_mask_offset = -1
        if num_non_mask > 0:
            last_non_mask_offset = suffix_len - int(is_masked[::-1].argmin()) - 1
        if num_mask_total > 0:
            first_mask_offset = self._leading_non_mask_prefix_len(suffix)
        masked_rank = None
        if num_mask_total > 0 and not self._use_fixed_chunk_size_one_fast_path():
            masked_rank = np.cumsum(is_masked, dtype=np.int64) - 1
        plan = ProcessingPlan(start=start,
                              suffix_len=suffix_len,
                              num_non_mask=num_non_mask,
                              num_mask_total=num_mask_total,
                              last_non_mask_offset=last_non_mask_offset,
                              first_mask_offset=first_mask_offset,
                              is_masked=is_masked,
                              masked_rank=masked_rank)
        self._processing_plan = plan
        return plan

    def update_from_mask(self, dllm_mask: np.ndarray, mark_ready_if_all_left_non_mask: bool = False,
                         mark_ready_if_original_mode: bool = False, block_cooldown: bool = False,
                         dllm_mask_cur: Optional[np.ndarray] = None):
        """Update cached positions from the DLLM mask.

        Call order (per step): get_processing_indices() is called first (inputs_maker) to choose
        positions for the forward; then update_from_mask() is called after the forward (update_running)
        with dllm_mask=message mask before this step and dllm_mask_cur=output mask from this step.

        Args:
            dllm_mask: Per-position mask (DLLM_MASKED / non-masked); always used for cache update.
            mark_ready_if_all_left_non_mask: If True, mark cached when all tokens
                to the left are non-mask and the immediate right token (i+1) is non-mask.
            mark_ready_if_original_mode: If True (original cache), only when all tokens in block are
                non-mask mark all as cached; else mark none.
            block_cooldown: If True, detect when the current block becomes fully unmasked and
                schedule one extra full-block processing step before advancing.
            dllm_mask_cur: Current-step mask used to detect a fully unmasked block when cooldown is enabled.
        """
        self._clear_processing_plan()
        # Always use dllm_mask for cache update (original logic). When the provided mask spans
        # multiple blocks, align it to the current block tracked by this state (last block).
        dllm_mask = self._processing_window_view(dllm_mask)
        if self._use_fixed_chunk_size_one_fast_path() and mark_ready_if_all_left_non_mask and not block_cooldown:
            self._sync_chunk1_frontier_state(dllm_mask)
            next_first_uncached_pos = self.first_mask_pos
            next_first_mask_pos = next_first_uncached_pos + 1
            if dllm_mask_cur is not None:
                cur_block = self._current_block_view(dllm_mask_cur)
                if len(cur_block) == self.block_length and np.all(cur_block != DLLM_MASKED):
                    next_first_mask_pos = max(next_first_mask_pos, self.block_length)
            self._set_chunk1_frontier_state(next_first_uncached_pos, next_first_mask_pos)
            return
        if mark_ready_if_original_mode:
            if np.all(dllm_mask != DLLM_MASKED):
                self._uncached_positions_np.fill(False)
        elif mark_ready_if_all_left_non_mask:
            prefix_len = self._leading_non_mask_prefix_len(dllm_mask)
            if self._use_prefix_frontier():
                if prefix_len > self.cached_prefix_len:
                    self.cached_prefix_len = prefix_len
            elif prefix_len > 0:
                self._uncached_positions_np[:prefix_len] = False
        else:
            ready = (dllm_mask != DLLM_MASKED)
            if ready.size > 1:
                ready[:-1] &= (dllm_mask[1:] != DLLM_MASKED)
            self.mark_cached(ready)

        if (block_cooldown and dllm_mask_cur is not None and not self.cooldown_triggered
                and not self.cooldown_consumed):
            cur_block = self._current_block_view(dllm_mask_cur)
            full_block_unmasked = (len(cur_block) == self.block_length and np.all(cur_block != DLLM_MASKED))
            if full_block_unmasked:
                self._arm_block_cooldown()

        if self.cooldown_consumed:
            self.cooldown_triggered = False
            self.cooldown_consumed = False

    def get_processing_stats(self, dllm_mask: np.ndarray) -> tuple[int, int]:
        """Return (num_uncached_non_mask, num_uncached_mask) for the current block. Lightweight counts only."""
        if self._use_fixed_chunk_size_one_fast_path():
            self._sync_chunk1_frontier_state(dllm_mask)
            max_len = self._active_window_length()
            first_uncached_pos = self.first_uncached_pos
            if first_uncached_pos >= max_len:
                return (0, 0)
            first_mask_pos = self.first_mask_pos
            if first_mask_pos >= max_len:
                return (max_len - first_uncached_pos, 0)
            return (first_mask_pos - first_uncached_pos, max_len - first_mask_pos)
        if self._use_prefix_frontier():
            plan = self.prepare_processing_plan(dllm_mask)
            if plan is None:
                return (0, 0)
            return (plan.num_non_mask, plan.num_mask_total)

        indices = self.uncached_positions[:self._active_window_length()].nonzero(as_tuple=False).squeeze(-1)
        if indices.numel() == 0:
            return (0, 0)
        dllm_mask = self._processing_window_view(dllm_mask)
        uncached_np = indices.numpy() if indices.numel() > 0 else np.array([], dtype=np.int64)
        is_masked = (dllm_mask[uncached_np] == DLLM_MASKED)
        num_non_mask = int((~is_masked).sum())
        num_mask = int(is_masked.sum())
        return (num_non_mask, num_mask)

    def get_processing_indices(self,
                               dllm_mask: Optional[np.ndarray] = None,
                               force_chunk_size_one: bool = False,
                               chunk_size_override: Optional[int] = None) -> torch.Tensor:
        # Always return a CPU tensor (engine will pack into its pinned pool).
        # When chunked decode is on, do not return full indices on warmup.
        if self.needs_warmup and not self.chunked_decode_enabled:
            self.needs_warmup = False
            return self._active_full_indices()
        if self.needs_warmup:
            self.needs_warmup = False
        # Chunk-size-0 scheduling is temporarily disabled. Keep the arg for
        # compatibility, but always run the non-AR chunked-decode path.
        _ = force_chunk_size_one

        if self._use_prefix_frontier():
            if self.cooldown_triggered:
                self.cooldown_consumed = True
                return self._cooldown_indices(dllm_mask)
            if self._use_fixed_chunk_size_one_fast_path():
                self._sync_chunk1_frontier_state(dllm_mask)
                start = self.first_uncached_pos
                max_len = self._active_window_length()
                if start >= max_len:
                    if self.chunked_decode_enabled:
                        self._processing_indices_buffer_np[0] = max_len - 1
                        return self._processing_indices_buffer[:1]
                    return self._active_full_indices()
                count = self._fill_chunk1_processing_indices(self._processing_indices_buffer_np, 0)
                return self._processing_indices_buffer[:count]

            plan = self.prepare_processing_plan(dllm_mask)
            start = self.cached_prefix_len
            active_window_length = self._active_window_length()
            if start >= active_window_length:
                if self.chunked_decode_enabled:
                    self._processing_indices_buffer_np[0] = active_window_length - 1
                    return self._processing_indices_buffer[:1]
                return self._active_full_indices()

            indices = self._active_full_indices()[start:]
            if (not self.original_cache_enabled and self.chunked_decode_enabled and self.chunk_size >= 0
                    and dllm_mask is not None and len(dllm_mask) >= active_window_length):
                cap = self._this_step_num_processing_mask if self._this_step_num_processing_mask is not None else None
                indices = self._apply_chunked_decode_prefix(plan,
                                                            num_retain_masked_cap=cap,
                                                            chunk_size_override=chunk_size_override)
                self._this_step_num_processing_mask = None
            return indices

        indices = self.uncached_positions[:self._active_window_length()].nonzero(as_tuple=False).squeeze(-1)
        if indices.numel() == 0:
            # When chunked decode: 0 uncached means block is done. Return only last position (1 token) so we run
            # one more forward for update_token_ids to add new block, without re-processing full block (matches
            # Retains fewer "32" steps and more "1" steps in prefix-frontier mode.
            if self.chunked_decode_enabled:
                return torch.tensor([self._active_window_length() - 1], dtype=indices.dtype)
            return self._active_full_indices()

        # Chunked decode: keep all uncached non-mask, then add masked left-to-right up to chunk_size.
        # When cooldown was triggered this iteration, do not chunk: return the whole block.
        # Original cache: always process full block (skip chunking).
        if (not self.original_cache_enabled and self.chunked_decode_enabled and self.chunk_size >= 0
                and dllm_mask is not None and len(dllm_mask) >= self.block_length and not self.cooldown_triggered):
            # When the mask covers multiple blocks, apply chunking using only the last block,
            # which is the one represented by uncached_positions.
            dllm_mask_block = dllm_mask[-self.block_length:]
            cap = self._this_step_num_processing_mask if self._this_step_num_processing_mask is not None else None
            indices = self._apply_chunked_decode(indices,
                                                 dllm_mask_block,
                                                 num_retain_masked_cap=cap,
                                                 chunk_size_override=chunk_size_override)
            self._this_step_num_processing_mask = None  # one-shot use
        elif self.cooldown_triggered:
            indices = self._active_full_indices()
            self.cooldown_consumed = True  # cleared in update_from_mask after this step so cooldown only once per block
        if indices.numel() == 32:
            pass # for debugging
        return indices

    def _apply_chunked_decode(
        self,
        uncached: torch.Tensor,
        dllm_mask: np.ndarray,
        num_retain_masked_cap: Optional[int] = None,
        chunk_size_override: Optional[int] = None,
    ) -> torch.Tensor:
        """Restrict uncached indices: all non-mask first, then masks L-to-R up to cap (or chunk_size)."""
        uncached_np = uncached.numpy() if uncached.numel() > 0 else np.array([], dtype=np.int64)
        if uncached_np.size == 0:
            return uncached
        is_masked = (dllm_mask[uncached_np] == DLLM_MASKED)
        uncached_non_mask = uncached_np[~is_masked]
        uncached_mask = uncached_np[is_masked]  # already ascending (nonzero order)
        num_non_mask = uncached_non_mask.size
        effective_chunk_size = max(1, self.chunk_size if chunk_size_override is None else int(chunk_size_override))
        if num_retain_masked_cap is not None:
            # Explicit scheduler override: allow 0 so the scheduler can fully defer masked work.
            need_masked = max(0, num_retain_masked_cap)
        elif uncached_mask.size > 0:
            # Fixed chunked decode: always retain at least one masked token when any remain.
            # This preserves forward progress for chunk_size < block_length and avoids
            # starving sequences that otherwise keep cycling on already-unmasked tokens.
            need_masked = max(1, effective_chunk_size - num_non_mask)
        else:
            need_masked = max(0, effective_chunk_size - num_non_mask)
        retain_cap = max(1, need_masked)
        num_retain_masked = min(uncached_mask.size, retain_cap) if uncached_mask.size > 0 else 0
        if num_retain_masked >= uncached_mask.size:
            result = uncached_np
        else:
            masked_rank = np.cumsum(is_masked, dtype=np.int64) - 1
            keep_masked = is_masked & (masked_rank < num_retain_masked)
            keep = (~is_masked) | keep_masked
            result = uncached_np[keep]
        if len(result) == 32:
            pass # for debugging
        return torch.from_numpy(result.copy())

    def _compute_chunked_decode_plan_count(self, plan: ProcessingPlan, num_retain_masked_cap: Optional[int] = None,
                                           chunk_size_override: Optional[int] = None) -> int:
        """Return materialized processing length for the cached plan."""
        if plan.suffix_len == 0:
            return 0
        effective_chunk_size = max(1, self.chunk_size if chunk_size_override is None else int(chunk_size_override))
        if num_retain_masked_cap is not None:
            need_masked = num_retain_masked_cap
        else:
            need_masked = max(0, effective_chunk_size - plan.num_non_mask)
        retain_cap = max(1, need_masked)
        num_retain_masked = min(plan.num_mask_total, retain_cap) if plan.num_mask_total > 0 else 0
        return plan.num_non_mask + num_retain_masked

    def fill_processing_indices(self, dst: np.ndarray, offset: int, dllm_mask: np.ndarray,
                                force_chunk_size_one: bool = False,
                                chunk_size_override: Optional[int] = None) -> int:
        """Write processing indices directly into a destination host buffer."""
        count, _ = self.fill_processing_buffers(dst,
                                               offset,
                                               dllm_mask,
                                               force_chunk_size_one=force_chunk_size_one,
                                               chunk_size_override=chunk_size_override)
        return count

    def fill_processing_buffers(self,
                                dst: np.ndarray,
                                offset: int,
                                dllm_mask: np.ndarray,
                                force_chunk_size_one: bool = False,
                                chunk_size_override: Optional[int] = None,
                                processing_mask_row_indices_buffer: Optional[np.ndarray] = None,
                                processing_mask_dense_offsets_buffer: Optional[np.ndarray] = None,
                                processing_mask_offset: int = 0,
                                seq_idx: int = 0) -> tuple[int, int]:
        """Write processing indices and sparse mask metadata into shared buffers."""
        # Chunk-size-0 scheduling is temporarily disabled. Keep the arg for
        # compatibility, but always run the non-AR chunked-decode path.
        _ = force_chunk_size_one
        if self.needs_warmup and not self.chunked_decode_enabled:
            self.needs_warmup = False
            return self._fill_stored_indices(dst, offset, self._active_full_indices_np()), 0
        if self.needs_warmup:
            self.needs_warmup = False

        if self._use_prefix_frontier():
            if self.cooldown_triggered:
                self.cooldown_consumed = True
                cooldown_indices = self._build_cooldown_indices_np(dllm_mask)
                return self._fill_stored_indices(dst, offset, cooldown_indices), 0
            if self._use_fixed_chunk_size_one_fast_path():
                self._sync_chunk1_frontier_state(dllm_mask)
                start = self.first_uncached_pos
                if start >= self.block_length:
                    if self.chunked_decode_enabled:
                        dst[offset] = self.block_length - 1
                        return 1, 0
                    return self._fill_stored_indices(dst, offset, self._active_full_indices_np()), 0
                return self._fill_chunk1_processing_buffers(
                    dst,
                    offset,
                    processing_mask_row_indices_buffer=processing_mask_row_indices_buffer,
                    processing_mask_dense_offsets_buffer=processing_mask_dense_offsets_buffer,
                    processing_mask_offset=processing_mask_offset,
                    seq_idx=seq_idx)

            plan = self.prepare_processing_plan(dllm_mask)
            start = plan.start
            active_window_length = self._active_window_length()
            if start >= active_window_length:
                if self.chunked_decode_enabled:
                    dst[offset] = active_window_length - 1
                    return 1, 0
                return self._fill_stored_indices(dst, offset, self._active_full_indices_np()), 0

            cap = self._this_step_num_processing_mask if self._this_step_num_processing_mask is not None else None
            count, mask_count = self._fill_chunked_decode_prefix(
                dst,
                offset,
                plan,
                num_retain_masked_cap=cap,
                chunk_size_override=chunk_size_override,
                processing_mask_row_indices_buffer=processing_mask_row_indices_buffer,
                processing_mask_dense_offsets_buffer=processing_mask_dense_offsets_buffer,
                processing_mask_offset=processing_mask_offset,
                seq_idx=seq_idx)
            self._this_step_num_processing_mask = None
            return count, mask_count

        indices = self.get_processing_indices(dllm_mask=dllm_mask,
                                              force_chunk_size_one=force_chunk_size_one,
                                              chunk_size_override=chunk_size_override)
        count = indices.numel()
        if count > 0:
            dst[offset:offset + count] = indices.numpy()
        return count, 0

    def _fill_chunked_decode_prefix(self,
                                    dst: np.ndarray,
                                    offset: int,
                                    plan: ProcessingPlan,
                                    num_retain_masked_cap: Optional[int] = None,
                                    chunk_size_override: Optional[int] = None,
                                    processing_mask_row_indices_buffer: Optional[np.ndarray] = None,
                                    processing_mask_dense_offsets_buffer: Optional[np.ndarray] = None,
                                    processing_mask_offset: int = 0,
                                    seq_idx: int = 0) -> tuple[int, int]:
        """Write prefix-frontier chunked decode indices directly to a host buffer."""
        start = plan.start
        if plan.suffix_len == 0:
            return 0, 0

        effective_chunk_size = max(1, self.chunk_size if chunk_size_override is None else int(chunk_size_override))

        if num_retain_masked_cap is not None:
            need_masked = num_retain_masked_cap
        else:
            need_masked = max(1, effective_chunk_size - plan.num_non_mask) # max(1, effective_chunk_size - plan.num_non_mask)
        num_retain_masked = min(plan.num_mask_total, need_masked) if plan.num_mask_total > 0 else 0

        if num_retain_masked >= plan.num_mask_total:
            suffix_len = plan.suffix_len
            result = self._full_indices_np[start:start + suffix_len]
            dst[offset:offset + suffix_len] = result
            selected_is_masked = plan.is_masked
        else:
            keep = (~plan.is_masked)
            if num_retain_masked > 0 and plan.masked_rank is not None:
                keep = keep | (plan.is_masked & (plan.masked_rank < num_retain_masked))
            result = self._full_indices_np[start:start + plan.suffix_len][keep]
            selected_is_masked = plan.is_masked[keep]
            suffix_len = result.size
            if suffix_len > 0:
                dst[offset:offset + suffix_len] = result

        mask_count = 0
        if processing_mask_row_indices_buffer is not None and processing_mask_dense_offsets_buffer is not None and suffix_len > 0:
            mask_rows = np.nonzero(selected_is_masked)[0]
            mask_count = int(mask_rows.size)
            if mask_count > 0:
                mask_slice = slice(processing_mask_offset, processing_mask_offset + mask_count)
                processing_mask_row_indices_buffer[mask_slice] = offset + mask_rows
                processing_mask_dense_offsets_buffer[mask_slice] = (
                    seq_idx * self._active_window_length() + result[selected_is_masked])
        return suffix_len, mask_count

    def _apply_chunked_decode_prefix(
        self,
        plan: Optional[ProcessingPlan],
        num_retain_masked_cap: Optional[int] = None,
        chunk_size_override: Optional[int] = None,
    ) -> torch.Tensor:
        """Chunked decode selection when cached positions are a contiguous prefix."""
        if plan is None or plan.start >= self._active_window_length():
            return self._processing_indices_buffer[:0]
        count = self._fill_chunked_decode_prefix(self._processing_indices_buffer_np,
                                                 0,
                                                 plan,
                                                 num_retain_masked_cap=num_retain_masked_cap,
                                                 chunk_size_override=chunk_size_override)
        return self._processing_indices_buffer[:count]


@dataclass
class SchedulerSequenceDLLM(SchedulerSequenceDefault):

    # For dllm
    history_dllm_mask: HistoryDLLMMask = field(default_factory=HistoryDLLMMask)
    dllm_config: DLLMConfig | None = None

    def __post_init__(self):
        """Post init."""
        super().__post_init__()
        self._num_valid_ids: int = len(self.history_cache)
        # Boundary block id (global block index): the last block containing prompt-valid tokens
        # for current INPUTS round.
        self._boundary_block_id: Optional[int] = None
        # Chunk-size-0 scheduling is temporarily disabled, so this stays False.
        self._chunk_size_zero_ar_this_step: bool = False
        self._strategy: DLLMSequenceStrategy = self._seq_meta.strategy
        self._delayed_cache_state: DelayedCacheState | None = None
        cfg = self.dllm_config
        if self._strategy.enable_delayed_cache:
            chunked_decode = bool(cfg and cfg.chunked_decode_enabled)
            chunk_sz = cfg.chunk_size if cfg else 0
            original_cache = cfg.original_cache if cfg else False
            self._delayed_cache_state = DelayedCacheState.new(
                self.dllm_block_length,
                window_length=self.max_processing_window_length,
                chunked_decode_enabled=chunked_decode,
                chunk_size=chunk_sz,
                original_cache_enabled=original_cache,
                fixed_chunk_size_one_enabled=_use_fixed_chunk_size_one_fast_path_cfg(cfg),
                extended_window_enabled=_use_extended_delayed_cache_window_cfg(cfg),
            )
        self._dllm_processed_tokens: int = 0
        self._dllm_decode_steps: int = 0

    @property
    def dllm_mask(self):
        start = self.num_history_ids
        end = start + self._num_token_ids
        return self.history_dllm_mask._token_ids[start:end]

    @property
    def processing_window_token_ids(self) -> np.ndarray:
        """Return the fixed-width active token window used by delayed cache."""
        token_ids = self.token_ids
        if not self.extended_window_enabled:
            return token_ids
        self._ensure_processing_window_suffix(extended_window_active=True)
        token_ids = self.token_ids
        return token_ids[:self.processing_window_length]

    @property
    def processing_window_dllm_mask(self) -> np.ndarray:
        """Return the fixed-width active DLLM mask window used by delayed cache."""
        dllm_mask = self.dllm_mask
        if not self.extended_window_enabled:
            return dllm_mask
        self._ensure_processing_window_suffix(extended_window_active=True)
        dllm_mask = self.dllm_mask
        return dllm_mask[:self.processing_window_length]

    def _prefill_window_length(self) -> int:
        """Return prompt-visible length plus block padding, excluding extended tail."""
        current_valid = max(0, self.num_valid_ids - self.num_history_ids)
        if current_valid == 0:
            return 0
        block_length = self.dllm_block_length
        return ((current_valid + block_length - 1) // block_length) * block_length

    def get_prefill_token_ids(self) -> np.ndarray:
        """Return the prefill token view without the extended-window suffix."""
        return self.token_ids[:self._prefill_window_length()]

    def get_prefill_dllm_mask(self) -> np.ndarray:
        """Return the prefill DLLM mask without the extended-window suffix."""
        return self.dllm_mask[:self._prefill_window_length()]

    def get_prefill_token_count(self) -> int:
        """Return the logical prefill token count used for scheduling."""
        return self._prefill_window_length()

    @property
    def num_valid_ids(self):
        return self._num_valid_ids

    @property
    def generated_ids(self) -> np.ndarray:
        end = self.num_valid_ids
        start = end - self.num_new_tokens
        return self.history_cache._token_ids[start:end]

    @property
    def all_dllm_mask(self):
        return self.history_dllm_mask._token_ids[:self.num_all_ids]

    @property
    def dllm_block_length(self):
        return self._strategy.block_size

    @property
    def dllm_mask_token(self):
        return self._strategy.dllm_mask_token

    @property
    def extended_window_enabled(self) -> bool:
        cfg = self.dllm_config
        return _use_extended_delayed_cache_window_cfg(cfg)

    @property
    def processing_window_length(self) -> int:
        cfg = self.dllm_config
        if cfg is None:
            return self.dllm_block_length
        return getattr(cfg, 'processing_window_length', self.dllm_block_length)

    @property
    def max_processing_window_length(self) -> int:
        cfg = self.dllm_config
        if cfg is None:
            return self.dllm_block_length
        return getattr(cfg, 'max_processing_window_length', self.dllm_block_length)

    @property
    def delayed_cache_enabled(self) -> bool:
        return self._delayed_cache_state is not None

    def _reset_delayed_cache_state(self):
        if self._delayed_cache_state is not None:
            self._delayed_cache_state.reset()

    def set_step(self, step: int):
        # Strip phantom extended-window suffix before base class computes
        # num_all_ids = _num_history_ids + _num_token_ids.  Without this,
        # _ensure_processing_window_suffix's extra tokens inflate num_all_ids and
        # set wrong _num_token_ids after KV-cache eviction re-prefill.
        if (self.extended_window_enabled
                and self._num_token_ids >= self.processing_window_length):
            phantom_suffix = self.processing_window_length - self.dllm_block_length
            self._num_token_ids -= phantom_suffix
        super().set_step(step)
        self._reset_delayed_cache_state()

    @contextmanager
    def _delayed_cache_mode(self, extended_window_active: bool):
        state = self._delayed_cache_state
        if state is None:
            yield
            return
        prev = state.extended_window_enabled
        state.extended_window_enabled = bool(extended_window_active)
        try:
            yield
        finally:
            state.extended_window_enabled = prev

    def get_token_ids_for_iteration(self, extended_window_active: Optional[bool] = None) -> np.ndarray:
        """Return token ids for the selected scheduling path."""
        if extended_window_active is None:
            extended_window_active = self.extended_window_enabled
        if not extended_window_active:
            return self.get_token_ids_for_base_window()
        return self.get_token_ids_for_extended_window()

    def get_token_ids_for_base_window(self) -> np.ndarray:
        """Return the current base-window token prefix."""
        return self.token_ids[:self.dllm_block_length]

    def get_token_ids_for_extended_window(self) -> np.ndarray:
        """Return the active extended-window token ids for this iteration."""
        return self.processing_window_token_ids

    def get_dllm_mask_for_iteration(self, extended_window_active: Optional[bool] = None) -> np.ndarray:
        """Return DLLM mask rows for the selected scheduling path."""
        if extended_window_active is None:
            extended_window_active = self.extended_window_enabled
        if not extended_window_active:
            return self.get_dllm_mask_for_base_window()
        return self.get_dllm_mask_for_extended_window()

    def get_dllm_mask_for_base_window(self) -> np.ndarray:
        """Return the current base-window mask prefix."""
        return self.dllm_mask[:self.dllm_block_length]

    def get_dllm_mask_for_extended_window(self) -> np.ndarray:
        """Return the active extended-window mask rows for this iteration."""
        return self.processing_window_dllm_mask

    def _update_delayed_cache_state_from_masks(self,
                                               prev_mask: np.ndarray,
                                               current_step_mask: np.ndarray = None,
                                               extended_window_active: Optional[bool] = None):
        """Update delayed cache from mask.

        Always pass existing mask for cache update so newly unmasked tokens
        get one more iteration."""
        if extended_window_active is None:
            extended_window_active = self.extended_window_enabled
        cfg = self.dllm_config
        mark_ready_if_all_left_non_mask = bool(cfg and cfg.chunked_decode_enabled)
        mark_ready_if_original_mode = bool(cfg and cfg.original_cache)
        block_cooldown = bool(cfg and cfg.block_cooldown)
        dllm_mask_cur = current_step_mask if block_cooldown else None
        with self._delayed_cache_mode(extended_window_active):
            self._delayed_cache_state.update_from_mask(
                prev_mask,
                mark_ready_if_all_left_non_mask=mark_ready_if_all_left_non_mask,
                mark_ready_if_original_mode=mark_ready_if_original_mode,
                block_cooldown=block_cooldown,
                dllm_mask_cur=dllm_mask_cur,
            )

    def _update_delayed_cache_state(self,
                                    current_step_mask: np.ndarray = None,
                                    extended_window_active: Optional[bool] = None):
        self._update_delayed_cache_state_from_masks(
            self.get_dllm_mask_for_iteration(extended_window_active),
            current_step_mask=current_step_mask,
            extended_window_active=extended_window_active)

    def _compute_chunk_size_zero_mode(self) -> tuple[bool, bool]:
        # Chunk-size-0 AR mode is temporarily disabled to keep scheduling on the
        # simpler chunked-decode path. Preserve the method for future recovery.
        self._chunk_size_zero_ar_this_step = False
        return False, False

    def prepare_processing_plan(self, extended_window_active: Optional[bool] = None) -> Optional[ProcessingPlan]:
        """Prepare cached chunked-decode analysis for this step."""
        if self._delayed_cache_state is None:
            return None
        if extended_window_active is None:
            extended_window_active = self.extended_window_enabled
        if extended_window_active:
            self._ensure_processing_window_suffix(extended_window_active=True)
        with self._delayed_cache_mode(extended_window_active):
            return self._delayed_cache_state.prepare_processing_plan(
                self.get_dllm_mask_for_iteration(extended_window_active))

    def fill_processing_indices(self,
                                dst: np.ndarray,
                                offset: int,
                                extended_window_active: Optional[bool] = None,
                                chunk_size_override: Optional[int] = None) -> int:
        """Write this sequence's processing indices directly into a host buffer."""
        if self._delayed_cache_state is None:
            return 0
        if extended_window_active is None:
            extended_window_active = self.extended_window_enabled
        if extended_window_active:
            self._ensure_processing_window_suffix(extended_window_active=True)
        with self._delayed_cache_mode(extended_window_active):
            return self._delayed_cache_state.fill_processing_indices(
                dst,
                offset,
                self.get_dllm_mask_for_iteration(extended_window_active),
                chunk_size_override=chunk_size_override)

    def fill_processing_buffers_base_window(self,
                                            processing_indices_buffer: np.ndarray,
                                            processing_offset: int = 0,
                                            processing_mask_row_indices_buffer: np.ndarray = None,
                                            processing_mask_dense_offsets_buffer: np.ndarray = None,
                                            processing_mask_offset: int = 0,
                                            seq_idx: int = 0,
                                            chunk_size_override: Optional[int] = None) -> tuple[int, int]:
        """Write base-window processing data into shared host buffers."""
        state = self._delayed_cache_state
        if state is None:
            return 0, 0
        dllm_mask = self.get_dllm_mask_for_base_window()
        if state.extended_window_enabled:
            with self._delayed_cache_mode(False):
                return state.fill_processing_buffers(
                    processing_indices_buffer,
                    processing_offset,
                    dllm_mask,
                    chunk_size_override=chunk_size_override,
                    processing_mask_row_indices_buffer=processing_mask_row_indices_buffer,
                    processing_mask_dense_offsets_buffer=processing_mask_dense_offsets_buffer,
                    processing_mask_offset=processing_mask_offset,
                    seq_idx=seq_idx)
        return state.fill_processing_buffers(
            processing_indices_buffer,
            processing_offset,
            dllm_mask,
            chunk_size_override=chunk_size_override,
            processing_mask_row_indices_buffer=processing_mask_row_indices_buffer,
            processing_mask_dense_offsets_buffer=processing_mask_dense_offsets_buffer,
            processing_mask_offset=processing_mask_offset,
            seq_idx=seq_idx)

    def fill_processing_buffers_extended_window(self,
                                                processing_indices_buffer: np.ndarray,
                                                processing_offset: int = 0,
                                                processing_mask_row_indices_buffer: np.ndarray = None,
                                                processing_mask_dense_offsets_buffer: np.ndarray = None,
                                                processing_mask_offset: int = 0,
                                                seq_idx: int = 0,
                                                chunk_size_override: Optional[int] = None) -> tuple[int, int]:
        """Write extended-window processing data into shared host buffers."""
        state = self._delayed_cache_state
        if state is None:
            return 0, 0
        dllm_mask = self.get_dllm_mask_for_extended_window()
        if not state.extended_window_enabled:
            with self._delayed_cache_mode(True):
                return state.fill_processing_buffers(
                    processing_indices_buffer,
                    processing_offset,
                    dllm_mask,
                    chunk_size_override=chunk_size_override,
                    processing_mask_row_indices_buffer=processing_mask_row_indices_buffer,
                    processing_mask_dense_offsets_buffer=processing_mask_dense_offsets_buffer,
                    processing_mask_offset=processing_mask_offset,
                    seq_idx=seq_idx)
        return state.fill_processing_buffers(
            processing_indices_buffer,
            processing_offset,
            dllm_mask,
            chunk_size_override=chunk_size_override,
            processing_mask_row_indices_buffer=processing_mask_row_indices_buffer,
            processing_mask_dense_offsets_buffer=processing_mask_dense_offsets_buffer,
            processing_mask_offset=processing_mask_offset,
            seq_idx=seq_idx)

    def fill_processing_buffers(self,
                                processing_indices_buffer: np.ndarray,
                                processing_offset: int = 0,
                                processing_mask_row_indices_buffer: np.ndarray = None,
                                processing_mask_dense_offsets_buffer: np.ndarray = None,
                                processing_mask_offset: int = 0,
                                seq_idx: int = 0,
                                extended_window_active: Optional[bool] = None,
                                chunk_size_override: Optional[int] = None) -> tuple[int, int]:
        """Write this sequence's processing data into shared host buffers."""
        if extended_window_active is None:
            extended_window_active = self.extended_window_enabled
        if extended_window_active:
            return self.fill_processing_buffers_extended_window(
                processing_indices_buffer,
                processing_offset=processing_offset,
                processing_mask_row_indices_buffer=processing_mask_row_indices_buffer,
                processing_mask_dense_offsets_buffer=processing_mask_dense_offsets_buffer,
                processing_mask_offset=processing_mask_offset,
                seq_idx=seq_idx,
                chunk_size_override=chunk_size_override)
        return self.fill_processing_buffers_base_window(
            processing_indices_buffer,
            processing_offset=processing_offset,
            processing_mask_row_indices_buffer=processing_mask_row_indices_buffer,
            processing_mask_dense_offsets_buffer=processing_mask_dense_offsets_buffer,
            processing_mask_offset=processing_mask_offset,
            seq_idx=seq_idx,
            chunk_size_override=chunk_size_override)

    def compute_local_processing_indices(self) -> tuple[np.ndarray, int]:
        """Compute owned local processing indices for tests and local callers."""
        if self._delayed_cache_state is None:
            return np.empty((0, ), dtype=np.int64), 0
        self._ensure_processing_window_suffix(extended_window_active=True)
        local_indices = np.empty((self.max_processing_window_length, ), dtype=np.int64)
        count, _ = self._delayed_cache_state.fill_processing_buffers(
            local_indices,
            0,
            self.dllm_mask,
        )
        return local_indices[:count].copy(), count

    def get_processing_indices(self, extended_window_active: Optional[bool] = None) -> torch.Tensor:
        if extended_window_active is None:
            extended_window_active = self.extended_window_enabled
        if extended_window_active:
            self._ensure_processing_window_suffix(extended_window_active=True)
        with self._delayed_cache_mode(extended_window_active):
            indices = self._delayed_cache_state.get_processing_indices(
                dllm_mask=self.get_dllm_mask_for_iteration(extended_window_active))
        # NOTE: sparse kernels assume each per-sequence slice is sorted
        # ascending, so keep the natural torch.nonzero ordering.
        return indices

    def is_chunk_size_zero_ar_this_step(self) -> bool:
        """Chunk-size-0 AR mode is temporarily disabled."""
        return bool(self._chunk_size_zero_ar_this_step)

    def use_fixed_chunk_size_one_fast_path(self) -> bool:
        """Return whether this sequence uses the simplified chunk-size-1 scheduling path."""
        return bool(self._delayed_cache_state and self._delayed_cache_state.fixed_chunk_size_one_enabled)

    def get_chunked_decode_stats(self, extended_window_active: Optional[bool] = None) -> tuple[int, int]:
        """Return (num_uncached_non_mask, num_uncached_mask) for current block. For scheduler stats aggregation."""
        if self._delayed_cache_state is None or not self._delayed_cache_state.chunked_decode_enabled:
            return (0, 0)
        if extended_window_active is None:
            extended_window_active = self.extended_window_enabled
        self.prepare_processing_plan(extended_window_active=extended_window_active)
        with self._delayed_cache_mode(extended_window_active):
            return self._delayed_cache_state.get_processing_stats(
                self.get_dllm_mask_for_iteration(extended_window_active))

    def consume_rollover_only_step(self) -> bool:
        delayed_state = self._delayed_cache_state
        if delayed_state is None:
            return False
        rollover_only = delayed_state._last_step_rollover_only
        delayed_state._last_step_rollover_only = False
        return rollover_only

    def set_this_step_num_processing_mask(self, n: int) -> None:
        """Set per-step override for how many mask tokens to process this forward (used by chunked-decode scheduler)."""
        if self._delayed_cache_state is not None:
            self._delayed_cache_state._this_step_num_processing_mask = n

    def record_decode_stats(self, processed_tokens: int):
        self._dllm_decode_steps += 1
        self._dllm_processed_tokens += processed_tokens

    def get_dllm_request_stats(self) -> Dict[str, int]:
        return dict(processed_tokens=self._dllm_processed_tokens,
                    decode_steps=self._dllm_decode_steps)

    def set_stop_pos(self, pos: int):
        dllm_block_length = self.dllm_block_length
        val = dllm_block_length - pos - 1
        self._num_valid_ids -= val
        self.num_new_tokens -= val

    def _ensure_processing_window_suffix(self, extended_window_active: Optional[bool] = None):
        """Append masked placeholders so the active decode window reaches target length."""
        if extended_window_active is None:
            extended_window_active = self.extended_window_enabled
        if not extended_window_active:
            return
        target = self.processing_window_length
        current = self._num_token_ids
        if current >= target:
            return
        append = target - current
        dllm_mask_token = self.dllm_mask_token
        cache_store = self.history_cache
        mask_store = self.history_dllm_mask
        start = self.num_history_ids + current
        end = start + append
        cache_store.reserve(end)
        mask_store.reserve(end)
        cache_store._num_real = max(cache_store._num_real, end)
        mask_store._num_real = max(mask_store._num_real, end)
        cache_store._token_ids[start:end].fill(dllm_mask_token)
        mask_store._token_ids[start:end].fill(DLLM_MASKED)
        self._num_token_ids = target

    def _shift_decode_window(self, token_ids: np.ndarray, dllm_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Slide the active decode window by one cache block and refill masked tail."""
        dllm_block_length = self.dllm_block_length
        target = self.processing_window_length
        keep_ids = token_ids[dllm_block_length:]
        keep_mask = dllm_mask[dllm_block_length:]
        append = max(0, target - keep_ids.size)
        if append > 0:
            pad_ids = np.full((append, ), self.dllm_mask_token, dtype=token_ids.dtype)
            pad_mask = np.full((append, ), DLLM_MASKED, dtype=dllm_mask.dtype)
            keep_ids = np.concatenate([keep_ids, pad_ids])
            keep_mask = np.concatenate([keep_mask, pad_mask])
        return keep_ids[:target], keep_mask[:target]

    def _shift_decode_window_mask(self, dllm_mask: np.ndarray) -> np.ndarray:
        """Slide only the mask window by one cache block and refill masked tail."""
        dllm_block_length = self.dllm_block_length
        target = self.processing_window_length
        keep_mask = dllm_mask[dllm_block_length:]
        append = max(0, target - keep_mask.size)
        if append > 0:
            pad_mask = np.full((append, ), DLLM_MASKED, dtype=dllm_mask.dtype)
            keep_mask = np.concatenate([keep_mask, pad_mask])
        return keep_mask[:target]

    def _update_token_ids_inputs(self, token_ids: np.ndarray, dllm_mask: np.ndarray):
        """Append tokens."""
        num_tokens = len(token_ids)
        dllm_block_length = self.dllm_block_length
        dllm_mask_token = self.dllm_mask_token
        new_token_ids = [token_ids]
        new_dllm_mask = [dllm_mask]

        # add uncached tokens in token_ids
        # for example, [cccc cccc uumm], the [uu] in last block is remain valid.
        num_remain_valid = self.num_valid_ids - self.num_history_ids
        if num_remain_valid != 0:
            prev_token_ids = self.valid_ids[-num_remain_valid:]
            prev_dllm_mask = np.full_like(prev_token_ids, DLLM_UNMASKED, dtype=DLLM_MASK_DTYPE)
            new_token_ids = [prev_token_ids] + new_token_ids
            new_dllm_mask = [prev_dllm_mask] + new_dllm_mask
            self.history_cache.resize(self.num_history_ids)
            self.history_dllm_mask.resize(self.num_history_ids)
            num_tokens += num_remain_valid

        # pad to align with dllm_block_length
        num_pad = (-num_tokens) % dllm_block_length
        if num_pad > 0:
            pad_ids = np.full_like(token_ids, dllm_mask_token, shape=(num_pad, ))
            pad_mask = np.full_like(dllm_mask, DLLM_MASKED, shape=(num_pad, ))
            new_token_ids += [pad_ids]
            new_dllm_mask += [pad_mask]

        token_ids = np.concatenate(new_token_ids)
        dllm_mask = np.concatenate(new_dllm_mask)

        assert len(token_ids) % dllm_block_length == 0

        self.history_cache.append(token_ids)
        self.history_dllm_mask.append(dllm_mask)
        self.output_start_pos = self._num_valid_ids + len(token_ids)
        self._num_valid_ids = self.num_history_ids + num_tokens
        self._num_token_ids = len(token_ids)
        self._ensure_processing_window_suffix(extended_window_active=self.extended_window_enabled)
        self.num_new_tokens = 0
        # Save boundary block id exactly once per INPUTS update:
        # boundary = block that contains the last prompt-valid token.
        if self._num_valid_ids > 0:
            self._boundary_block_id = int((self._num_valid_ids - 1) // dllm_block_length)

    def _update_token_ids_decode(self,
                                 token_ids: np.ndarray,
                                 dllm_mask: np.ndarray,
                                 prev_mask_for_slide: Optional[np.ndarray] = None,
                                 extended_window_active: Optional[bool] = None):
        """Update token ids for decode."""
        if extended_window_active is None:
            extended_window_active = self.extended_window_enabled
        num_tokens = len(token_ids)
        dllm_block_length = self.dllm_block_length
        dllm_mask_token = self.dllm_mask_token
        num_history_ids = self.num_history_ids

        token_ids[dllm_mask == DLLM_MASKED] = dllm_mask_token
        active_end = num_history_ids + num_tokens
        self.history_cache[num_history_ids:active_end] = token_ids
        self.history_dllm_mask[num_history_ids:active_end] = dllm_mask

        # check if all blocks are cached
        current_block_mask = dllm_mask[:dllm_block_length] if extended_window_active else dllm_mask[-dllm_block_length:]
        first_state = int(current_block_mask[0])
        block_uniform = bool(np.all(current_block_mask == first_state))
        is_unmasked = block_uniform and first_state == DLLM_UNMASKED
        is_cached = block_uniform and first_state == DLLM_CACHED

        if is_unmasked:
            num_new = dllm_block_length - self._num_valid_ids % dllm_block_length
            self._num_valid_ids += num_new
            self.num_new_tokens += num_new

        if is_cached:
            if extended_window_active:
                shifted_ids, shifted_mask = self._shift_decode_window(token_ids, dllm_mask)
                shifted_prev_mask = (self._shift_decode_window_mask(prev_mask_for_slide)
                                     if prev_mask_for_slide is not None else shifted_mask)
                self._num_history_ids += dllm_block_length
                self._num_token_ids = shifted_ids.size
                new_start = self._num_history_ids
                new_end = new_start + self._num_token_ids
                self.history_cache.reserve(new_end)
                self.history_dllm_mask.reserve(new_end)
                self.history_cache._num_real = max(self.history_cache._num_real, new_end)
                self.history_dllm_mask._num_real = max(self.history_dllm_mask._num_real, new_end)
                self.history_cache[new_start:new_end] = shifted_ids
                self.history_dllm_mask[new_start:new_end] = shifted_mask
                if self._delayed_cache_state is not None:
                    self._delayed_cache_state.prime_from_shifted_window(shifted_prev_mask)
            else:
                # add new block in place to avoid allocating temporary full-block arrays.
                cache_store = self.history_cache
                mask_store = self.history_dllm_mask
                cache_start = cache_store._num_real
                cache_end = cache_start + dllm_block_length
                cache_store.reserve(cache_end)
                mask_store.reserve(cache_end)
                cache_store._num_real = cache_end
                mask_store._num_real = cache_end
                cache_store._token_ids[cache_start:cache_end].fill(dllm_mask_token)
                mask_store._token_ids[cache_start:cache_end].fill(DLLM_MASKED)
                self._num_history_ids += dllm_block_length
                self._num_token_ids = dllm_block_length
                self._reset_delayed_cache_state()

    def apply_decode_step(self,
                          token_ids: np.ndarray,
                          dllm_mask: np.ndarray,
                          model_meta: Optional[Dict[str, Any]],
                          track: bool = False,
                          enable_delayed_cache: bool = False,
                          extended_window_active: Optional[bool] = None):
        """Apply one decode step using the old block mask view exactly once."""
        if extended_window_active is None:
            extended_window_active = self.extended_window_enabled
        # Freeze the pre-step window mask before any in-place history updates.
        prev_mask = self.get_dllm_mask_for_iteration(extended_window_active).copy()
        if track and model_meta is not None:
            processed_tokens = model_meta.get(consts.DLLM_META_PROCESSED_TOKENS)
            if processed_tokens is not None:
                self.record_decode_stats(processed_tokens)
        if enable_delayed_cache:
            self._update_delayed_cache_state_from_masks(prev_mask,
                                                        current_step_mask=dllm_mask,
                                                        extended_window_active=extended_window_active)
        self._update_token_ids_decode(token_ids,
                                      dllm_mask,
                                      prev_mask_for_slide=prev_mask,
                                      extended_window_active=extended_window_active)

    def _update_token_ids_prefill(self, token_ids: np.ndarray, dllm_mask: np.ndarray):
        """Update token ids for prefill."""
        dllm_block_length = self.dllm_block_length
        keep_len = dllm_block_length
        num_history_ids = self.num_history_ids

        # fill input cache
        if self.num_token_ids > keep_len:
            advance = self.num_token_ids - keep_len
            end = num_history_ids + advance
            self.history_dllm_mask[num_history_ids:end] = DLLM_CACHED
            self._num_history_ids += advance
            self._num_token_ids -= advance

        # decoding update
        self._update_token_ids_decode(token_ids,
                                      dllm_mask,
                                      extended_window_active=self.extended_window_enabled)

    def update_token_ids(self,
                         token_ids: Tensor,
                         multimodals: MultiModalInputs = None,
                         embeddings: List[InputEmbeddings] = None,
                         model_meta: Dict[str, Any] = None,
                         dllm_mask: Tensor = None,
                         mode: UpdateTokenMode = UpdateTokenMode.INPUTS,
                         **kwargs):
        """Update token ids, old token ids will be added to history."""
        # update history image nums
        self._update_embeddings(embeddings)

        # update multimodals
        self._update_multimodals(multimodals)

        self.arrive_time = time.perf_counter()

        token_ids: np.ndarray = _to_ndarray(token_ids)
        if dllm_mask is None:
            dllm_mask = np.full_like(token_ids, DLLM_UNMASKED, dtype=DLLM_MASK_DTYPE)
        dllm_mask: np.ndarray = _to_ndarray(dllm_mask)

        if mode == UpdateTokenMode.INPUTS:
            self._update_token_ids_inputs(token_ids, dllm_mask)
        elif mode == UpdateTokenMode.PREFILL:
            self._update_token_ids_prefill(token_ids, dllm_mask)
        else:
            self._update_token_ids_decode(token_ids,
                                          dllm_mask,
                                          extended_window_active=self.extended_window_enabled)

        if model_meta is not None:
            self.model_meta = model_meta


class DLLMSequenceStrategy(SequenceStrategy):

    def __init__(self,
                 block_size: int,
                 dllm_mask_token: int,
                 enable_delayed_cache: bool = False,
                 dllm_config: DLLMConfig = None) -> None:
        self.block_size = block_size
        self.dllm_mask_token = dllm_mask_token
        self.enable_delayed_cache = enable_delayed_cache
        self.dllm_config = dllm_config
        self.track = False
        if dllm_config is not None:
            self.track = dllm_config.track

    def make_sequence(self,
                      seq_id: int,
                      session: 'SchedulerSession',
                      sampling_param: 'SamplingParam' = None,
                      adapter_name: str = None,
                      migration_request: Optional[MigrationRequest] = None,
                      resp_cache: bool = False,
                      preserve_cache: bool = False) -> 'SchedulerSequenceDLLM':
        """Make sequence."""
        return SchedulerSequenceDLLM(seq_id=seq_id,
                                     session=session,
                                     sampling_param=sampling_param,
                                     adapter_name=adapter_name,
                                     migration_request=migration_request,
                                     resp_cache=resp_cache,
                                     preserve_cache=preserve_cache,
                                     dllm_config=self.dllm_config)

    def update_running(self, running: SeqList, batched_outputs: BatchedOutputs, model_inputs: 'ModelInputs') -> None:
        """Update running sequences."""
        next_token_ids = batched_outputs.next_token_ids
        stopped = batched_outputs.stopped
        stopped = stopped.tolist()
        model_metas = batched_outputs.model_metas
        if model_metas is None:
            model_metas = [None] * len(running)
        dllm_mask = batched_outputs.extra_outputs.dllm_mask
        stop_pos = batched_outputs.stop_pos

        batch_size = len(running)
        next_token_ids = next_token_ids.view(batch_size, -1).numpy()
        dllm_mask = dllm_mask.view(batch_size, -1).numpy()
        stop_pos = stop_pos.tolist()
        is_decoding = model_inputs.is_decoding
        update_mode = UpdateTokenMode.DECODE if is_decoding else UpdateTokenMode.PREFILL
        if is_decoding:
            track = self.track
            enable_delayed_cache = self.enable_delayed_cache
            extended_window_active = model_inputs.extended_window_active
            for idx, token in enumerate(next_token_ids):
                msg = running[idx]
                if msg.status != MessageStatus.RUNNING:
                    continue
                stop = stopped[idx]
                model_meta = model_metas[idx]
                mask = dllm_mask[idx]
                msg.apply_decode_step(token,
                                      mask,
                                      model_meta=model_meta,
                                      track=track,
                                      enable_delayed_cache=enable_delayed_cache,
                                      extended_window_active=extended_window_active)
                if stop:
                    msg.set_stop_pos(stop_pos[idx])
                    msg.state.finish()
        else:
            for idx, token in enumerate(next_token_ids):
                msg = running[idx]
                if msg.status != MessageStatus.RUNNING:
                    continue
                stop = stopped[idx]
                model_meta = model_metas[idx]
                mask = dllm_mask[idx]
                # fill token
                msg.update_token_ids(token, dllm_mask=mask, model_meta=model_meta, mode=update_mode)
                if stop:
                    msg.set_stop_pos(stop_pos[idx])
                    msg.state.finish()
