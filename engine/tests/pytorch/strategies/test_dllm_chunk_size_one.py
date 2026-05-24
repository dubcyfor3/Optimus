"""Tests for DLLM chunk_size=1 fixed-frontier fast path."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

try:
    from lmdeploy.pytorch.config import DLLMConfig, UnmaskingStrategy
    from lmdeploy.pytorch.disagg.config import EngineRole
    from lmdeploy.pytorch.engine.inputs_maker import InputsMakerAsync, InputsMakerConfig, _use_fixed_chunk_size_one_fast_path
    from lmdeploy.pytorch.strategies.dllm.model_agent import DLLMExtraInputs, DLLMModelAgentStrategy
    from lmdeploy.pytorch.strategies.dllm.sequence import (
        DLLM_CACHED,
        DLLM_MASKED,
        DLLM_UNMASKED,
        DelayedCacheState,
        _use_fixed_chunk_size_one_fast_path_cfg,
    )

    _LMDEPLOY_AVAILABLE = True
except Exception:
    _LMDEPLOY_AVAILABLE = False

if _LMDEPLOY_AVAILABLE:
    _SPARSE_UNMASKING_CASES = [
        (UnmaskingStrategy.LOW_CONFIDENCE_DYNAMIC, None),
        (UnmaskingStrategy.LOW_CONFIDENCE_STATIC, 8),
    ]
else:
    _SPARSE_UNMASKING_CASES = []


def _make_dllm_config(
    *,
    chunk_size: int = 1,
    unmasking_strategy=None,
    block_cooldown: bool = False,
    original_cache: bool = False,
):
    if unmasking_strategy is None:
        unmasking_strategy = UnmaskingStrategy.SEQUENTIAL
    return DLLMConfig(
        block_length=8,
        unmasking_strategy=unmasking_strategy,
        chunked_decode_enabled=True,
        chunk_size=chunk_size,
        enable_delayed_cache=True,
        block_cooldown=block_cooldown,
        original_cache=original_cache,
    )


@pytest.mark.skipif(not _LMDEPLOY_AVAILABLE, reason='lmdeploy.pytorch not importable (e.g. mmengine missing)')
class TestDLLMChunkSizeOneFastPathGuards:

    def test_guard_requires_sequential_delayed_chunk_size_one(self):
        cfg = _make_dllm_config()
        assert _use_fixed_chunk_size_one_fast_path_cfg(cfg)
        assert _use_fixed_chunk_size_one_fast_path(cfg)

    def test_chunk_one_auto_normalizes_strategy_and_denoising_steps(self):
        cfg = _make_dllm_config(unmasking_strategy=UnmaskingStrategy.LOW_CONFIDENCE_DYNAMIC)
        assert cfg.unmasking_strategy == UnmaskingStrategy.SEQUENTIAL
        assert cfg.denoising_steps == cfg.block_length
        assert _use_fixed_chunk_size_one_fast_path_cfg(cfg)
        assert _use_fixed_chunk_size_one_fast_path(cfg)
        assert cfg.extended_window_enabled
        assert cfg.processing_window_length == 40

    def test_non_chunk_one_keeps_original_strategy(self):
        cfg = _make_dllm_config(chunk_size=2, unmasking_strategy=UnmaskingStrategy.LOW_CONFIDENCE_DYNAMIC)
        assert cfg.unmasking_strategy == UnmaskingStrategy.LOW_CONFIDENCE_DYNAMIC
        assert cfg.denoising_steps is None


@pytest.mark.skipif(not _LMDEPLOY_AVAILABLE, reason='lmdeploy.pytorch not importable (e.g. mmengine missing)')
class TestDelayedCacheStateChunkSizeOne:

    def test_chunk_one_frontier_initializes_from_mask(self):
        state = DelayedCacheState.new(
            block_length=8,
            chunked_decode_enabled=True,
            chunk_size=1,
            fixed_chunk_size_one_enabled=True,
        )
        state.needs_warmup = False
        state.cached_prefix_len = 1
        dllm_mask = np.array([
            DLLM_UNMASKED,
            DLLM_UNMASKED,
            DLLM_UNMASKED,
            DLLM_MASKED,
            DLLM_MASKED,
            DLLM_MASKED,
            DLLM_MASKED,
            DLLM_MASKED,
        ],
                             dtype=np.uint8)

        indices = state.get_processing_indices(dllm_mask=dllm_mask)
        assert indices.tolist() == [1, 2, 3]
        assert state.first_uncached_pos == 1
        assert state.first_mask_pos == 3

        dst = np.full((8, ), -1, dtype=np.int64)
        count = state.fill_processing_indices(dst, 0, dllm_mask)
        assert count == 3
        assert dst[:count].tolist() == [1, 2, 3]

    def test_chunk_one_frontier_update_uses_old_first_mask_pos(self):
        state = DelayedCacheState.new(
            block_length=8,
            chunked_decode_enabled=True,
            chunk_size=1,
            fixed_chunk_size_one_enabled=True,
        )
        state.needs_warmup = False
        state.cached_prefix_len = 1
        dllm_mask = np.array([
            DLLM_UNMASKED,
            DLLM_UNMASKED,
            DLLM_UNMASKED,
            DLLM_MASKED,
            DLLM_MASKED,
            DLLM_MASKED,
            DLLM_MASKED,
            DLLM_MASKED,
        ],
                             dtype=np.uint8)

        current_step_mask = np.array([
            DLLM_UNMASKED,
            DLLM_UNMASKED,
            DLLM_UNMASKED,
            DLLM_UNMASKED,
            DLLM_MASKED,
            DLLM_MASKED,
            DLLM_MASKED,
            DLLM_MASKED,
        ],
                                     dtype=np.uint8)

        state.get_processing_indices(dllm_mask=dllm_mask)
        state.update_from_mask(dllm_mask,
                               mark_ready_if_all_left_non_mask=True,
                               dllm_mask_cur=current_step_mask)
        assert state.first_uncached_pos == 3
        assert state.first_mask_pos == 4

    def test_chunk_one_frontier_uses_block_length_sentinel_when_no_mask_remains(self):
        state = DelayedCacheState.new(
            block_length=8,
            chunked_decode_enabled=True,
            chunk_size=1,
            fixed_chunk_size_one_enabled=True,
        )
        state.needs_warmup = False
        state.cached_prefix_len = 3
        prev_mask = np.array([
            DLLM_UNMASKED,
            DLLM_UNMASKED,
            DLLM_UNMASKED,
            DLLM_UNMASKED,
            DLLM_MASKED,
            DLLM_MASKED,
            DLLM_MASKED,
            DLLM_MASKED,
        ],
                            dtype=np.uint8)
        current_step_mask = np.full((8, ), DLLM_UNMASKED, dtype=np.uint8)

        state.get_processing_indices(dllm_mask=prev_mask)
        state.update_from_mask(prev_mask,
                               mark_ready_if_all_left_non_mask=True,
                               dllm_mask_cur=current_step_mask)
        assert state.first_uncached_pos == 4
        assert state.first_mask_pos == 8

        indices = state.get_processing_indices(dllm_mask=current_step_mask)
        assert indices.tolist() == [4, 5, 6, 7]

    def test_chunk_one_returns_synthetic_last_index_after_block_is_fully_cached(self):
        state = DelayedCacheState.new(
            block_length=8,
            chunked_decode_enabled=True,
            chunk_size=1,
            fixed_chunk_size_one_enabled=True,
        )
        state.needs_warmup = False
        state._set_chunk1_frontier_state(8, 8)

        indices = state.get_processing_indices(dllm_mask=np.full((8, ), DLLM_CACHED, dtype=np.uint8))
        assert indices.tolist() == [7]

    def test_chunk_one_compute_local_processing_indices_matches_fill(self):
        state = DelayedCacheState.new(
            block_length=8,
            chunked_decode_enabled=True,
            chunk_size=1,
            fixed_chunk_size_one_enabled=True,
        )
        state.needs_warmup = False
        state.cached_prefix_len = 1
        dllm_mask = np.array([
            DLLM_UNMASKED,
            DLLM_UNMASKED,
            DLLM_UNMASKED,
            DLLM_MASKED,
            DLLM_MASKED,
            DLLM_MASKED,
            DLLM_MASKED,
            DLLM_MASKED,
        ],
                             dtype=np.uint8)

        local_indices = np.empty((8, ), dtype=np.int64)
        proc_len, mask_len = state.fill_processing_buffers(local_indices, 0, dllm_mask)
        assert proc_len == 3
        assert mask_len == 0
        assert local_indices[:proc_len].tolist() == [1, 2, 3]

    def test_chunk_one_extended_window_bridges_to_next_block(self):
        state = DelayedCacheState.new(
            block_length=8,
            window_length=12,
            chunked_decode_enabled=True,
            chunk_size=1,
            fixed_chunk_size_one_enabled=True,
            extended_window_enabled=True,
        )
        state.needs_warmup = False
        state.cached_prefix_len = 6
        prev_mask = np.array([
            DLLM_UNMASKED,
            DLLM_UNMASKED,
            DLLM_UNMASKED,
            DLLM_UNMASKED,
            DLLM_UNMASKED,
            DLLM_UNMASKED,
            DLLM_UNMASKED,
            DLLM_MASKED,
            DLLM_MASKED,
            DLLM_MASKED,
            DLLM_MASKED,
            DLLM_MASKED,
        ],
                            dtype=np.uint8)
        current_step_mask = np.array([
            DLLM_UNMASKED,
            DLLM_UNMASKED,
            DLLM_UNMASKED,
            DLLM_UNMASKED,
            DLLM_UNMASKED,
            DLLM_UNMASKED,
            DLLM_UNMASKED,
            DLLM_UNMASKED,
            DLLM_MASKED,
            DLLM_MASKED,
            DLLM_MASKED,
            DLLM_MASKED,
        ],
                                    dtype=np.uint8)

        indices = state.get_processing_indices(dllm_mask=prev_mask)
        assert indices.tolist() == [6, 7]

        state.update_from_mask(prev_mask,
                               mark_ready_if_all_left_non_mask=True,
                               dllm_mask_cur=current_step_mask)
        assert state.first_uncached_pos == 7
        assert state.first_mask_pos == 8

        next_indices = state.get_processing_indices(dllm_mask=current_step_mask)
        assert next_indices.tolist() == [7, 8]


@pytest.mark.skipif(not _LMDEPLOY_AVAILABLE, reason='lmdeploy.pytorch not importable (e.g. mmengine missing)')
class TestInputsMakerChunkSizeOneBypass:

    def test_create_model_inputs_parallel_local_compute_preserves_order(self):
        cfg = _make_dllm_config()

        class DummyScheduler:

            def get_block_tables(self, messages):
                return [np.array([0], dtype=np.int32) for _ in messages]

        class DummyAdapterManager:

            @staticmethod
            def num_adapters():
                return 1

        class FailingChunkScheduler:

            @staticmethod
            def schedule(*args, **kwargs):
                raise AssertionError('chunked decode scheduler should be bypassed for fixed chunk_size=1')

        class DummyHistoryMultiModals:

            @staticmethod
            def empty():
                return True

        class DummyMessage:

            def __init__(self, token_ids, local_indices, dllm_mask):
                self.num_history_ids = 0
                self.token_ids = np.array(token_ids, dtype=np.int64)
                self.dllm_mask = np.array(dllm_mask, dtype=np.uint8)
                self.num_ignored_history = 0
                self.model_meta = None
                self.adapter_name = None
                self.num_cross = 0
                self.num_history_cross = 0
                self.history_embeddings = []
                self.input_embeddings = []
                self.history_multimodals = DummyHistoryMultiModals()
                self.logical_state = 0
                self.fill_processing_buffers_calls = 0
                self.fill_processing_buffers_base_window_calls = 0
                self.fill_processing_buffers_extended_window_calls = 0
                self._local_indices = np.array(local_indices, dtype=np.int64)

            def prepare_processing_plan(self, extended_window_active=None):
                raise AssertionError('prepare_processing_plan should not run in fixed chunk_size=1 mode')

            def get_chunked_decode_stats(self, extended_window_active=None):
                raise AssertionError('get_chunked_decode_stats should not run in fixed chunk_size=1 mode')

            def fill_processing_buffers(self,
                                        processing_indices_buffer,
                                        processing_offset=0,
                                        processing_mask_row_indices_buffer=None,
                                        processing_mask_dense_offsets_buffer=None,
                                        processing_mask_offset=0,
                                        seq_idx=0,
                                        extended_window_active=None):
                self.fill_processing_buffers_calls += 1
                raise AssertionError('specialized extended-window helper should be used')

            def fill_processing_buffers_base_window(self,
                                                   processing_indices_buffer,
                                                   processing_offset=0,
                                                   processing_mask_row_indices_buffer=None,
                                                   processing_mask_dense_offsets_buffer=None,
                                                   processing_mask_offset=0,
                                                   seq_idx=0):
                self.fill_processing_buffers_base_window_calls += 1
                raise AssertionError('base-window helper should not run when extended window is active')

            def fill_processing_buffers_extended_window(self,
                                                       processing_indices_buffer,
                                                       processing_offset=0,
                                                       processing_mask_row_indices_buffer=None,
                                                       processing_mask_dense_offsets_buffer=None,
                                                       processing_mask_offset=0,
                                                       seq_idx=0):
                self.fill_processing_buffers_extended_window_calls += 1
                proc_len = int(self._local_indices.size)
                if proc_len > 0:
                    processing_indices_buffer[processing_offset:processing_offset + proc_len] = self._local_indices
                mask_count = 0
                if processing_mask_row_indices_buffer is not None and processing_mask_dense_offsets_buffer is not None:
                    is_masked = (self.dllm_mask[self._local_indices] == DLLM_MASKED)
                    mask_local_rows = np.nonzero(is_masked)[0]
                    mask_count = int(mask_local_rows.size)
                    if mask_count > 0:
                        mask_slice = slice(processing_mask_offset, processing_mask_offset + mask_count)
                        processing_mask_row_indices_buffer[mask_slice] = processing_offset + mask_local_rows
                        processing_mask_dense_offsets_buffer[mask_slice] = seq_idx * 8 + self._local_indices[is_masked]
                return proc_len, mask_count

            def fill_processing_indices(self, dst: np.ndarray, offset: int) -> int:
                raise AssertionError('fill_processing_indices should not be used when local-index API exists')

            @staticmethod
            def is_chunk_size_zero_ar_this_step() -> bool:
                return False

        executor = SimpleNamespace(
            misc_config=SimpleNamespace(dllm_config=cfg),
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(model_type='dummy'),
                num_attention_heads=1,
                num_key_value_heads=1,
            ),
            cache_config=SimpleNamespace(block_size=8),
            device_type='cpu',
        )
        maker = InputsMakerAsync(
            executor=executor,
            scheduler=DummyScheduler(),
            adapter_manager=DummyAdapterManager(),
            engine_strategy=object(),
            sampling_strategy=object(),
            model_agent_strategy=object(),
            config=InputsMakerConfig(
                max_batches=2,
                max_prefill_token_num=32,
                role=EngineRole.Decode,
            ),
            chunked_decode_scheduler=FailingChunkScheduler(),
        )

        def _fake_pinned_buffers(max_tokens: int):
            return SimpleNamespace(
                max_batches=maker.config.max_batches,
                max_tokens=max_tokens,
                processing_q_lens=torch.empty((maker.config.max_batches, ), dtype=torch.long),
                processing_indices=torch.empty((max_tokens, ), dtype=torch.long),
                processing_mask_row_indices=torch.empty((max_tokens, ), dtype=torch.long),
                processing_mask_dense_offsets=torch.empty((max_tokens, ), dtype=torch.long),
            )

        maker._get_delayed_cache_pinned_buffers = _fake_pinned_buffers
        maker._build_ragged_metadata_cached = lambda q_lens: (
            torch.zeros((max(1, int(q_lens.sum().item())), ), dtype=torch.int32),
            torch.zeros((q_lens.numel() + 1, ), dtype=torch.int32),
            int(q_lens.max().item()) if q_lens.numel() > 0 else 0,
        )
        maker._create_vision_model_inputs = lambda messages, model_inputs: None

        msg0 = DummyMessage([11, 22, 33, 44], [0, 1], [DLLM_UNMASKED, DLLM_MASKED, DLLM_MASKED, DLLM_MASKED])
        msg1 = DummyMessage([55, 66, 77, 88], [1, 2, 3], [DLLM_UNMASKED, DLLM_UNMASKED, DLLM_MASKED, DLLM_MASKED])
        model_inputs = maker.create_model_inputs([msg0, msg1], is_prefill=False)

        assert model_inputs.processing_q_lens.tolist() == [2, 3]
        assert model_inputs.processing_indices.tolist() == [0, 1, 1, 2, 3]
        assert model_inputs.processing_mask_row_indices.tolist() == [1, 3, 4]
        assert model_inputs.processing_mask_dense_offsets.tolist() == [1, 10, 11]
        assert msg0.fill_processing_buffers_calls == 0
        assert msg1.fill_processing_buffers_calls == 0
        assert msg0.fill_processing_buffers_base_window_calls == 0
        assert msg1.fill_processing_buffers_base_window_calls == 0
        assert msg0.fill_processing_buffers_extended_window_calls == 1
        assert msg1.fill_processing_buffers_extended_window_calls == 1

    def test_create_model_inputs_does_not_add_mask_metadata_without_chunked_decode(self):
        cfg = DLLMConfig(
            block_length=8,
            unmasking_strategy=UnmaskingStrategy.SEQUENTIAL,
            chunked_decode_enabled=False,
            chunk_size=1,
            enable_delayed_cache=True,
        )

        class DummyScheduler:

            def get_block_tables(self, messages):
                return [np.array([0], dtype=np.int32)]

        class DummyAdapterManager:

            @staticmethod
            def num_adapters():
                return 1

        class DummyHistoryMultiModals:

            @staticmethod
            def empty():
                return True

        class DummyMessage:

            def __init__(self):
                self.num_history_ids = 0
                self.token_ids = np.array([11, 22, 33, 44], dtype=np.int64)
                self.dllm_mask = np.array([DLLM_UNMASKED, DLLM_MASKED, DLLM_MASKED, DLLM_MASKED], dtype=np.uint8)
                self.num_ignored_history = 0
                self.model_meta = None
                self.adapter_name = None
                self.num_cross = 0
                self.num_history_cross = 0
                self.history_embeddings = []
                self.input_embeddings = []
                self.history_multimodals = DummyHistoryMultiModals()
                self.logical_state = 0
                self.fill_processing_buffers_calls = 0
                self.fill_processing_buffers_base_window_calls = 0

            def fill_processing_buffers(self,
                                        processing_indices_buffer,
                                        processing_offset=0,
                                        processing_mask_row_indices_buffer=None,
                                        processing_mask_dense_offsets_buffer=None,
                                        processing_mask_offset=0,
                                        seq_idx=0,
                                        extended_window_active=None):
                self.fill_processing_buffers_calls += 1
                raise AssertionError('specialized base-window helper should be used')

            def fill_processing_buffers_base_window(self,
                                                   processing_indices_buffer,
                                                   processing_offset=0,
                                                   processing_mask_row_indices_buffer=None,
                                                   processing_mask_dense_offsets_buffer=None,
                                                   processing_mask_offset=0,
                                                   seq_idx=0):
                self.fill_processing_buffers_base_window_calls += 1
                local_indices = np.array([0, 1], dtype=np.int64)
                processing_indices_buffer[processing_offset:processing_offset + 2] = local_indices
                return 2, 0

        executor = SimpleNamespace(
            misc_config=SimpleNamespace(dllm_config=cfg),
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(model_type='dummy'),
                num_attention_heads=1,
                num_key_value_heads=1,
            ),
            cache_config=SimpleNamespace(block_size=8),
            device_type='cpu',
        )
        maker = InputsMakerAsync(
            executor=executor,
            scheduler=DummyScheduler(),
            adapter_manager=DummyAdapterManager(),
            engine_strategy=object(),
            sampling_strategy=object(),
            model_agent_strategy=object(),
            config=InputsMakerConfig(
                max_batches=1,
                max_prefill_token_num=32,
                role=EngineRole.Decode,
            ),
        )

        maker._get_delayed_cache_pinned_buffers = lambda max_tokens: SimpleNamespace(
            max_batches=maker.config.max_batches,
            max_tokens=max_tokens,
            processing_q_lens=torch.empty((maker.config.max_batches, ), dtype=torch.long),
            processing_indices=torch.empty((max_tokens, ), dtype=torch.long),
            processing_mask_row_indices=torch.empty((max_tokens, ), dtype=torch.long),
            processing_mask_dense_offsets=torch.empty((max_tokens, ), dtype=torch.long),
        )
        maker._build_ragged_metadata_cached = lambda q_lens: (
            torch.zeros((max(1, int(q_lens.sum().item())), ), dtype=torch.int32),
            torch.zeros((q_lens.numel() + 1, ), dtype=torch.int32),
            int(q_lens.max().item()) if q_lens.numel() > 0 else 0,
        )
        maker._create_vision_model_inputs = lambda messages, model_inputs: None

        msg = DummyMessage()
        model_inputs = maker.create_model_inputs([msg], is_prefill=False)
        assert model_inputs.processing_indices.tolist() == [0, 1]
        assert model_inputs.processing_mask_row_indices is None
        assert model_inputs.processing_mask_dense_offsets is None
        assert msg.fill_processing_buffers_calls == 0
        assert msg.fill_processing_buffers_base_window_calls == 1


@pytest.mark.skipif(not _LMDEPLOY_AVAILABLE, reason='lmdeploy.pytorch not importable (e.g. mmengine missing)')
class TestDLLMSparseChunkedDecodeSampling:

    @pytest.mark.parametrize(
        ('strategy', 'denoising_steps'),
        _SPARSE_UNMASKING_CASES,
    )
    def test_sparse_post_sampling_matches_dense_path(self, strategy, denoising_steps):
        cfg = _make_dllm_config(chunk_size=2, unmasking_strategy=strategy)
        cfg.denoising_steps = denoising_steps
        dense_strategy = DLLMModelAgentStrategy(dllm_config=cfg, dllm_mask_token=0)
        sparse_strategy = DLLMModelAgentStrategy(dllm_config=cfg, dllm_mask_token=0)

        input_ids = torch.tensor([[101, 0, 0, 0, 0, 0, 0, 0, 201, 202, 0, 0, 0, 0, 0, 0]], dtype=torch.long)
        seq_length = torch.tensor([8, 8], dtype=torch.long)
        dllm_mask = torch.tensor([
            DLLM_UNMASKED, DLLM_MASKED, DLLM_MASKED, DLLM_MASKED, DLLM_MASKED, DLLM_MASKED, DLLM_MASKED,
            DLLM_MASKED,
            DLLM_UNMASKED, DLLM_UNMASKED, DLLM_MASKED, DLLM_MASKED, DLLM_MASKED, DLLM_MASKED, DLLM_MASKED,
            DLLM_MASKED,
        ], dtype=torch.uint8)
        processing_indices = torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.long)
        processing_q_lens = torch.tensor([3, 3], dtype=torch.long)
        processing_mask_row_indices = torch.tensor([1, 2, 5], dtype=torch.long)
        processing_mask_dense_offsets = torch.tensor([1, 2, 10], dtype=torch.long)

        dense_logits = torch.full((16, 16), -10.0)
        dense_logits[1, 7] = 8.0
        dense_logits[2, 3] = 9.0
        dense_logits[10, 11] = 7.0
        dense_next_token_ids = dense_logits.argmax(dim=-1)

        sparse_logits = dense_logits.index_select(0, torch.tensor([1, 2, 10], dtype=torch.long))
        sparse_next_token_ids = sparse_logits.argmax(dim=-1)

        dense_inputs = SimpleNamespace(
            input_ids=input_ids,
            seq_length=seq_length,
            processing_indices=processing_indices,
            processing_q_lens=processing_q_lens,
            processing_mask_row_indices=None,
            processing_mask_dense_offsets=None,
        )
        sparse_inputs = SimpleNamespace(
            input_ids=input_ids,
            seq_length=seq_length,
            processing_indices=processing_indices,
            processing_q_lens=processing_q_lens,
            processing_mask_row_indices=processing_mask_row_indices,
            processing_mask_dense_offsets=processing_mask_dense_offsets,
        )

        dense_next, dense_extra = dense_strategy.post_sampling(
            dense_inputs, dense_logits, dense_next_token_ids, DLLMExtraInputs(dllm_mask=dllm_mask.clone()))
        sparse_next, sparse_extra = sparse_strategy.post_sampling(
            sparse_inputs, sparse_logits, sparse_next_token_ids, DLLMExtraInputs(dllm_mask=dllm_mask.clone()))

        torch.testing.assert_close(sparse_next, dense_next)
        torch.testing.assert_close(sparse_extra.dllm_mask, dense_extra.dllm_mask)

    def test_sparse_static_only_unmasks_scored_mask_rows(self):
        cfg = _make_dllm_config(chunk_size=2, unmasking_strategy=UnmaskingStrategy.LOW_CONFIDENCE_STATIC)
        cfg.denoising_steps = 4
        strategy = DLLMModelAgentStrategy(dllm_config=cfg, dllm_mask_token=0)

        input_ids = torch.tensor([[101, 0, 0, 0, 0, 0, 0, 0, 201, 202, 0, 0, 0, 0, 0, 0]], dtype=torch.long)
        seq_length = torch.tensor([8, 8], dtype=torch.long)
        dllm_mask = torch.tensor([
            DLLM_UNMASKED, DLLM_MASKED, DLLM_MASKED, DLLM_MASKED, DLLM_MASKED, DLLM_MASKED, DLLM_MASKED,
            DLLM_MASKED,
            DLLM_UNMASKED, DLLM_UNMASKED, DLLM_MASKED, DLLM_MASKED, DLLM_MASKED, DLLM_MASKED, DLLM_MASKED,
            DLLM_MASKED,
        ], dtype=torch.uint8)
        processing_indices = torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.long)
        processing_q_lens = torch.tensor([3, 3], dtype=torch.long)
        processing_mask_row_indices = torch.tensor([1, 2, 5], dtype=torch.long)
        processing_mask_dense_offsets = torch.tensor([1, 2, 10], dtype=torch.long)

        sparse_logits = torch.full((3, 16), -10.0)
        sparse_logits[0, 7] = 8.0
        sparse_logits[1, 3] = 9.0
        sparse_logits[2, 11] = 7.0
        sparse_next_token_ids = sparse_logits.argmax(dim=-1)
        sparse_inputs = SimpleNamespace(
            input_ids=input_ids,
            seq_length=seq_length,
            processing_indices=processing_indices,
            processing_q_lens=processing_q_lens,
            processing_mask_row_indices=processing_mask_row_indices,
            processing_mask_dense_offsets=processing_mask_dense_offsets,
        )

        _, extra = strategy.post_sampling(
            sparse_inputs, sparse_logits, sparse_next_token_ids, DLLMExtraInputs(dllm_mask=dllm_mask.clone()))

        # The second block has only one scored masked row in sparse mode, so static
        # top-k must not unmask an arbitrary unscored row to fill the remaining slot.
        expected = dllm_mask.clone()
        expected[1] = DLLM_UNMASKED
        expected[2] = DLLM_UNMASKED
        expected[10] = DLLM_UNMASKED
        torch.testing.assert_close(extra.dllm_mask, expected)
