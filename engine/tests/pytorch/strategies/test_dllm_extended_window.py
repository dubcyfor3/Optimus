from types import SimpleNamespace

import numpy as np
import pytest
import torch

try:
    from lmdeploy.messages import PytorchEngineConfig
    from lmdeploy.pytorch.config import DLLMConfig, UnmaskingStrategy
    from lmdeploy.pytorch.config import MiscConfig
    from lmdeploy.pytorch.disagg.config import EngineRole
    from lmdeploy.pytorch.engine.model_agent import _reshape_dllm_masks_for_stats
    from lmdeploy.pytorch.engine.inputs_maker import InputsMakerAsync, InputsMakerConfig
    from lmdeploy.pytorch.messages import SamplingParam, SequenceMeta, UpdateTokenMode
    from lmdeploy.pytorch.strategies.dllm.model_agent import DLLMExtraInputs, DLLMModelAgentStrategy, DLLMStoppingCriteria
    from lmdeploy.pytorch.strategies.dllm.sampling import DLLMSamplingStrategy
    from lmdeploy.pytorch.strategies.dllm.sequence import (
        DLLM_CACHED,
        DLLM_MASKED,
        DLLM_UNMASKED,
        DelayedCacheState,
        DLLMSequenceStrategy,
    )

    _LMDEPLOY_AVAILABLE = True
except Exception:
    _LMDEPLOY_AVAILABLE = False


def _make_dllm_config(*, block_cooldown: bool = False):
    return DLLMConfig(
        block_length=8,
        unmasking_strategy=UnmaskingStrategy.SEQUENTIAL,
        chunked_decode_enabled=True,
        chunk_size=4,
        enable_delayed_cache=True,
        extended_window_max_chunk_size=4,
        block_cooldown=block_cooldown,
    )


@pytest.mark.skipif(not _LMDEPLOY_AVAILABLE, reason='lmdeploy.pytorch not importable (e.g. mmengine missing)')
class TestDLLMExtendedWindow:

    def test_config_exposes_extended_window_contract(self):
        cfg = _make_dllm_config()
        assert cfg.extended_window_enabled
        assert cfg.processing_window_length == 12

        guarded_cfg = DLLMConfig(
            block_length=8,
            unmasking_strategy=UnmaskingStrategy.SEQUENTIAL,
            chunked_decode_enabled=True,
            chunk_size=4,
            enable_delayed_cache=True,
            original_cache=True,
        )
        assert not guarded_cfg.extended_window_enabled
        assert guarded_cfg.processing_window_length == 8

    def test_block_cooldown_keeps_extended_window_enabled(self):
        cfg = _make_dllm_config(block_cooldown=True)
        assert cfg.block_cooldown
        assert cfg.extended_window_enabled
        assert cfg.processing_window_length == 12

    def test_zero_extended_window_disables_extended_path(self):
        cfg = DLLMConfig(
            block_length=8,
            unmasking_strategy=UnmaskingStrategy.SEQUENTIAL,
            chunked_decode_enabled=True,
            chunk_size=4,
            enable_delayed_cache=True,
            extended_window_max_chunk_size=0,
        )
        assert not cfg.extended_window_enabled
        assert cfg.processing_window_length == 8

    def test_default_extended_window_size_is_zero(self):
        cfg = DLLMConfig(
            block_length=8,
            unmasking_strategy=UnmaskingStrategy.SEQUENTIAL,
            chunked_decode_enabled=True,
            chunk_size=4,
            enable_delayed_cache=True,
        )
        assert cfg.extended_window_max_chunk_size == 0
        assert not cfg.extended_window_enabled
        assert cfg.processing_window_length == 8

    def test_misc_config_from_engine_config_preserves_extended_window_size(self):
        engine_config = PytorchEngineConfig(
            max_batch_size=1,
            session_len=128,
            dllm_enable_delayed_cache=True,
            dllm_chunked_decode_enabled=True,
            dllm_chunk_size=4,
            dllm_extended_window_max_chunk_size=6,
            dllm_block_length=8,
        )

        misc_config = MiscConfig.from_engine_config(engine_config)

        assert misc_config.dllm_config.extended_window_max_chunk_size == 6
        assert misc_config.dllm_config.extended_window_enabled
        assert misc_config.dllm_config.processing_window_length == 14

    def test_engine_config_allows_zero_extended_window_to_disable_feature(self):
        engine_config = PytorchEngineConfig(
            max_batch_size=1,
            session_len=128,
            dllm_enable_delayed_cache=True,
            dllm_chunked_decode_enabled=True,
            dllm_chunk_size=4,
            dllm_extended_window_max_chunk_size=0,
            dllm_block_length=8,
        )

        misc_config = MiscConfig.from_engine_config(engine_config)

        assert misc_config.dllm_config.extended_window_max_chunk_size == 0
        assert not misc_config.dllm_config.extended_window_enabled
        assert misc_config.dllm_config.processing_window_length == 8

    def test_engine_config_default_extended_window_size_is_zero(self):
        engine_config = PytorchEngineConfig(
            max_batch_size=1,
            session_len=128,
            dllm_enable_delayed_cache=True,
            dllm_chunked_decode_enabled=True,
            dllm_chunk_size=4,
            dllm_block_length=8,
        )

        misc_config = MiscConfig.from_engine_config(engine_config)

        assert engine_config.dllm_extended_window_max_chunk_size == 0
        assert misc_config.dllm_config.extended_window_max_chunk_size == 0
        assert not misc_config.dllm_config.extended_window_enabled
        assert misc_config.dllm_config.processing_window_length == 8

    def test_engine_config_rejects_extended_window_smaller_than_chunk(self):
        with pytest.raises(AssertionError, match='dllm_extended_window_max_chunk_size must be >= dllm_chunk_size'):
            PytorchEngineConfig(
                max_batch_size=1,
                session_len=128,
                dllm_enable_delayed_cache=True,
                dllm_chunked_decode_enabled=True,
                dllm_chunk_size=4,
                dllm_extended_window_max_chunk_size=3,
                dllm_block_length=8,
            )

    def test_engine_config_allows_extended_window_with_block_cooldown(self):
        engine_config = PytorchEngineConfig(
            max_batch_size=1,
            session_len=128,
            dllm_enable_delayed_cache=True,
            dllm_chunked_decode_enabled=True,
            dllm_chunk_size=4,
            dllm_extended_window_max_chunk_size=6,
            dllm_block_length=8,
            dllm_block_cooldown=True,
        )

        misc_config = MiscConfig.from_engine_config(engine_config)

        assert misc_config.dllm_config.block_cooldown
        assert misc_config.dllm_config.extended_window_enabled
        assert misc_config.dllm_config.processing_window_length == 14

    def test_delayed_cache_state_can_pull_masked_tail_from_next_block(self):
        state = DelayedCacheState.new(
            block_length=8,
            window_length=12,
            chunked_decode_enabled=True,
            chunk_size=4,
            extended_window_enabled=True,
        )
        state.needs_warmup = False
        state.cached_prefix_len = 6
        state._this_step_num_processing_mask = 4

        dllm_mask = np.array([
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
            DLLM_MASKED,
        ],
                             dtype=np.uint8)
        processing_indices = np.full((12, ), -1, dtype=np.int64)
        mask_rows = np.full((12, ), -1, dtype=np.int64)
        dense_offsets = np.full((12, ), -1, dtype=np.int64)

        proc_len, mask_len = state.fill_processing_buffers(
            processing_indices,
            0,
            dllm_mask,
            processing_mask_row_indices_buffer=mask_rows,
            processing_mask_dense_offsets_buffer=dense_offsets,
            seq_idx=1,
        )

        assert processing_indices[:proc_len].tolist() == [6, 7, 8, 9]
        assert mask_len == 4
        assert mask_rows[:mask_len].tolist() == [0, 1, 2, 3]
        assert dense_offsets[:mask_len].tolist() == [18, 19, 20, 21]

    def test_prepare_processing_plan_does_not_advance_frontier_from_current_mask(self):
        state = DelayedCacheState.new(
            block_length=8,
            window_length=12,
            chunked_decode_enabled=True,
            chunk_size=2,
            extended_window_enabled=True,
        )
        state.needs_warmup = False
        state.cached_prefix_len = 0

        dllm_mask = np.array([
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
            DLLM_MASKED,
        ],
                             dtype=np.uint8)

        plan = state.prepare_processing_plan(dllm_mask)

        assert state.cached_prefix_len == 0
        assert plan.start == 0
        assert plan.num_non_mask == 6
        assert plan.num_mask_total == 6

    def test_chunk_two_extended_window_replays_freshly_unmasked_token_next_step(self):
        state = DelayedCacheState.new(
            block_length=8,
            window_length=12,
            chunked_decode_enabled=True,
            chunk_size=2,
            extended_window_enabled=True,
        )
        state.needs_warmup = False

        prev_mask = np.array([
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
            DLLM_MASKED,
        ],
                             dtype=np.uint8)
        current_mask = np.array([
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

        first_step = np.full((12, ), -1, dtype=np.int64)
        first_len, _ = state.fill_processing_buffers(first_step, 0, prev_mask)
        assert first_step[:first_len].tolist() == [0, 1, 2, 3, 4, 5, 6]

        state.update_from_mask(prev_mask, mark_ready_if_all_left_non_mask=True)
        second_step = np.full((12, ), -1, dtype=np.int64)
        second_len, _ = state.fill_processing_buffers(second_step, 0, current_mask)

        assert state.cached_prefix_len == 6
        assert second_step[:second_len].tolist() == [6, 7]

    def test_block_cooldown_replays_current_block_and_non_mask_tail_only(self):
        state = DelayedCacheState.new(
            block_length=8,
            window_length=12,
            chunked_decode_enabled=True,
            chunk_size=4,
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
            DLLM_MASKED,
            DLLM_MASKED,
            DLLM_UNMASKED,
            DLLM_UNMASKED,
            DLLM_MASKED,
            DLLM_MASKED,
        ],
                             dtype=np.uint8)
        current_mask = np.array([
            DLLM_UNMASKED,
            DLLM_UNMASKED,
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
        ],
                                dtype=np.uint8)

        state.update_from_mask(prev_mask,
                               mark_ready_if_all_left_non_mask=True,
                               block_cooldown=True,
                               dllm_mask_cur=current_mask)

        processing_indices = np.full((12, ), -1, dtype=np.int64)
        proc_len, mask_len = state.fill_processing_buffers(processing_indices, 0, current_mask)

        assert state.cooldown_triggered
        assert proc_len == 10
        assert mask_len == 0
        assert processing_indices[:proc_len].tolist() == list(range(10))

    def test_sequence_block_cooldown_replays_current_block_then_shifts_window(self):
        cfg = _make_dllm_config(block_cooldown=True)
        strategy = DLLMSequenceStrategy(block_size=cfg.block_length,
                                        dllm_mask_token=0,
                                        enable_delayed_cache=True,
                                        dllm_config=cfg)
        session = SimpleNamespace(
            seq_meta=SequenceMeta(block_size=cfg.block_length, strategy=strategy),
            session_id=1,
        )
        seq = strategy.make_sequence(seq_id=0,
                                     session=session,
                                     sampling_param=SamplingParam(max_new_tokens=32))
        input_ids = np.arange(1, 13, dtype=np.int64)
        initial_mask = np.array([
            DLLM_UNMASKED,
            DLLM_UNMASKED,
            DLLM_UNMASKED,
            DLLM_UNMASKED,
            DLLM_UNMASKED,
            DLLM_UNMASKED,
            DLLM_MASKED,
            DLLM_MASKED,
            DLLM_UNMASKED,
            DLLM_UNMASKED,
            DLLM_MASKED,
            DLLM_MASKED,
        ],
                                dtype=np.uint8)
        seq.update_token_ids(input_ids, dllm_mask=initial_mask, mode=UpdateTokenMode.INPUTS)

        first_step_mask = np.array([
            DLLM_UNMASKED,
            DLLM_UNMASKED,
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
        ],
                                  dtype=np.uint8)
        first_step_tokens = np.arange(101, 113, dtype=np.int64)

        seq.apply_decode_step(first_step_tokens, first_step_mask, model_meta=None, enable_delayed_cache=True)
        cooldown_indices = seq.get_processing_indices()

        assert cooldown_indices.tolist() == list(range(10))

        second_step_mask = np.array([
            DLLM_CACHED,
            DLLM_CACHED,
            DLLM_CACHED,
            DLLM_CACHED,
            DLLM_CACHED,
            DLLM_CACHED,
            DLLM_CACHED,
            DLLM_CACHED,
            DLLM_UNMASKED,
            DLLM_UNMASKED,
            DLLM_MASKED,
            DLLM_MASKED,
        ],
                                   dtype=np.uint8)
        second_step_tokens = np.arange(201, 213, dtype=np.int64)

        seq.apply_decode_step(second_step_tokens, second_step_mask, model_meta=None, enable_delayed_cache=True)

        assert seq.num_history_ids == cfg.block_length
        assert seq.dllm_mask.tolist() == [DLLM_UNMASKED, DLLM_UNMASKED, DLLM_MASKED, DLLM_MASKED] + [DLLM_MASKED] * 8
        assert not seq._delayed_cache_state.cooldown_triggered
        assert not seq._delayed_cache_state.cooldown_consumed

    def test_shifted_window_primes_cached_prefix_from_visible_tail(self):
        state = DelayedCacheState.new(
            block_length=8,
            window_length=12,
            chunked_decode_enabled=True,
            chunk_size=4,
            extended_window_enabled=True,
        )
        state.needs_warmup = False
        state.cached_prefix_len = 7

        shifted_mask = np.array([
            DLLM_UNMASKED,
            DLLM_UNMASKED,
            DLLM_UNMASKED,
            DLLM_MASKED,
            DLLM_MASKED,
            DLLM_MASKED,
            DLLM_MASKED,
            DLLM_MASKED,
            DLLM_MASKED,
            DLLM_MASKED,
            DLLM_MASKED,
            DLLM_MASKED,
        ],
                                dtype=np.uint8)

        state.prime_from_shifted_window(shifted_mask)
        plan = state.prepare_processing_plan(shifted_mask)
        next_step = np.full((12, ), -1, dtype=np.int64)
        next_len, _ = state.fill_processing_buffers(next_step, 0, shifted_mask)

        assert state.cached_prefix_len == 3
        assert plan.start == 3
        assert next_step[:next_len].tolist() == [3, 4, 5, 6]

    def test_shifted_window_keeps_newly_unmasked_tail_row_for_one_replay(self):
        state = DelayedCacheState.new(
            block_length=8,
            window_length=12,
            chunked_decode_enabled=True,
            chunk_size=4,
            extended_window_enabled=True,
        )

        shifted_prev_mask = np.array([
            DLLM_UNMASKED,
            DLLM_UNMASKED,
            DLLM_UNMASKED,
            DLLM_MASKED,
            DLLM_MASKED,
            DLLM_MASKED,
            DLLM_MASKED,
            DLLM_MASKED,
            DLLM_MASKED,
            DLLM_MASKED,
            DLLM_MASKED,
            DLLM_MASKED,
        ],
                                     dtype=np.uint8)
        shifted_cur_mask = np.array([
            DLLM_UNMASKED,
            DLLM_UNMASKED,
            DLLM_UNMASKED,
            DLLM_UNMASKED,
            DLLM_MASKED,
            DLLM_MASKED,
            DLLM_MASKED,
            DLLM_MASKED,
            DLLM_MASKED,
            DLLM_MASKED,
            DLLM_MASKED,
            DLLM_MASKED,
        ],
                                    dtype=np.uint8)

        state.prime_from_shifted_window(shifted_prev_mask)
        plan = state.prepare_processing_plan(shifted_cur_mask)
        next_step = np.full((12, ), -1, dtype=np.int64)
        next_len, _ = state.fill_processing_buffers(next_step, 0, shifted_cur_mask)

        assert state.cached_prefix_len == 3
        assert plan.start == 3
        assert next_step[:next_len].tolist() == [3, 4, 5, 6]

    def test_shifted_window_uses_frozen_old_mask_not_overwritten_view(self):
        state = DelayedCacheState.new(
            block_length=8,
            window_length=12,
            chunked_decode_enabled=True,
            chunk_size=4,
            extended_window_enabled=True,
        )

        old_window_mask = np.array([
            DLLM_CACHED,
            DLLM_CACHED,
            DLLM_CACHED,
            DLLM_CACHED,
            DLLM_CACHED,
            DLLM_CACHED,
            DLLM_CACHED,
            DLLM_CACHED,
            DLLM_UNMASKED,
            DLLM_UNMASKED,
            DLLM_UNMASKED,
            DLLM_MASKED,
        ],
                                   dtype=np.uint8)
        current_window_mask = np.array([
            DLLM_CACHED,
            DLLM_CACHED,
            DLLM_CACHED,
            DLLM_CACHED,
            DLLM_CACHED,
            DLLM_CACHED,
            DLLM_CACHED,
            DLLM_CACHED,
            DLLM_UNMASKED,
            DLLM_UNMASKED,
            DLLM_UNMASKED,
            DLLM_UNMASKED,
        ],
                                       dtype=np.uint8)

        old_window_view = old_window_mask
        frozen_old_window = old_window_view.copy()
        old_window_view[:] = current_window_mask

        shifted_frozen = np.concatenate([
            frozen_old_window[8:],
            np.full((8, ), DLLM_MASKED, dtype=np.uint8),
        ])[:12]
        shifted_overwritten = np.concatenate([
            old_window_view[8:],
            np.full((8, ), DLLM_MASKED, dtype=np.uint8),
        ])[:12]

        assert state._leading_non_mask_prefix_len(shifted_frozen) == 3
        assert state._leading_non_mask_prefix_len(shifted_overwritten) == 4

        state.prime_from_shifted_window(shifted_frozen)
        next_step = np.full((12, ), -1, dtype=np.int64)
        next_len, _ = state.fill_processing_buffers(next_step, 0, shifted_overwritten)
        assert next_step[:next_len].tolist() == [3, 4, 5, 6]

    def test_mask_stats_use_processing_window_row_width(self):
        inputs = SimpleNamespace(seq_length=torch.tensor([64, 64], dtype=torch.long))
        old_mask = torch.tensor(
            [DLLM_MASKED] * 64 + [DLLM_UNMASKED] * 64,
            dtype=torch.uint8,
        )
        new_mask = old_mask.clone()
        new_mask[0] = DLLM_UNMASKED

        old_v, new_v = _reshape_dllm_masks_for_stats(inputs, old_mask, new_mask)

        assert old_v.shape == (2, 64)
        assert new_v.shape == (2, 64)
        assert ((old_v == DLLM_MASKED) & (new_v == DLLM_UNMASKED)).sum(dim=1).tolist() == [1, 0]

    def test_inputs_maker_uses_processing_window_capacity(self):
        cfg = _make_dllm_config()
        captured = {}

        class DummyScheduler:

            def get_block_tables(self, messages):
                return [np.array([0, 1], dtype=np.int32)]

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
                self.token_ids = np.arange(12, dtype=np.int64)
                self.dllm_mask = np.array([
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
                    DLLM_MASKED,
                ],
                                          dtype=np.uint8)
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
                self.fill_processing_buffers_extended_window_calls = 0

            def prepare_processing_plan(self, extended_window_active=None):
                return None

            def get_chunked_decode_stats(self, extended_window_active=None):
                return (0, 6)

            def set_this_step_num_processing_mask(self, n):
                self.num_processing_mask = n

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

            def fill_processing_buffers_extended_window(self,
                                                       processing_indices_buffer,
                                                       processing_offset=0,
                                                       processing_mask_row_indices_buffer=None,
                                                       processing_mask_dense_offsets_buffer=None,
                                                       processing_mask_offset=0,
                                                       seq_idx=0):
                self.fill_processing_buffers_extended_window_calls += 1
                local_indices = np.array([6, 7, 8, 9], dtype=np.int64)
                processing_indices_buffer[processing_offset:processing_offset + local_indices.size] = local_indices
                processing_mask_row_indices_buffer[processing_mask_offset:processing_mask_offset + 4] = np.arange(
                    processing_offset, processing_offset + 4, dtype=np.int64)
                processing_mask_dense_offsets_buffer[processing_mask_offset:processing_mask_offset + 4] = (
                    seq_idx * 12 + local_indices)
                return 4, 4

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
            config=InputsMakerConfig(max_batches=2, max_prefill_token_num=64, role=EngineRole.Decode),
            chunked_decode_scheduler=SimpleNamespace(schedule=lambda non_mask, mask: [4]),
        )

        def _fake_pinned_buffers(max_tokens: int):
            captured['max_tokens'] = max_tokens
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

        msg = DummyMessage()
        model_inputs = maker.create_model_inputs([msg], is_prefill=False)
        assert captured['max_tokens'] == maker.config.max_batches * 12
        assert model_inputs.processing_indices.tolist() == [6, 7, 8, 9]
        assert model_inputs.processing_mask_dense_offsets.tolist() == [6, 7, 8, 9]
        assert msg.fill_processing_buffers_calls == 0
        assert msg.fill_processing_buffers_extended_window_calls == 1

    def test_model_agent_shifts_active_window_when_first_block_is_cached(self):
        cfg = _make_dllm_config()
        strategy = DLLMModelAgentStrategy(dllm_config=cfg, dllm_mask_token=0)
        next_token_ids = torch.arange(1, 13, dtype=torch.long)
        dllm_mask = torch.tensor(
            [DLLM_CACHED] * 8 + [DLLM_UNMASKED, DLLM_UNMASKED, DLLM_UNMASKED, DLLM_UNMASKED],
            dtype=torch.uint8,
        )
        seq_lens = torch.tensor([12], dtype=torch.long)

        shifted_ids, shifted_mask, step_seqlens = strategy._update_dllm(next_token_ids, dllm_mask, seq_lens)

        assert step_seqlens.tolist() == [8]
        assert shifted_ids.tolist() == [9, 10, 11, 12, 0, 0, 0, 0, 0, 0, 0, 0]
        assert shifted_mask.tolist() == [DLLM_UNMASKED, DLLM_UNMASKED, DLLM_UNMASKED, DLLM_UNMASKED] + [DLLM_MASKED
                                                                                                          ] * 8

    def test_slice_outputs_keeps_prefill_block_local(self):
        cfg = _make_dllm_config()
        strategy = DLLMModelAgentStrategy(dllm_config=cfg, dllm_mask_token=0)
        inputs = torch.arange(16, dtype=torch.float32).view(16, 1)
        seq_length = torch.tensor([16], dtype=torch.long)

        prefill_rows = strategy.slice_outputs(inputs, seq_length, is_decoding=False)
        decode_rows = strategy.slice_outputs(inputs, seq_length, is_decoding=True)

        assert prefill_rows.shape == (8, 1)
        torch.testing.assert_close(prefill_rows, inputs[-8:])
        torch.testing.assert_close(decode_rows, inputs)

    def test_row_width_stays_block_local_outside_extended_decode(self):
        cfg = _make_dllm_config()
        strategy = DLLMModelAgentStrategy(dllm_config=cfg, dllm_mask_token=0)

        prefill_inputs = SimpleNamespace(seq_length=torch.tensor([320, 96], dtype=torch.long), is_decoding=False)
        decode_inputs = SimpleNamespace(seq_length=torch.tensor([12], dtype=torch.long), is_decoding=True)

        assert strategy._row_width(prefill_inputs) == cfg.block_length
        assert strategy._row_width(decode_inputs) == cfg.processing_window_length

    def test_sampling_inputs_keep_prefill_block_local(self):
        cfg = _make_dllm_config()
        strategy = DLLMSamplingStrategy(pad_token_id=0, dllm_block_length=cfg.block_length, dllm_config=cfg)

        seqs = [
            SimpleNamespace(
                num_token_ids=32,
                num_valid_ids=32,
                num_new_tokens=0,
                session=SimpleNamespace(session_id=1),
                seq_id=11,
                valid_ids=np.arange(32, dtype=np.int64),
                sampling_param=SimpleNamespace(
                    temperature=1.0,
                    repetition_penalty=1.0,
                    top_k=1,
                    top_p=1.0,
                    min_p=0.0,
                    random_seed=None,
                    response_format=None,
                    bad_words=[3, 4],
                    stop_words=[],
                    ignore_eos=False,
                    min_new_tokens=0,
                    logits_processors=None,
                    num_logprobs=0,
                ),
            ),
            SimpleNamespace(
                num_token_ids=40,
                num_valid_ids=40,
                num_new_tokens=0,
                session=SimpleNamespace(session_id=2),
                seq_id=22,
                valid_ids=np.arange(40, dtype=np.int64),
                sampling_param=SimpleNamespace(
                    temperature=1.0,
                    repetition_penalty=1.0,
                    top_k=1,
                    top_p=1.0,
                    min_p=0.0,
                    random_seed=None,
                    response_format=None,
                    bad_words=[5, 6],
                    stop_words=[],
                    ignore_eos=False,
                    min_new_tokens=0,
                    logits_processors=None,
                    num_logprobs=0,
                ),
            ),
        ]

        sampling_inputs = strategy.make_sampling_inputs(seqs, is_decoding=False)

        assert sampling_inputs.batch_size == 16
        assert sampling_inputs.bad_words.shape == (16, 2)
        assert sampling_inputs.bad_mask.shape == (16, 2)

    def test_stopping_criteria_handles_row_repeated_stop_words(self):
        stop_words = torch.tensor([[4]] * 16, dtype=torch.long)
        token_ids = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 13, 14, 15, 16, 17, 18], dtype=torch.long)
        inputs = SimpleNamespace(
            seq_length=torch.tensor([8, 8], dtype=torch.long),
            history_lengths=torch.tensor([0, 0], dtype=torch.long),
        )
        extra_inputs = DLLMExtraInputs(dllm_mask=torch.full((16, ), DLLM_UNMASKED, dtype=torch.uint8))
        stopping = DLLMStoppingCriteria(
            num_appendable_ids=torch.tensor([16, 16], dtype=torch.long),
            output_start_pos=torch.tensor([0, 0], dtype=torch.long),
            block_length=8,
        )

        stopped, stop_pos, _ = stopping.step(token_ids, stop_words, inputs=inputs, extra_inputs=extra_inputs)

        assert stopped.tolist() == [True, False]
        assert stop_pos[0].item() == 3
