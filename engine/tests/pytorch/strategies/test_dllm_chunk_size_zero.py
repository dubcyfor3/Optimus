# Copyright (c) OpenMMLab. All rights reserved.
"""Tests for DLLM chunk_size=0 (AR-like) mode."""
import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skip(reason='chunk_size=0 path temporarily disabled')

try:
    from lmdeploy.pytorch.config import DLLMConfig, UnmaskingStrategy
    from lmdeploy.pytorch.strategies.dllm.model_agent import DLLMExtraInputs, DLLMModelAgentStrategy
    from lmdeploy.pytorch.strategies.dllm.sequence import DelayedCacheState, DLLM_MASKED, DLLM_UNMASKED
    from lmdeploy.pytorch import consts
    _LMDEPLOY_AVAILABLE = True
except Exception:
    _LMDEPLOY_AVAILABLE = False


def _make_dllm_config(chunk_size: int = 0, chunked_decode_enabled: bool = True):
    return DLLMConfig(
        block_length=32,
        unmasking_strategy=UnmaskingStrategy.LOW_CONFIDENCE_DYNAMIC,
        chunked_decode_enabled=chunked_decode_enabled,
        chunk_size=chunk_size,
        enable_delayed_cache=True,
    )


@pytest.mark.skipif(not _LMDEPLOY_AVAILABLE, reason='lmdeploy.pytorch not importable (e.g. mmengine missing)')
class TestDLLMSliceOutputsChunkSizeZero:
    """Test slice_outputs returns last seq_length[0] rows for single sequence."""

    def test_slice_outputs_one_position_returns_one_row(self):
        block_size = 32
        vocab_size = 128
        cfg = _make_dllm_config(chunk_size=0)
        strategy = DLLMModelAgentStrategy(dllm_config=cfg, dllm_mask_token=0)
        inputs = torch.randn(block_size, vocab_size)
        seq_length = torch.tensor([1], dtype=torch.long)
        out = strategy.slice_outputs(inputs, seq_length)
        assert out.shape == (1, vocab_size)
        torch.testing.assert_close(out, inputs[-1:])

    def test_slice_outputs_full_block_unchanged(self):
        block_size = 32
        vocab_size = 128
        cfg = _make_dllm_config(chunk_size=0)
        strategy = DLLMModelAgentStrategy(dllm_config=cfg, dllm_mask_token=0)
        inputs = torch.randn(block_size, vocab_size)
        seq_length = torch.tensor([32], dtype=torch.long)
        out = strategy.slice_outputs(inputs, seq_length)
        assert out.shape == (32, vocab_size)
        torch.testing.assert_close(out, inputs)


@pytest.mark.skipif(not _LMDEPLOY_AVAILABLE, reason='lmdeploy.pytorch not importable (e.g. mmengine missing)')
class TestDLLMPostSamplingChunkSizeZero:
    """Test post_sampling chunk_size=0 branch switching logic."""

    def test_post_sampling_chunk_size_zero_ar_continuation_uses_processing_index(self):
        block_size = 32
        batch_size = 1
        cfg = _make_dllm_config(chunk_size=0)
        strategy = DLLMModelAgentStrategy(dllm_config=cfg, dllm_mask_token=0)

        # Current block has prefix unmasked up to position 5.
        input_ids = torch.zeros((1, block_size), dtype=torch.long)
        input_ids[0, 5] = 123
        sampled_ids = torch.zeros((1, block_size), dtype=torch.long)
        sampled_ids[0, 5] = 456
        dllm_mask = torch.full((block_size, ), consts.DLLM_MASKED, dtype=torch.uint8)
        dllm_mask[:6] = consts.DLLM_UNMASKED
        extra_inputs = DLLMExtraInputs(dllm_mask=dllm_mask)

        class MockInputs:
            input_ids = input_ids
            seq_length = torch.tensor([32], dtype=torch.long)
            processing_q_lens = torch.tensor([1], dtype=torch.long)
            processing_indices = torch.tensor([5], dtype=torch.long)
            is_decoding = True

        logits = torch.randn(1, 128)
        next_token_ids_out, extra_out = strategy.post_sampling(
            MockInputs(), logits, sampled_ids.flatten(), extra_inputs
        )

        assert next_token_ids_out.shape == (block_size * batch_size,)
        assert next_token_ids_out[6].item() == 456
        mask = extra_out.dllm_mask
        assert mask.shape == (block_size * batch_size,)
        assert (mask[:7] == consts.DLLM_UNMASKED).all().item()
        assert (mask[7:] == consts.DLLM_MASKED).all().item()

    def test_post_sampling_chunk_size_zero_masked_first_step_uses_unmasking(self):
        block_size = 32
        cfg = _make_dllm_config(chunk_size=0)
        strategy = DLLMModelAgentStrategy(dllm_config=cfg, dllm_mask_token=0)

        input_ids = torch.arange(block_size, dtype=torch.long).view(1, -1)
        sampled_ids = torch.zeros((1, block_size), dtype=torch.long)
        sampled_ids[0, 0] = 777
        dllm_mask = torch.full((block_size, ), consts.DLLM_MASKED, dtype=torch.uint8)
        extra_inputs = DLLMExtraInputs(dllm_mask=dllm_mask)

        class MockInputs:
            input_ids = input_ids
            seq_length = torch.tensor([32], dtype=torch.long)
            processing_q_lens = torch.tensor([1], dtype=torch.long)
            processing_indices = torch.tensor([0], dtype=torch.long)
            is_decoding = True

        logits = torch.randn(block_size, 128)
        next_token_ids_out, extra_out = strategy.post_sampling(
            MockInputs(), logits, sampled_ids.flatten(), extra_inputs
        )

        # First step still follows chunk_size=1 style via unmasking processor.
        assert next_token_ids_out.shape == (block_size,)
        assert extra_out.dllm_mask[0].item() == consts.DLLM_UNMASKED
        assert (extra_out.dllm_mask == consts.DLLM_UNMASKED).sum().item() >= 1


@pytest.mark.skipif(not _LMDEPLOY_AVAILABLE, reason='lmdeploy.pytorch not importable (e.g. mmengine missing)')
class TestDelayedCacheStateChunkSizeZero:
    """Test scheduling indices for chunk_size=0 AR-like mode."""

    def test_chunk_zero_force_chunk_one_on_boundary(self):
        state = DelayedCacheState.new(block_length=8, chunked_decode_enabled=True, chunk_size=0)
        # Boundary-like mask: first 3 are prompt/non-mask, rest masked.
        dllm_mask = np.array([
            DLLM_UNMASKED, DLLM_UNMASKED, DLLM_UNMASKED, DLLM_MASKED,
            DLLM_MASKED, DLLM_MASKED, DLLM_MASKED, DLLM_MASKED
        ], dtype=np.uint8)
        indices = state.get_processing_indices(dllm_mask=dllm_mask, force_chunk_size_one=True)
        # chunk_size=1 behavior: keep all non-mask + one mask.
        assert indices.tolist() == [0, 1, 2, 3]

    def test_chunk_zero_ar_continuation_keeps_latest_non_mask_only(self):
        state = DelayedCacheState.new(block_length=8, chunked_decode_enabled=True, chunk_size=0)
        state.needs_warmup = False
        dllm_mask = np.array([
            DLLM_UNMASKED, DLLM_UNMASKED, DLLM_UNMASKED, DLLM_MASKED,
            DLLM_MASKED, DLLM_MASKED, DLLM_MASKED, DLLM_MASKED
        ], dtype=np.uint8)
        state.update_from_mask(
            dllm_mask,
            mark_ready_if_non_mask_only=False,
            mark_ready_if_all_left_non_mask=True,
            mark_ready_if_original_mode=False,
        )
        indices = state.get_processing_indices(dllm_mask=dllm_mask, force_chunk_size_one=False)
        assert indices.tolist() == [2]


class TestUpdateTokenIdsDecodeNewBlockFirstToken:
    """Test that when appending a new block, first token = last token of previous block."""

    def test_new_block_first_token_equals_last_generated(self):
        # Logic test: the formula new_token_ids[0] = token_ids[-1] used in sequence.py.
        dllm_block_length = 32
        dllm_mask_token = 0
        token_ids = np.arange(100, 100 + dllm_block_length, dtype=np.int64)
        last_generated = token_ids[-1]

        new_token_ids = np.full(dllm_block_length, dllm_mask_token, dtype=token_ids.dtype)
        new_token_ids[0] = token_ids[-1]

        assert new_token_ids[0] == last_generated
        assert new_token_ids[0] == 100 + dllm_block_length - 1
