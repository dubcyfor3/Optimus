# Copyright (c) OpenMMLab. All rights reserved.
import torch

from lmdeploy.pytorch.model_inputs import ModelInputs

from ..base.model_inputs import ModelInputsStrategy, make_dummy_inputs


class ARModelInputsStrategy(ModelInputsStrategy):

    def __init__(self,
                 block_size: int = 1,
                 enable_delayed_cache: bool = False,
                 num_attention_heads: int = 1,
                 num_key_value_heads: int = 1):
        self.block_size = block_size
        self.enable_delayed_cache = enable_delayed_cache
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads

    def make_dummy(self,
                   batch_size: int,
                   is_decoding: bool,
                   device: str = 'cpu',
                   dummy_block_id: int = 0,
                   vocab_size: int = 1) -> ModelInputs:
        """Create dummy model inputs."""
        inputs = make_dummy_inputs(batch_size,
                                   max_q_seqlen=1,
                                   is_decoding=is_decoding,
                                   device=device,
                                   dummy_block_id=dummy_block_id,
                                   vocab_size=vocab_size)
        # AR delayed-cache warmup: provide processing metadata so decode capture
        # follows delayed-cache attention path while keeping AR strategy/sampling.
        if self.enable_delayed_cache and is_decoding:
            per_seq_indices = torch.zeros(1, dtype=torch.long, device=device)
            inputs.processing_indices = per_seq_indices.repeat(batch_size)
            inputs.processing_q_lens = torch.ones((batch_size, ), dtype=torch.long, device=device)
            inputs.processing_max_q_len = 1
            from ..dllm.model_inputs import _build_ragged_metadata_for_warmup
            # AR decode query length is 1. Build warmup tile metadata for q=1
            # so cuda graph delayed-cache buffers and incoming metadata align.
            tile_to_seq, seq_tile_offsets = _build_ragged_metadata_for_warmup(
                batch_size=batch_size,
                block_size=1,
                num_attention_heads=self.num_attention_heads,
                num_key_value_heads=self.num_key_value_heads,
                device=device,
            )
            inputs.ragged_tile_to_seq = tile_to_seq
            inputs.ragged_seq_tile_offsets = seq_tile_offsets
        return inputs
