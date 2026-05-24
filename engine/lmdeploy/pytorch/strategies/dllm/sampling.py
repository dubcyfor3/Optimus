# Copyright (c) OpenMMLab. All rights reserved.
from typing import List

import torch
from torch.profiler import record_function

from lmdeploy.pytorch.config import DLLMConfig
from lmdeploy.pytorch.engine.logits_process import SamplingInputs
from lmdeploy.pytorch.messages import SchedulerSequence

from ..ar.sampling import ARSamplingStrategy

SeqList = List[SchedulerSequence]


class DLLMSamplingStrategy(ARSamplingStrategy):
    """Sampling strategy for autoregressive models."""

    def __init__(self, pad_token_id: int, dllm_block_length: int, dllm_config: DLLMConfig) -> None:
        super().__init__(pad_token_id)
        self.dllm_block_length = dllm_block_length
        self.dllm_config = dllm_config

    def _legacy_make_sampling_inputs(self, out: SamplingInputs) -> SamplingInputs:
        """Restore the original block-sized sampling layout."""
        dllm_block_length = self.dllm_block_length
        update_attr_names = [
            'temperature',
            'bad_words',
            'bad_mask',
            'stop_words',
            'stop_mask',
            'repetition_penalty',
            'top_k',
            'top_p',
            'min_p',
            'random_seeds',
            'random_offsets',
            'all_ids',
            'num_ignore_eos',
        ]
        for name in update_attr_names:
            attr = getattr(out, name)
            if attr is None:
                continue
            repeats = (dllm_block_length, ) + (1, ) * attr.dim()
            attr = attr[None].repeat(*repeats).flatten(0, 1)
            setattr(out, name, attr)

        if len(out.response_formats) > 0:
            new_resp_formats = []
            for resp in out.response_formats:
                new_resp_formats += [resp] * dllm_block_length
            out.response_formats = tuple(new_resp_formats)

        out.batch_size *= dllm_block_length
        return out

    def _row_lengths(self,
                     seqs: SeqList,
                     is_decoding: bool,
                     extended_window_active: bool = False) -> torch.LongTensor:
        """Match sampling tensor replication to the logits row layout."""
        use_extended_window = bool(is_decoding and extended_window_active)
        if use_extended_window:
            row_len = int(getattr(self.dllm_config, 'processing_window_length', self.dllm_block_length))
            return torch.full((len(seqs), ), row_len, dtype=torch.long)

        row_lengths = [max(1, min(int(seq.num_token_ids), self.dllm_block_length)) for seq in seqs]
        return torch.tensor(row_lengths, dtype=torch.long)

    @record_function('make_sampling_inputs')
    def make_sampling_inputs(self,
                             seqs: SeqList,
                             is_decoding: bool = False,
                             extended_window_active: bool = False) -> SamplingInputs:
        """Create sampling inputs from the sequences."""
        out = super().make_sampling_inputs(
            seqs,
            is_decoding=is_decoding,
            extended_window_active=extended_window_active)
        if not extended_window_active:
            return self._legacy_make_sampling_inputs(out)
        row_lengths = self._row_lengths(seqs, is_decoding=is_decoding, extended_window_active=extended_window_active)

        # repeat tensor
        update_attr_names = [
            'temperature',
            'bad_words',
            'bad_mask',
            'stop_words',
            'stop_mask',
            'repetition_penalty',
            'top_k',
            'top_p',
            'min_p',
            'random_seeds',
            'random_offsets',
            'all_ids',
            'num_ignore_eos',
        ]
        for name in update_attr_names:
            attr = getattr(out, name)
            if attr is None:
                continue
            attr = torch.repeat_interleave(attr, row_lengths.to(device=attr.device), dim=0)
            setattr(out, name, attr)

        if len(out.response_formats) > 0:
            new_resp_formats = []
            for resp, repeat in zip(out.response_formats, row_lengths.tolist()):
                new_resp_formats += [resp] * repeat
            out.response_formats = tuple(new_resp_formats)

        out.batch_size = int(row_lengths.sum().item())

        return out
