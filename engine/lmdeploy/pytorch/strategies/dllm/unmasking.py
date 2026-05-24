# Copyright (c) OpenMMLab. All rights reserved.
import torch
from torch.profiler import record_function

from lmdeploy.pytorch import consts
from lmdeploy.pytorch.config import DLLMConfig, UnmaskingStrategy

DLLM_MASKED = consts.DLLM_MASKED
DLLM_UNMASKED = consts.DLLM_UNMASKED
DLLM_CACHED = consts.DLLM_CACHED


class UnmaskingProcessor:

    def __init__(self, dllm_config: DLLMConfig):
        self.dllm_config = dllm_config

    def _get_scores(self, logits: torch.Tensor, token_ids: torch.Tensor):
        """Get scores."""
        scores = logits.softmax(dim=-1)
        if logits.size(-1) == 0:
            return scores.new_zeros((token_ids.numel(), ))
        safe_token_ids = token_ids.clamp(min=0, max=logits.size(-1) - 1)
        scores = scores.gather(-1, safe_token_ids.unsqueeze(-1)).flatten()
        return scores

    def _mark_completed_blocks_cached(self,
                                      dllm_mask: torch.Tensor,
                                      row_width: int | None = None):
        """Convert the leading cache block to cached once it is fully unmasked."""
        block_size = self.dllm_config.block_length if row_width is None else int(row_width)
        cache_block = self.dllm_config.block_length
        dllm_mask = dllm_mask.unflatten(0, (-1, block_size))
        first_block = dllm_mask[:, :cache_block]
        is_block_unmasked = (first_block == DLLM_UNMASKED).all(dim=1)
        dllm_mask[is_block_unmasked, :cache_block] = DLLM_CACHED
        return dllm_mask.flatten()

    def _apply_static_from_scores(self,
                                  scores: torch.Tensor,
                                  dllm_mask: torch.Tensor,
                                  valid_scores: torch.Tensor | None = None,
                                  row_width: int | None = None):
        """Apply static unmasking from per-position confidence scores."""
        block_size = self.dllm_config.block_length if row_width is None else int(row_width)
        is_masked = dllm_mask == DLLM_MASKED
        if valid_scores is None:
            valid_scores = is_masked
        else:
            valid_scores = valid_scores & is_masked
        masked_fill = torch.full_like(scores, torch.finfo(scores.dtype).min)
        scores = torch.where(valid_scores, scores, masked_fill)
        scores = scores.view(-1, block_size)
        dllm_mask = dllm_mask.view(-1, block_size)
        valid_scores = valid_scores.view_as(dllm_mask)
        topk = self._get_denoise_num()
        _, indices = scores.topk(topk, dim=-1)
        valid_counts = valid_scores.sum(dim=-1)
        selected = torch.zeros_like(valid_scores, dtype=torch.bool)
        selected.scatter_(
            -1,
            indices,
            torch.arange(topk, device=indices.device)[None, :] < valid_counts[:, None],
        )
        dllm_mask[selected] = DLLM_UNMASKED
        return dllm_mask.flatten()

    def _apply_dynamic_from_scores(self,
                                   scores: torch.Tensor,
                                   dllm_mask: torch.Tensor,
                                   row_width: int | None = None):
        """Apply dynamic unmasking from per-position confidence scores."""
        block_size = self.dllm_config.block_length if row_width is None else int(row_width)
        threshold = self.dllm_config.confidence_threshold
        is_masked = dllm_mask == DLLM_MASKED
        scores = torch.where(is_masked, scores, scores.new_zeros((1, )))
        scores = scores.view(-1, block_size)
        dllm_mask = dllm_mask.view(-1, block_size)
        _, indices = scores.topk(1, dim=-1)
        scores = scores.scatter(-1, indices, threshold)
        is_masked = is_masked.view_as(dllm_mask)
        is_masked &= scores >= threshold
        dllm_mask[is_masked] = DLLM_UNMASKED
        return dllm_mask.flatten()

    def _get_denoise_num(self):
        """Get denoise num."""
        block_size = self.dllm_config.block_length
        denoising_steps = self.dllm_config.denoising_steps
        if denoising_steps is None:
            denoising_steps = block_size
        num = block_size // self.dllm_config.denoising_steps
        num = max(1, min(num, block_size))
        return num

    def low_confidence_static(self, logits: torch.Tensor, token_ids: torch.Tensor, dllm_mask: torch.Tensor):
        """static."""
        scores = self._get_scores(logits, token_ids)
        return self._apply_static_from_scores(scores, dllm_mask)

    def low_confidence_dynamic(self, logits: torch.Tensor, token_ids: torch.Tensor, dllm_mask: torch.Tensor):
        """dynamic."""
        scores = self._get_scores(logits, token_ids)
        return self._apply_dynamic_from_scores(scores, dllm_mask)

    def _get_sparse_scores(self, logits: torch.Tensor, token_ids: torch.Tensor, dllm_mask: torch.Tensor,
                           dense_offsets: torch.Tensor):
        """Expand sparse masked-row scores back to dense block layout."""
        dense_offsets = dense_offsets.to(device=dllm_mask.device, dtype=torch.long)
        scores = logits.new_zeros((dllm_mask.numel(), ))
        valid_scores = torch.zeros((dllm_mask.numel(), ), dtype=torch.bool, device=dllm_mask.device)
        if dense_offsets.numel() > 0:
            sparse_scores = self._get_scores(logits, token_ids)
            scores.index_copy_(0, dense_offsets, sparse_scores)
            valid_scores.index_fill_(0, dense_offsets, True)
        return scores, valid_scores

    def low_confidence_static_sparse(self, logits: torch.Tensor, token_ids: torch.Tensor, dllm_mask: torch.Tensor,
                                     dense_offsets: torch.Tensor, row_width: int | None = None):
        """Static low-confidence unmasking for sparse masked rows."""
        scores, valid_scores = self._get_sparse_scores(logits, token_ids, dllm_mask, dense_offsets)
        return self._apply_static_from_scores(scores, dllm_mask, valid_scores=valid_scores, row_width=row_width)

    def low_confidence_dynamic_sparse(self, logits: torch.Tensor, token_ids: torch.Tensor, dllm_mask: torch.Tensor,
                                      dense_offsets: torch.Tensor, row_width: int | None = None):
        """Dynamic low-confidence unmasking for sparse masked rows."""
        scores, _ = self._get_sparse_scores(logits, token_ids, dllm_mask, dense_offsets)
        return self._apply_dynamic_from_scores(scores, dllm_mask, row_width=row_width)

    def sequential(self,
                   dllm_mask: torch.Tensor,
                   row_width: int | None = None):
        """sequential."""
        block_size = self.dllm_config.block_length if row_width is None else int(row_width)
        denoise_num = self._get_denoise_num()
        dllm_mask = dllm_mask.view(-1, block_size)
        is_masked = dllm_mask == DLLM_MASKED

        # get indices
        indices = is_masked.int().argmax(dim=1)
        ranges = torch.arange(0, denoise_num, device=indices.device, dtype=indices.dtype)
        indices = indices[:, None] + ranges[None, :]
        indices = indices % block_size

        dllm_unmasked = dllm_mask.clone()
        dllm_unmasked = dllm_unmasked.scatter(-1, indices, DLLM_UNMASKED)
        dllm_mask = torch.where(is_masked, dllm_unmasked, dllm_mask)

        return dllm_mask.flatten()

    @record_function('unmasking')
    def __call__(self,
                 logits: torch.Tensor,
                 input_ids: torch.Tensor,
                 token_ids: torch.Tensor,
                 dllm_mask: torch.Tensor,
                 row_width: int | None = None):
        """call. Returns updated masks/tokens and total newly unmasked token count."""
        masked_before = (dllm_mask == DLLM_MASKED).sum()

        strategy = self.dllm_config.unmasking_strategy
        if strategy is None:
            return dllm_mask, token_ids, masked_before.new_zeros(())

        dllm_mask = self._mark_completed_blocks_cached(dllm_mask, row_width=row_width)
        token_ids = torch.where(dllm_mask != DLLM_MASKED, input_ids, token_ids)
        if strategy == UnmaskingStrategy.LOW_CONFIDENCE_STATIC:
            dllm_mask = self._apply_static_from_scores(self._get_scores(logits, token_ids), dllm_mask, row_width=row_width)
        elif strategy == UnmaskingStrategy.LOW_CONFIDENCE_DYNAMIC:
            dllm_mask = self._apply_dynamic_from_scores(self._get_scores(logits, token_ids), dllm_mask, row_width=row_width)
        elif strategy == UnmaskingStrategy.SEQUENTIAL:
            dllm_mask = self.sequential(dllm_mask, row_width=row_width)
        else:
            raise RuntimeError(f'strategy {strategy} not supported.')

        masked_after = (dllm_mask == DLLM_MASKED).sum()
        return dllm_mask, token_ids, masked_before - masked_after

    @record_function('unmasking')
    def sparse(self,
               logits: torch.Tensor,
               input_ids: torch.Tensor,
               token_ids: torch.Tensor,
               dllm_mask: torch.Tensor,
               dense_offsets: torch.Tensor,
               row_width: int | None = None):
        """Sparse masked-row unmasking path for chunked delayed-cache decode."""
        device = dllm_mask.device
        dense_offsets = dense_offsets.to(device=device, dtype=torch.long)
        masked_before = (dllm_mask == DLLM_MASKED).sum()

        dllm_mask = self._mark_completed_blocks_cached(dllm_mask, row_width=row_width)

        dense_token_ids = input_ids.clone()
        if dense_offsets.numel() > 0:
            dense_token_ids.index_copy_(0, dense_offsets, token_ids)

        strategy = self.dllm_config.unmasking_strategy
        if strategy == UnmaskingStrategy.SEQUENTIAL:
            dllm_mask = self.sequential(dllm_mask, row_width=row_width)
        elif strategy == UnmaskingStrategy.LOW_CONFIDENCE_STATIC:
            dllm_mask = self.low_confidence_static_sparse(logits, token_ids, dllm_mask, dense_offsets, row_width=row_width)
        elif strategy == UnmaskingStrategy.LOW_CONFIDENCE_DYNAMIC:
            dllm_mask = self.low_confidence_dynamic_sparse(logits, token_ids, dllm_mask, dense_offsets, row_width=row_width)
        else:
            raise RuntimeError(f'strategy {strategy} not supported.')
        masked_after = (dllm_mask == DLLM_MASKED).sum()
        return dllm_mask, dense_token_ids, masked_before - masked_after
