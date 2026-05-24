# Copyright (c) OpenMMLab. All rights reserved.

import math
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn
from transformers.configuration_utils import PretrainedConfig

from lmdeploy.pytorch.model_inputs import StepContext, StepContextManager, get_step_ctx_manager
from lmdeploy.pytorch.nn import ApplyRotaryEmb, Attention, RMSNorm, SiluAndMul, build_rotary_embedding_from_config
from lmdeploy.pytorch.nn.linear import (build_down_linear, build_gateup_linear, build_o_proj, build_qkv_proj,
                                        build_rowwise_linear)
from lmdeploy.pytorch.weight_loader.model_weight_loader import load_weight

from .utils.cudagraph import CudaGraphMixin

# Histogram: number of tokens processed -> appearance count (across all sequences and decode steps).
_dllm_processed_counts_hist: Dict[int, int] = {}

# Histogram: number of tokens that turned mask->unmask per sequence per decode step -> appearance count.
_dllm_unmasked_counts_hist: Dict[int, int] = {}

# Histogram: (mask_tokens_processed, unmasked_tokens) per sequence per decode step -> appearance count.
# Keys are (int, int); for JSON save use e.g. {f"{k[0]},{k[1]}": v for k, v in hist.items()}.
_dllm_mask_unmasked_pairs_hist: Dict[Tuple[int, int], int] = {}


def record_dllm_processed_counts(per_seq_counts: List[int]) -> None:
    """Update histogram with per-sequence processed token counts for one decode forward."""
    for c in per_seq_counts:
        _dllm_processed_counts_hist[c] = _dllm_processed_counts_hist.get(c, 0) + 1


def get_dllm_processed_counts_hist() -> Dict[int, int]:
    """Return a copy of the histogram (for saving)."""
    return dict(_dllm_processed_counts_hist)


def compute_dllm_processed_counts_stats(hist: Dict[int, int]) -> Dict[str, float]:
    """Compute summary stats from a histogram of processed token counts (count -> frequency)."""
    if not hist:
        return {}
    total = sum(hist.values())
    if total <= 0:
        return {}
    sum_x = sum(k * v for k, v in hist.items())
    sum_x2 = sum(k * k * v for k, v in hist.items())
    mean = sum_x / total
    variance = (sum_x2 / total) - (mean * mean)
    std = math.sqrt(max(0.0, variance))
    keys_sorted = sorted(hist.keys())
    cum = 0
    median = keys_sorted[-1]
    half = total / 2.0
    for k in keys_sorted:
        cum += hist[k]
        if cum >= half:
            median = k
            break
    return {
        'total_samples': float(total),
        'mean': mean,
        'std': std,
        'min': float(min(hist.keys())),
        'max': float(max(hist.keys())),
        'median': float(median),
    }


def clear_dllm_processed_counts_log() -> None:
    """Clear the histogram (call after saving)."""
    _dllm_processed_counts_hist.clear()


def record_dllm_unmasked_counts(per_seq_counts: List[int]) -> None:
    """Update histogram with per-sequence unmasked token counts (mask->non-mask) for one decode forward."""
    for c in per_seq_counts:
        _dllm_unmasked_counts_hist[c] = _dllm_unmasked_counts_hist.get(c, 0) + 1


def get_dllm_unmasked_counts_hist() -> Dict[int, int]:
    """Return a copy of the unmasked-count histogram (for saving)."""
    return dict(_dllm_unmasked_counts_hist)


def compute_dllm_unmasked_counts_stats(hist: Dict[int, int]) -> Dict[str, float]:
    """Compute summary stats from a histogram of unmasked token counts (count -> frequency)."""
    if not hist:
        return {}
    total = sum(hist.values())
    if total <= 0:
        return {}
    sum_x = sum(k * v for k, v in hist.items())
    sum_x2 = sum(k * k * v for k, v in hist.items())
    mean = sum_x / total
    variance = (sum_x2 / total) - (mean * mean)
    std = math.sqrt(max(0.0, variance))
    keys_sorted = sorted(hist.keys())
    cum = 0
    median = keys_sorted[-1]
    half = total / 2.0
    for k in keys_sorted:
        cum += hist[k]
        if cum >= half:
            median = k
            break
    return {
        'total_samples': float(total),
        'mean': mean,
        'std': std,
        'min': float(min(hist.keys())),
        'max': float(max(hist.keys())),
        'median': float(median),
    }


def clear_dllm_unmasked_counts_log() -> None:
    """Clear the unmasked-count histogram (call after saving)."""
    _dllm_unmasked_counts_hist.clear()


def record_dllm_mask_unmasked_pairs(pairs: List[Tuple[int, int]]) -> None:
    """Update histogram with (mask_tokens_processed, unmasked_tokens) per sequence for one decode forward."""
    for key in pairs:
        _dllm_mask_unmasked_pairs_hist[key] = _dllm_mask_unmasked_pairs_hist.get(key, 0) + 1


def get_dllm_mask_unmasked_pairs_hist() -> Dict[Tuple[int, int], int]:
    """Return a copy of the (mask_processed, unmasked) histogram (for saving).
    For JSON, use e.g. {f"{k[0]},{k[1]}": v for k, v in hist.items()}."""
    return dict(_dllm_mask_unmasked_pairs_hist)


def compute_dllm_mask_unmasked_pairs_stats(hist: Dict[Tuple[int, int], int]) -> Dict[str, float]:
    """Compute summary stats from (mask_processed, unmasked) pair histogram.

    Returns unmask-to-mask ratio (overall and per-sample mean/std/min/max), plus
    marginal stats for mask_processed and unmasked counts.
    """
    if not hist:
        return {}
    total_samples = sum(hist.values())
    if total_samples <= 0:
        return {}

    total_mask = sum(m * v for (m, u), v in hist.items())
    total_unmasked = sum(u * v for (m, u), v in hist.items())
    sum_m2 = sum(m * m * v for (m, u), v in hist.items())
    sum_u2 = sum(u * u * v for (m, u), v in hist.items())

    mean_mask = total_mask / total_samples
    mean_unmasked = total_unmasked / total_samples
    var_mask = (sum_m2 / total_samples) - (mean_mask * mean_mask)
    var_unmasked = (sum_u2 / total_samples) - (mean_unmasked * mean_unmasked)

    # Overall unmask-to-mask ratio
    unmask_to_mask_ratio = total_unmasked / total_mask if total_mask > 0 else 0.0

    # Per-sample ratio u/m (only keys with m > 0)
    ratio_weights = [(u / m, v) for (m, u), v in hist.items() if m > 0]
    if not ratio_weights:
        ratio_mean = 0.0
        ratio_std = 0.0
        ratio_min = 0.0
        ratio_max = 0.0
    else:
        ratio_samples = sum(v for _, v in ratio_weights)
        ratio_mean = sum(r * v for r, v in ratio_weights) / ratio_samples
        ratio_var = sum(v * (r - ratio_mean) ** 2 for r, v in ratio_weights) / ratio_samples
        ratio_std = math.sqrt(max(0.0, ratio_var))
        ratios = [r for r, _ in ratio_weights]
        ratio_min = float(min(ratios))
        ratio_max = float(max(ratios))

    mask_vals = [m for (m, _), _ in hist.items()]
    unmasked_vals = [u for (_, u), _ in hist.items()]

    return {
        'total_samples': float(total_samples),
        'total_mask_processed': float(total_mask),
        'total_unmasked': float(total_unmasked),
        'unmask_to_mask_ratio': unmask_to_mask_ratio,
        'unmask_to_mask_ratio_mean': ratio_mean,
        'unmask_to_mask_ratio_std': ratio_std,
        'unmask_to_mask_ratio_min': ratio_min,
        'unmask_to_mask_ratio_max': ratio_max,
        'mask_processed_mean': mean_mask,
        'mask_processed_std': math.sqrt(max(0.0, var_mask)),
        'mask_processed_min': float(min(mask_vals)),
        'mask_processed_max': float(max(mask_vals)),
        'unmasked_mean': mean_unmasked,
        'unmasked_std': math.sqrt(max(0.0, var_unmasked)),
        'unmasked_min': float(min(unmasked_vals)),
        'unmasked_max': float(max(unmasked_vals)),
    }


def clear_dllm_mask_unmasked_pairs_log() -> None:
    """Clear the (mask_processed, unmasked) pairs histogram (call after saving)."""
    _dllm_mask_unmasked_pairs_hist.clear()


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Repeat KV heads to match attention heads."""
    if n_rep == 1:
        return hidden_states
    batch, num_kv_heads, seq_len, head_dim = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_kv_heads, n_rep, seq_len, head_dim)
    return hidden_states.reshape(batch, num_kv_heads * n_rep, seq_len, head_dim)


class SDARAttention(nn.Module):
    """attention."""

    def __init__(self,
                 config: PretrainedConfig,
                 layer_idx: int,
                 dtype: torch.dtype = None,
                 device: torch.device = None):
        super().__init__()
        self.layer_idx = layer_idx
        quantization_config = getattr(config, 'quantization_config', None)
        num_heads = config.num_attention_heads
        num_key_value_heads = config.num_key_value_heads
        hidden_size = config.hidden_size
        head_dim = getattr(config, 'head_dim', hidden_size // num_heads)
        num_replicate_kv_heads = getattr(config, 'num_replicate_key_value_heads', 1)
        # packed qkv
        # Qwen3 uses 'config.attention_bias = False' for q/k/o projections
        self.qkv_proj = build_qkv_proj(hidden_size,
                                       num_q_heads=num_heads,
                                       num_kv_heads=num_key_value_heads,
                                       head_size=head_dim,
                                       bias=config.attention_bias,
                                       quant_config=quantization_config,
                                       dtype=dtype,
                                       device=device,
                                       num_replicate_kv_heads=num_replicate_kv_heads)

        # rotary embedding
        self.apply_rotary_pos_emb = ApplyRotaryEmb()
        dllm_block_length = config.dllm_block_length

        # attention
        self.attn_fwd = Attention(
            num_heads,
            head_dim,
            num_kv_heads=num_key_value_heads,
            v_head_size=head_dim,
            sliding_window=config.sliding_window,
            block_sparse_size=dllm_block_length,
        )
        self.num_attention_heads = num_heads
        self.num_key_value_heads = num_key_value_heads
        self.num_key_value_groups = max(1, num_heads // num_key_value_heads)
        self.head_dim = head_dim
        self.scale = head_dim**-0.5

        # o_proj
        self.o_proj = build_o_proj(num_heads * head_dim,
                                   hidden_size,
                                   bias=config.attention_bias,
                                   quant_config=quantization_config,
                                   dtype=dtype,
                                   device=device,
                                   is_tp=True)

        # q, k norm
        self.q_norm = RMSNorm(head_dim, config.rms_norm_eps, dtype=dtype, device=device)
        self.k_norm = RMSNorm(head_dim, config.rms_norm_eps, dtype=dtype, device=device)

    def forward(
        self,
        hidden_states: torch.Tensor,
        rotary_pos_emb: Tuple[torch.FloatTensor, torch.FloatTensor],
        past_key_value: Optional[Tuple[torch.Tensor]] = None,
        attn_metadata: Any = None,
        residual: Optional[torch.Tensor] = None,
    ):
        """Rewrite of LlamaAttention.forward."""
        updated_residual = residual
        context = self._get_context()

        # qkv proj
        qkv_states = self.qkv_proj(hidden_states)
        # (-1, heads, head_dim)
        qkv_states = qkv_states.flatten(0, -2)
        query_states, key_states, value_states = self.qkv_proj.split_qkv(qkv_states)

        # apply q, k norm
        query_states = self.q_norm(query_states)
        key_states = self.k_norm(key_states)

        # apply rotary embedding
        cos, sin = rotary_pos_emb
        query_states, key_states = self.apply_rotary_pos_emb(
            query_states,
            key_states,
            cos,
            sin,
        )

        k_cache = past_key_value[0]
        v_cache = past_key_value[1]
        has_scales = len(past_key_value) > 2
        k_scales = None if not has_scales else past_key_value[2]
        v_scales = None if not has_scales else past_key_value[3]
        attn_output = self.attn_fwd(
            query_states,
            key_states,
            value_states,
            k_cache,
            v_cache,
            attn_metadata,
            k_scales_zeros=k_scales,
            v_scales_zeros=v_scales,
            inplace=True,
        )
        attn_output = attn_output.reshape(*hidden_states.shape[:-1], -1)

        # o proj
        attn_output = self.o_proj(attn_output)
        return attn_output, updated_residual

    def _get_context(self) -> Optional[StepContext]:
        mgr = get_step_ctx_manager()
        return mgr.current_context()


class SDARMLP(nn.Module):
    """mlp."""

    def __init__(self, config: PretrainedConfig, dtype: torch.dtype = None, device: torch.device = None):
        super().__init__()
        quantization_config = getattr(config, 'quantization_config', None)
        # gate up
        self.gate_up_proj = build_gateup_linear(
            config.hidden_size,
            [config.intermediate_size, config.intermediate_size],
            bias=False,
            dtype=dtype,
            device=device,
            quant_config=quantization_config,
            is_tp=True,
        )

        # silu and mul
        self.act_fn = SiluAndMul(inplace=True)

        # down
        self.down_proj = build_down_linear(config.intermediate_size,
                                           config.hidden_size,
                                           bias=False,
                                           quant_config=quantization_config,
                                           dtype=dtype,
                                           device=device,
                                           is_tp=True)

    def forward(self, x):
        """forward."""
        gate_up = self.gate_up_proj(x)
        act = self.act_fn(gate_up)
        return self.down_proj(act)


class SDARDecoderLayer(nn.Module):
    """Decode layer."""

    def __init__(self,
                 config: PretrainedConfig,
                 layer_idx: int,
                 dtype: torch.dtype = None,
                 device: torch.device = None):
        super().__init__()
        self.layer_idx = layer_idx
        quantization_config = getattr(config, 'quantization_config', None)

        # build attention layer
        self.self_attn = SDARAttention(config,
                                       layer_idx=layer_idx,
                                       dtype=dtype,
                                       device=device)

        # build MLP
        self.mlp = SDARMLP(config, dtype=dtype, device=device)

        # build input layer norm
        self.input_layernorm = RMSNorm(config.hidden_size,
                                       config.rms_norm_eps,
                                       quant_config=quantization_config,
                                       dtype=dtype,
                                       device=device)

        # build attention layer norm
        self.post_attention_layernorm = RMSNorm(config.hidden_size,
                                                config.rms_norm_eps,
                                                quant_config=quantization_config,
                                                dtype=dtype,
                                                device=device)

    def forward(
        self,
        hidden_states: torch.Tensor,
        rotary_pos_emb: Tuple[torch.FloatTensor, torch.FloatTensor],
        past_key_value: Optional[List[torch.FloatTensor]],
        residual: Optional[torch.Tensor] = None,
        attn_metadata: Any = None,
    ):

        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)

        # Self Attention
        hidden_states, residual = self.self_attn(
            hidden_states=hidden_states,
            rotary_pos_emb=rotary_pos_emb,
            past_key_value=past_key_value,
            attn_metadata=attn_metadata,
            residual=residual,
        )

        # Fully Connected
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)

        outputs = (hidden_states, residual)
        return outputs

class SDARModel(nn.Module):
    """model."""

    def __init__(self,
                 config: PretrainedConfig,
                 dtype: torch.dtype = None,
                 device: torch.device = None):
        super().__init__()
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size,
                                         config.hidden_size,
                                         self.padding_idx,
                                         dtype=dtype,
                                         device=device)

        # build all decode layers
        self.layers = nn.ModuleList([
            SDARDecoderLayer(config,
                             layer_idx,
                             dtype=dtype,
                             device=device)
            for layer_idx in range(config.num_hidden_layers)
        ])

        # build norm
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps, dtype=dtype, device=device)

        # build rotary embedding
        self.rotary_emb = build_rotary_embedding_from_config(config)

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        attn_metadata: Any = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
    ):
        """Rewrite of forward."""

        # token embedding
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        hidden_states = inputs_embeds

        # rotary embedding
        cos, sin = self.rotary_emb(hidden_states, position_ids)
        cos, sin = cos[0], sin[0]
        rotary_pos_emb = (cos, sin)
        context = get_step_ctx_manager().current_context()
        if context is not None:
            context.rotary_pos_emb = rotary_pos_emb

        # decoding
        residual = None
        for idx, decoder_layer in enumerate(self.layers):
            past_key_value = past_key_values[idx]
            if context is not None:
                rotary_override = getattr(context, 'rotary_pos_emb', None)
                if rotary_override is not None:
                    rotary_pos_emb = rotary_override
            hidden_states, residual = decoder_layer(
                hidden_states,
                rotary_pos_emb=rotary_pos_emb,
                past_key_value=past_key_value,
                residual=residual,
                attn_metadata=attn_metadata,
            )

        # norm
        hidden_states, _ = self.norm(hidden_states, residual)

        return hidden_states

    def get_input_embeddings(self):
        """Get input embeddings."""
        return self.embed_tokens


class SDARForCausalLM(nn.Module, CudaGraphMixin):
    """ModelForCausalLM."""

    packed_modules_mapping = {
        'qkv_proj': [
            'q_proj',
            'k_proj',
            'v_proj',
        ],
        'gate_up_proj': [
            'gate_proj',
            'up_proj',
        ],
    }

    def __init__(self,
                 config: PretrainedConfig,
                 ctx_mgr: StepContextManager,
                 dtype: torch.dtype = None,
                 device: torch.device = None):
        super().__init__()
        self.config = config
        self.ctx_mgr = ctx_mgr
        dllm_cfg = ctx_mgr.build_ctx.dllm_config
        if dllm_cfg is not None:
            config.dllm_block_length = dllm_cfg.block_length
        # build model
        self.model = SDARModel(config,
                               dtype=dtype,
                               device=device)
        # build lm_head
        self.lm_head = build_rowwise_linear(config.hidden_size,
                                            config.vocab_size,
                                            bias=False,
                                            dtype=dtype,
                                            device=device)

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        past_key_values: List[List[torch.Tensor]],
        attn_metadata: Any = None,
        inputs_embeds: torch.Tensor = None,
        **kwargs,
    ):
        # context = get_step_ctx_manager().current_context()
        # if context.is_decoding:
        #     print("batch_size:", attn_metadata.q_seqlens.size(0), "num_tokens:", input_ids.size(1))
        """Model forward, return logits."""
        hidden_states = self.model(
            input_ids=input_ids,
            position_ids=position_ids,
            past_key_values=past_key_values,
            attn_metadata=attn_metadata,
            inputs_embeds=inputs_embeds,
        )
        return hidden_states

    def get_logits(self, hidden_states: torch.Tensor):
        """Compute logits of the model output."""
        return self.lm_head(hidden_states)

    def update_weights(self):
        """Update weights."""
        if self.config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def get_input_embeddings(self):
        """Get input embeddings."""
        return self.model.get_input_embeddings()

    def prepare_inputs_for_generation(
        self,
        past_key_values: List[List[torch.Tensor]],
        inputs_embeds: Optional[torch.Tensor] = None,
        context: StepContext = None,
    ):
        """Prepare input."""
        # get input_ids, position_ids and attention metadatas
        input_ids = context.input_ids
        position_ids = context.position_ids
        attn_metadata = context.attn_metadata

        # process vision embeddings
        vision_embeddings = context.input_embeddings
        vision_embedding_indexing = context.input_embedding_indexing
        if vision_embeddings is not None and len(vision_embeddings) > 0:
            if inputs_embeds is None:
                inputs_embeds = self.get_input_embeddings()(input_ids)
            inputs_embeds[:, vision_embedding_indexing, :] = vision_embeddings.to(inputs_embeds)

        # inputs of forward
        return dict(
            input_ids=input_ids,
            position_ids=position_ids,
            past_key_values=past_key_values,
            attn_metadata=attn_metadata,
            inputs_embeds=inputs_embeds,
        )

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        """Load weights."""
        # modify from vllm
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            ('.qkv_proj', '.q_proj', 'q'),
            ('.qkv_proj', '.k_proj', 'k'),
            ('.qkv_proj', '.v_proj', 'v'),
            ('.gate_up_proj', '.gate_proj', 0),
            ('.gate_up_proj', '.up_proj', 1),
        ]

        params_dict = dict(self.named_parameters())
        for name, loaded_weight in weights:
            if 'rotary_emb.inv_freq' in name:
                continue
            if ('rotary_emb.cos_cached' in name or 'rotary_emb.sin_cached' in name):
                continue
            if self.config.tie_word_embeddings and 'lm_head.weight' in name:
                continue

            for (param_name, weight_name, shard_id) in stacked_params_mapping:
                if weight_name not in name:
                    continue
                name = name.replace(weight_name, param_name)
                param = params_dict[name]
                load_weight(param, loaded_weight, shard_id=shard_id)
                break
            else:
                param = params_dict[name]
                load_weight(param, loaded_weight)
