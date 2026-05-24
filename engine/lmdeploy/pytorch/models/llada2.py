# Copyright (c) 2026 SANDS Lab. All rights reserved.

import os
from typing import Any, Dict, Iterable, List, Optional, Tuple
import math

import torch
import torch.nn.functional as F
from torch import nn
from transformers.configuration_utils import PretrainedConfig

from lmdeploy.pytorch.model_inputs import StepContext, StepContextManager, get_step_ctx_manager
from lmdeploy.pytorch.nn import ApplyRotaryEmb, Attention, RMSNorm, SiluAndMul, build_rotary_embedding_from_config
from lmdeploy.pytorch.nn.linear import (build_down_linear, build_gateup_linear, build_o_proj, build_qkv_proj,
                                        build_rowwise_linear)
from lmdeploy.pytorch.nn.moe import build_fused_moe
from lmdeploy.pytorch.weight_loader.model_weight_loader import load_weight

from .utils.cudagraph import CudaGraphMixin
from lmdeploy.pytorch.models.sdar import record_dllm_processed_counts


def _get_router_dtype(config: PretrainedConfig) -> torch.dtype:
    router_dtype = getattr(config, 'router_dtype', None)
    if isinstance(router_dtype, torch.dtype):
        return router_dtype
    if isinstance(router_dtype, str):
        dtype_str = router_dtype.lower()
        if dtype_str in ('fp32', 'float32'):
            return torch.float32
        if dtype_str in ('bf16', 'bfloat16'):
            return torch.bfloat16
        if dtype_str in ('fp16', 'float16'):
            return torch.float16
    # HF reference LLaDA2 uses fp32 router weights + fp32 routing logits even
    # when the model runs in bf16/fp16. Default to fp32 unless users override
    # `router_dtype` explicitly.
    return torch.float32


def _torch_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Reference RMSNorm used as a slow debug fallback."""
    input_dtype = x.dtype
    x_fp32 = x.to(torch.float32)
    variance = x_fp32.pow(2).mean(dim=-1, keepdim=True)
    x_norm = x_fp32 * torch.rsqrt(variance + eps)
    return weight * x_norm.to(input_dtype)


class LLaDA2MoeAttention(nn.Module):
    """Attention with block diffusion support."""

    def __init__(self,
                 config: PretrainedConfig,
                 layer_idx: int,
                 dtype: torch.dtype = None,
                 device: torch.device = None):
        super().__init__()
        self.layer_idx = layer_idx
        quantization_config = getattr(config, 'quantization_config', None)
        num_heads = config.num_attention_heads
        num_key_value_heads = config.num_key_value_heads or num_heads
        hidden_size = config.hidden_size
        head_dim = getattr(config, 'head_dim', hidden_size // num_heads)
        num_replicate_kv_heads = getattr(config, 'num_replicate_key_value_heads', 1)
        use_qkv_bias = getattr(config, 'use_qkv_bias', getattr(config, 'attention_bias', False))
        use_bias = getattr(config, 'use_bias', getattr(config, 'attention_bias', False))

        self.query_key_value = build_qkv_proj(hidden_size,
                                              num_q_heads=num_heads,
                                              num_kv_heads=num_key_value_heads,
                                              head_size=head_dim,
                                              bias=use_qkv_bias,
                                              quant_config=quantization_config,
                                              dtype=dtype,
                                              device=device,
                                              num_replicate_kv_heads=num_replicate_kv_heads)

        self.apply_rotary_pos_emb = ApplyRotaryEmb()
        dllm_block_length = config.dllm_block_length

        sliding_window = getattr(config, 'sliding_window', None)
        if not (getattr(config, 'use_sliding_window', False) and sliding_window is not None and
                layer_idx >= getattr(config, 'max_window_layers', 0)):
            sliding_window = None

        self.attn_fwd = Attention(
            num_heads,
            head_dim,
            num_kv_heads=num_key_value_heads,
            v_head_size=head_dim,
            sliding_window=sliding_window,
            block_sparse_size=dllm_block_length,
        )

        self.dense = build_o_proj(num_heads * head_dim,
                                  hidden_size,
                                  bias=use_bias,
                                  quant_config=quantization_config,
                                  dtype=dtype,
                                  device=device,
                                  is_tp=True)

        self.use_qk_norm = getattr(config, 'use_qk_norm', True)
        if self.use_qk_norm:
            self.query_layernorm = RMSNorm(head_dim, config.rms_norm_eps, dtype=dtype, device=device)
            self.key_layernorm = RMSNorm(head_dim, config.rms_norm_eps, dtype=dtype, device=device)

        self.num_attention_heads = num_heads
        self.num_key_value_heads = num_key_value_heads
        self.num_key_value_groups = max(1, num_heads // num_key_value_heads)
        self.head_dim = head_dim
        self.scale = head_dim**-0.5
        self.skip_rope = os.getenv('OPTIMUS_SKIP_LLADA2_ROPE', '0').lower() in ('1', 'true', 'yes')
        self.sync_debug = os.getenv('OPTIMUS_LLADA2_SYNC_DEBUG', '0').lower() in ('1', 'true', 'yes')
        self.use_torch_qk_norm = os.getenv('OPTIMUS_LLADA2_USE_TORCH_QK_NORM', '0').lower() in ('1', 'true', 'yes')

    def forward(
        self,
        hidden_states: torch.Tensor,
        rotary_pos_emb: Tuple[torch.FloatTensor, torch.FloatTensor],
        past_key_value: Optional[Tuple[torch.Tensor]] = None,
        attn_metadata: Any = None,
        residual: Optional[torch.Tensor] = None,
    ):
        """Forward attention."""
        updated_residual = residual
        context = self._get_context()

        def _sync_debug(tag: str):
            if self.sync_debug and hidden_states.is_cuda:
                torch.cuda.synchronize(hidden_states.device)

        qkv_states = self.query_key_value(hidden_states)
        qkv_states = qkv_states.flatten(0, -2)
        query_states, key_states, value_states = self.query_key_value.split_qkv(qkv_states)

        if self.use_qk_norm:
            if self.use_torch_qk_norm:
                query_states = _torch_rms_norm(
                    query_states,
                    self.query_layernorm.weight,
                    self.query_layernorm.impl.eps,
                )
                key_states = _torch_rms_norm(
                    key_states,
                    self.key_layernorm.weight,
                    self.key_layernorm.impl.eps,
                )
            else:
                query_states = self.query_layernorm(query_states)
                key_states = self.key_layernorm(key_states)

        if not self.skip_rope:
            cos, sin = rotary_pos_emb
            query_states, key_states = self.apply_rotary_pos_emb(
                query_states,
                key_states,
                cos,
                sin,
            )
            _sync_debug('after_rope')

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
        _sync_debug('after_attention')
        attn_output = attn_output.reshape(*hidden_states.shape[:-1], -1)

        attn_output = self.dense(attn_output)
        _sync_debug('after_o_proj')
        return attn_output, updated_residual

    def _get_context(self) -> Optional[StepContext]:
        mgr = get_step_ctx_manager()
        return mgr.current_context()


class LLaDA2MoeMLP(nn.Module):
    """MLP."""

    def __init__(self,
                 config: PretrainedConfig,
                 intermediate_size: int,
                 dtype: torch.dtype = None,
                 device: torch.device = None):
        super().__init__()
        quantization_config = getattr(config, 'quantization_config', None)
        self.gate_up_proj = build_gateup_linear(
            config.hidden_size,
            [intermediate_size, intermediate_size],
            bias=False,
            dtype=dtype,
            device=device,
            quant_config=quantization_config,
            is_tp=True,
        )
        self.act_fn = SiluAndMul(inplace=True)
        self.down_proj = build_down_linear(
            intermediate_size,
            config.hidden_size,
            bias=False,
            quant_config=quantization_config,
            dtype=dtype,
            device=device,
            is_tp=True,
        )

    def forward(self, x):
        gate_up = self.gate_up_proj(x)
        act = self.act_fn(gate_up)
        return self.down_proj(act)


class LLaDA2MoeGate(nn.Module):
    """LLaDA2 MoE gate."""

    def __init__(self, config: PretrainedConfig, dtype: torch.dtype = None, device: torch.device = None):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.num_experts = config.num_experts
        self.n_group = getattr(config, 'n_group', 1)
        self.topk_group = getattr(config, 'topk_group', self.n_group)
        self.routed_scaling_factor = getattr(config, 'routed_scaling_factor', 1.0)
        self.norm_topk_prob = getattr(config, 'norm_topk_prob', True)
        self.score_function = getattr(config, 'score_function', 'sigmoid')
        router_dtype = _get_router_dtype(config)
        self.weight = nn.Parameter(torch.empty((self.num_experts, config.hidden_size),
                                               dtype=router_dtype,
                                               device=device))
        self.expert_bias = None
        if getattr(config, 'moe_router_enable_expert_bias', False):
            self.expert_bias = nn.Parameter(torch.zeros(self.num_experts, dtype=router_dtype, device=device),
                                            requires_grad=False)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def group_limited_topk(self, scores: torch.Tensor):
        num_tokens, _ = scores.size()
        if self.n_group <= 0 or self.topk_group <= 0 or self.num_experts % self.n_group != 0:
            return torch.topk(scores, k=self.top_k, dim=-1)
        group_size = self.num_experts // self.n_group
        grouped_scores = scores.view(num_tokens, self.n_group, group_size)
        top2 = min(2, group_size)
        group_scores = grouped_scores.topk(top2, dim=-1).values.sum(dim=-1)
        topk_group = min(self.topk_group, self.n_group)
        group_idx = torch.topk(group_scores, k=topk_group, dim=-1, sorted=False).indices
        group_mask = torch.zeros_like(group_scores)
        group_mask.scatter_(1, group_idx, 1)
        score_mask = group_mask.unsqueeze(-1).expand(num_tokens, self.n_group, group_size).reshape(num_tokens, -1)
        masked_scores = scores.masked_fill(~score_mask.bool(), float("-inf"))
        return torch.topk(masked_scores, k=self.top_k, dim=-1)

    def forward(self, hidden_states: torch.Tensor):
        hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
        logits = F.linear(hidden_states.to(self.weight.dtype), self.weight)
        if self.score_function == 'softmax':
            scores = logits.softmax(dim=-1, dtype=torch.float32)
        else:
            scores = torch.sigmoid(logits.float())

        scores_for_routing = scores
        if self.expert_bias is not None:
            scores_for_routing = scores_for_routing + self.expert_bias
        _, topk_idx = self.group_limited_topk(scores_for_routing)

        topk_weight = scores.gather(dim=1, index=topk_idx)
        if self.top_k > 1 and self.norm_topk_prob:
            topk_weight = topk_weight / (topk_weight.sum(dim=-1, keepdim=True) + 1e-20)
        topk_weight = topk_weight * self.routed_scaling_factor
        if not topk_weight.is_contiguous():
            topk_weight = topk_weight.contiguous()
        return topk_weight, topk_idx


class LLaDA2MoeSparseMoeBlock(nn.Module):
    """MoE block with group-limited routing."""

    def __init__(self,
                 config: PretrainedConfig,
                 layer_idx: int,
                 dtype: torch.dtype = None,
                 device: torch.device = None):
        super().__init__()
        self.config = config
        quantization_config = getattr(config, 'quantization_config', None)
        self.hidden_dim = config.hidden_size
        self.ffn_dim = config.moe_intermediate_size or config.intermediate_size
        self.num_experts = config.num_experts
        self.top_k = config.num_experts_per_tok

        self.gate = LLaDA2MoeGate(config, dtype=dtype, device=device)
        self.experts = build_fused_moe(
            self.hidden_dim,
            self.ffn_dim,
            self.num_experts,
            top_k=self.top_k,
            renormalize=False,
            dtype=dtype,
            device=device,
            all_reduce=True,
            quant_config=quantization_config,
            layer_idx=layer_idx,
        )

        self.shared_experts = None
        num_shared_experts = getattr(config, 'num_shared_experts', 0)
        if num_shared_experts:
            shared_dim = self.ffn_dim * num_shared_experts
            self.shared_experts = LLaDA2MoeMLP(config, intermediate_size=shared_dim, dtype=dtype, device=device)

    def forward(self, hidden_states: torch.Tensor):
        batch_size, sequence_length, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_dim)
        topk_weights, topk_ids = self.gate(hidden_states)

        out_states = self.experts(hidden_states, topk_weights, topk_ids)

        if self.shared_experts is not None:
            out_states = out_states + self.shared_experts(hidden_states)

        out_states = out_states.reshape(batch_size, sequence_length, -1)
        return out_states


class LLaDA2MoeDecoderLayer(nn.Module):
    """Decoder layer."""

    def __init__(self,
                 config: PretrainedConfig,
                 layer_idx: int,
                 dtype: torch.dtype = None,
                 device: torch.device = None):
        super().__init__()
        self.layer_idx = layer_idx
        quantization_config = getattr(config, 'quantization_config', None)

        self.attention = LLaDA2MoeAttention(config, layer_idx=layer_idx, dtype=dtype, device=device)

        use_moe = (getattr(config, 'num_experts', 0) > 0 and layer_idx >= getattr(config, 'first_k_dense_replace', 0))
        if use_moe:
            self.mlp = LLaDA2MoeSparseMoeBlock(config, layer_idx=layer_idx, dtype=dtype, device=device)
        else:
            self.mlp = LLaDA2MoeMLP(config, intermediate_size=config.intermediate_size, dtype=dtype, device=device)

        self.input_layernorm = RMSNorm(config.hidden_size,
                                       config.rms_norm_eps,
                                       quant_config=quantization_config,
                                       dtype=dtype,
                                       device=device)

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

        hidden_states, residual = self.attention(
            hidden_states=hidden_states,
            rotary_pos_emb=rotary_pos_emb,
            past_key_value=past_key_value,
            attn_metadata=attn_metadata,
            residual=residual,
        )

        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)

        outputs = (hidden_states, residual)
        return outputs


class LLaDA2MoeModel(nn.Module):
    """LLaDA2 MoE model."""

    def __init__(self,
                 config: PretrainedConfig,
                 dtype: torch.dtype = None,
                 device: torch.device = None):
        super().__init__()
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.word_embeddings = nn.Embedding(config.vocab_size,
                                            config.hidden_size,
                                            self.padding_idx,
                                            dtype=dtype,
                                            device=device)

        self.layers = nn.ModuleList([
            LLaDA2MoeDecoderLayer(config,
                                  layer_idx,
                                  dtype=dtype,
                                  device=device)
            for layer_idx in range(config.num_hidden_layers)
        ])

        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps, dtype=dtype, device=device)
        self.rotary_emb = build_rotary_embedding_from_config(config)

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        attn_metadata: Any = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
    ):
        """Forward."""
        if inputs_embeds is None:
            inputs_embeds = self.word_embeddings(input_ids)

        hidden_states = inputs_embeds

        cos, sin = self.rotary_emb(hidden_states, position_ids)
        cos, sin = cos[0], sin[0]
        rotary_pos_emb = (cos, sin)
        context = get_step_ctx_manager().current_context()
        if context is not None:
            context.rotary_pos_emb = rotary_pos_emb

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

        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states

    def get_input_embeddings(self):
        """Get input embeddings."""
        return self.word_embeddings


class LLaDA2MoeModelLM(nn.Module, CudaGraphMixin):
    """LLaDA2 MoE LM head."""

    packed_modules_mapping = {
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
        if getattr(config, 'num_key_value_heads', 0) in (0, None):
            config.num_key_value_heads = config.num_attention_heads
        if getattr(config, 'head_dim', None) is None:
            config.head_dim = config.hidden_size // config.num_attention_heads
        dllm_cfg = getattr(ctx_mgr.build_ctx, 'dllm_config', None)
        if dllm_cfg is not None:
            config.dllm_block_length = dllm_cfg.block_length
        elif not hasattr(config, 'dllm_block_length'):
            config.dllm_block_length = 1
        self.model = LLaDA2MoeModel(config,
                                    dtype=dtype,
                                    device=device)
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
            self.lm_head.weight = self.model.word_embeddings.weight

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
        input_ids = context.input_ids
        position_ids = context.position_ids
        attn_metadata = context.attn_metadata

        vision_embeddings = context.input_embeddings
        vision_embedding_indexing = context.input_embedding_indexing
        if vision_embeddings is not None and len(vision_embeddings) > 0:
            if inputs_embeds is None:
                inputs_embeds = self.get_input_embeddings()(input_ids)
            inputs_embeds[:, vision_embedding_indexing, :] = vision_embeddings.to(inputs_embeds)

        return dict(
            input_ids=input_ids,
            position_ids=position_ids,
            past_key_values=past_key_values,
            attn_metadata=attn_metadata,
            inputs_embeds=inputs_embeds,
        )

    def _load_weight_experts(self, name: str, loaded_weight: torch.Tensor, params_dict: Dict[str, nn.Parameter],
                             expert_params_mapping: List):
        """Load weight experts."""
        for (param_name, weight_name, expert_id, shard_id) in expert_params_mapping:
            if weight_name not in name:
                continue
            name = name.replace(weight_name, param_name)
            param = params_dict[name]
            load_weight(param, loaded_weight, expert_id=expert_id, shard_id=shard_id)
            break
        else:
            param = params_dict.get(name, None)
            if param is not None:
                load_weight(param, loaded_weight)

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        """Load weights."""
        stacked_params_mapping = [
            ('.gate_up_proj', '.gate_proj', 0),
            ('.gate_up_proj', '.up_proj', 1),
        ]

        num_experts = getattr(self.config, 'num_experts', 0) or 0
        expert_params_mapping = []
        for exp_id in range(num_experts):
            gate_param = ('.experts.gate_up', f'.experts.{exp_id}.gate_proj', exp_id, 'gate')
            up_param = ('.experts.gate_up', f'.experts.{exp_id}.up_proj', exp_id, 'up')
            down_param = ('.experts.down', f'.experts.{exp_id}.down_proj', exp_id, 'down')
            expert_params_mapping += [gate_param, up_param, down_param]

        params_dict = dict(self.named_parameters())
        for name, loaded_weight in weights:
            if 'rotary_emb.inv_freq' in name:
                continue
            if ('rotary_emb.cos_cached' in name or 'rotary_emb.sin_cached' in name):
                continue
            if self.config.tie_word_embeddings and 'lm_head.weight' in name:
                continue

            if '.query_key_value' in name:
                param = params_dict.get(name, None)
                if param is None:
                    continue
                q, k, v = param.weight_spliter(loaded_weight)
                load_weight(param, q, shard_id='q')
                load_weight(param, k, shard_id='k')
                load_weight(param, v, shard_id='v')
                continue

            if '.experts.' in name:
                self._load_weight_experts(name, loaded_weight, params_dict, expert_params_mapping=expert_params_mapping)
                continue

            for (param_name, weight_name, shard_id) in stacked_params_mapping:
                if weight_name not in name:
                    continue
                mapped_name = name.replace(weight_name, param_name)
                param = params_dict.get(mapped_name, None)
                if param is None:
                    break
                load_weight(param, loaded_weight, shard_id=shard_id)
                break
            else:
                param = params_dict.get(name, None)
                if param is None:
                    continue
                load_weight(param, loaded_weight)
