# Copyright (c) OpenMMLab. All rights reserved.

from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn
from transformers.configuration_utils import PretrainedConfig

import lmdeploy.pytorch.distributed as dist
from lmdeploy.pytorch.distributed import get_dist_manager, get_ep_world_rank
from lmdeploy.pytorch.model_inputs import StepContext, StepContextManager
from lmdeploy.pytorch.nn import ApplyRotaryEmb, Attention, RMSNorm, SiluAndMul, build_rotary_embedding_from_config
from lmdeploy.pytorch.nn.eplb import EPLBManager
from lmdeploy.pytorch.nn.linear import build_merged_colwise_linear, build_qkv_proj, build_rowwise_linear
from lmdeploy.pytorch.nn.moe import build_fused_moe
from lmdeploy.pytorch.weight_loader.model_weight_loader import load_weight

from .patch import get_build_model_context
from .utils.cudagraph import CudaGraphMixin


class BailingMoeV2Attention(nn.Module):
    """Multi-headed attention from the HF BailingMoeV2 implementation."""

    def __init__(self, config: PretrainedConfig, dtype: torch.dtype = None, device: torch.device = None):
        super().__init__()
        self.config = config
        quantization_config = getattr(config, 'quantization_config', None)
        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.hidden_size = config.hidden_size
        self.head_dim = getattr(config, 'head_dim', self.hidden_size // self.num_heads)
        partial_rotary_factor = getattr(config, 'partial_rotary_factor', 1.0)
        self.rope_dim = int(self.head_dim * partial_rotary_factor)
        self.use_qk_norm = getattr(config, 'use_qk_norm', False)
        num_replicate_kv_heads = getattr(config, 'num_replicate_key_value_heads', 1)

        self.query_key_value = build_qkv_proj(
            self.hidden_size,
            num_q_heads=self.num_heads,
            num_kv_heads=self.num_key_value_heads,
            head_size=self.head_dim,
            bias=getattr(config, 'use_qkv_bias', False),
            quant_config=quantization_config,
            num_replicate_kv_heads=num_replicate_kv_heads,
            dtype=dtype,
            device=device,
        )
        self.apply_rotary_pos_emb = ApplyRotaryEmb()
        self.attn_fwd = Attention(
            self.num_heads,
            self.head_dim,
            num_kv_heads=self.num_key_value_heads,
            v_head_size=self.head_dim,
            sliding_window=getattr(config, 'sliding_window', None),
        )
        self.dense = build_rowwise_linear(self.num_heads * self.head_dim,
                                          self.hidden_size,
                                          bias=getattr(config, 'use_bias', False),
                                          quant_config=quantization_config,
                                          dtype=dtype,
                                          device=device,
                                          is_tp=True)
        if self.use_qk_norm:
            self.query_layernorm = RMSNorm(self.head_dim,
                                           config.rms_norm_eps,
                                           quant_config=quantization_config,
                                           dtype=dtype,
                                           device=device)
            self.key_layernorm = RMSNorm(self.head_dim,
                                         config.rms_norm_eps,
                                         quant_config=quantization_config,
                                         dtype=dtype,
                                         device=device)

    def forward(
        self,
        hidden_states: torch.Tensor,
        rotary_pos_emb: Tuple[torch.FloatTensor, torch.FloatTensor],
        past_key_value: Optional[Tuple[torch.Tensor]] = None,
        attn_metadata: Any = None,
    ):
        """Attention forward."""
        qkv_states = self.query_key_value(hidden_states)
        qkv_states = qkv_states.flatten(0, -2)
        query_states, key_states, value_states = self.query_key_value.split_qkv(qkv_states)

        if self.use_qk_norm:
            query_states = self.query_layernorm(query_states)
            key_states = self.key_layernorm(key_states)

        cos, sin = rotary_pos_emb
        if self.rope_dim < query_states.size(-1):
            q_rot, q_pass = query_states[..., :self.rope_dim], query_states[..., self.rope_dim:]
            k_rot, k_pass = key_states[..., :self.rope_dim], key_states[..., self.rope_dim:]
            q_rot, k_rot = self.apply_rotary_pos_emb(q_rot, k_rot, cos, sin, inplace=True)
            query_states = torch.cat((q_rot, q_pass), dim=-1)
            key_states = torch.cat((k_rot, k_pass), dim=-1)
        else:
            query_states, key_states = self.apply_rotary_pos_emb(query_states, key_states, cos, sin, inplace=True)

        attn_output = self.attn_fwd(
            query_states,
            key_states,
            value_states,
            past_key_value[0],
            past_key_value[1],
            attn_metadata,
            k_scales_zeros=None if len(past_key_value) == 2 else past_key_value[2],
            v_scales_zeros=None if len(past_key_value) == 2 else past_key_value[3],
            inplace=True,
        )
        attn_output = attn_output.reshape(*hidden_states.shape[:-1], -1)
        return self.dense(attn_output)


class BailingMoeV2MLP(nn.Module):
    """Dense MLP used by BailingMoeV2."""

    def __init__(self,
                 config: PretrainedConfig,
                 intermediate_size: int,
                 dtype: torch.dtype = None,
                 device: torch.device = None,
                 is_tp: bool = True,
                 all_reduce: bool = True):
        super().__init__()
        quantization_config = getattr(config, 'quantization_config', None)
        self.gate_up_proj = build_merged_colwise_linear(
            config.hidden_size,
            [intermediate_size, intermediate_size],
            bias=False,
            dtype=dtype,
            device=device,
            quant_config=quantization_config,
            is_tp=is_tp,
            layer_type='mlp',
        )
        self.act_fn = SiluAndMul(inplace=True)
        self.down_proj = build_rowwise_linear(intermediate_size,
                                              config.hidden_size,
                                              bias=False,
                                              quant_config=quantization_config,
                                              dtype=dtype,
                                              device=device,
                                              is_tp=is_tp,
                                              all_reduce=all_reduce,
                                              layer_type='mlp')

    def forward(self, x: torch.Tensor):
        """MLP forward."""
        return self.down_proj(self.act_fn(self.gate_up_proj(x)))


class BailingMoeV2Gate(nn.Module):
    """Grouped sigmoid gate used by Ling/Bailing MoE."""

    def __init__(self, config: PretrainedConfig, info=None, dtype: torch.dtype = None, device: torch.device = None):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.num_experts = config.num_experts
        self.n_group = config.n_group
        self.topk_group = config.topk_group
        self.routed_scaling_factor = config.routed_scaling_factor
        self.weight = nn.Parameter(torch.empty((self.num_experts, config.hidden_size), dtype=torch.float32, device=device))
        self.expert_bias = nn.Parameter(torch.zeros((self.num_experts, ), dtype=torch.float32, device=device),
                                        requires_grad=False)
        self.eplb_dispatch_info = info

    def group_limited_topk(self, scores: torch.Tensor):
        """Match HF group-limited top-k routing before renormalization."""
        num_tokens = scores.size(0)
        group_scores = scores.view(num_tokens, self.n_group, -1).topk(2, dim=-1)[0].sum(dim=-1)
        group_idx = torch.topk(group_scores, k=self.topk_group, dim=-1, sorted=False)[1]
        group_mask = torch.zeros_like(group_scores)
        group_mask.scatter_(1, group_idx, 1)
        score_mask = group_mask.unsqueeze(-1).expand(num_tokens, self.n_group, self.num_experts // self.n_group)
        score_mask = score_mask.reshape(num_tokens, -1)
        masked_scores = scores.masked_fill(~score_mask.bool(), float('-inf'))
        return torch.topk(masked_scores, k=self.top_k, dim=-1, sorted=False)

    def forward(self, hidden_states: torch.Tensor):
        """Return routing weights and expert ids.

        HF returns `(topk_idx, topk_weight, router_logits)`, while LMDeploy's fused MoE
        path consumes `(topk_weight, topk_idx)`, so we keep the values but reorder them.
        """
        router_logits = F.linear(hidden_states.to(torch.float32), self.weight)
        scores = torch.sigmoid(router_logits)
        scores_for_routing = scores + self.expert_bias
        _, topk_idx = self.group_limited_topk(scores_for_routing)
        topk_weight = torch.gather(scores, dim=1, index=topk_idx)
        if self.top_k > 1:
            topk_weight = topk_weight / (topk_weight.sum(dim=-1, keepdim=True) + 1e-20)
        topk_weight = topk_weight * self.routed_scaling_factor
        if self.eplb_dispatch_info is not None:
            topk_idx = EPLBManager.topk_ids_logical_to_physical(topk_idx, self.eplb_dispatch_info)
        return topk_weight, topk_idx


class BailingMoeV2SparseMoeBlock(nn.Module):
    """A mixed expert module containing shared experts."""

    def __init__(self,
                 config: PretrainedConfig,
                 layer_idx: int,
                 dtype: torch.dtype = None,
                 device: torch.device = None):
        super().__init__()
        quantization_config = getattr(config, 'quantization_config', None)
        self.layer_idx = layer_idx
        self.hidden_dim = config.hidden_size
        self.ffn_dim = config.moe_intermediate_size
        self.num_experts = config.num_experts
        self.top_k = config.num_experts_per_tok

        dist_ctx = get_dist_manager().current_context()
        dist_config = dist_ctx.dist_config
        dp = dist_config.dp
        world_size = dist_config.world_size
        moe_all_reduce = dp > 1 and dist_config.tp > 1
        if dist_config.enable_eplb:
            eplb_dispatch_info = EPLBManager.get_dispatch_info(ep_rank=dist_ctx.ep_rank, layer_idx=layer_idx)
            self.num_experts = EPLBManager.num_physical_experts()
            self.gate = BailingMoeV2Gate(config, info=eplb_dispatch_info, dtype=dtype, device=device)
        else:
            self.gate = BailingMoeV2Gate(config, info=None, dtype=dtype, device=device)

        self.experts = build_fused_moe(
            self.hidden_dim,
            self.ffn_dim,
            self.num_experts,
            top_k=self.top_k,
            renormalize=False,
            dtype=dtype,
            device=device,
            all_reduce=moe_all_reduce,
            quant_config=quantization_config,
            layer_idx=layer_idx,
        )

        self.shared_experts = None
        if getattr(config, 'num_shared_experts', None):
            shared_intermediate = config.moe_intermediate_size * config.num_shared_experts
            if dp == 1:
                shared_is_tp = True
                shared_all_reduce = False
            else:
                shared_is_tp = False
                shared_all_reduce = False
            self.shared_experts = BailingMoeV2MLP(config,
                                                  intermediate_size=shared_intermediate,
                                                  dtype=dtype,
                                                  device=device,
                                                  is_tp=shared_is_tp,
                                                  all_reduce=shared_all_reduce)

        self._all_reduce = dp == 1 and world_size > 1

    def forward(self, hidden_states: torch.Tensor, all_routed_experts: torch.Tensor = None):
        """MoE forward."""
        identity = hidden_states
        batch_size, sequence_length, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_dim)
        topk_weights, topk_ids = self.gate(hidden_states)
        if all_routed_experts is not None:
            all_routed_experts[:, self.layer_idx, :] = topk_ids

        out_states = self.experts(hidden_states, topk_weights, topk_ids)
        out_states = out_states.reshape(batch_size, sequence_length, -1)
        if self.shared_experts is not None:
            out_states += self.shared_experts(identity)

        if self._all_reduce:
            dist.all_reduce(out_states)
        return out_states


class BailingMoeV2DecoderLayer(nn.Module):
    """Decoder layer."""

    def __init__(self,
                 config: PretrainedConfig,
                 layer_idx: int,
                 dtype: torch.dtype = None,
                 device: torch.device = None):
        super().__init__()
        quantization_config = getattr(config, 'quantization_config', None)
        self.self_attn = BailingMoeV2Attention(config, dtype=dtype, device=device)

        # Keep the HF rule: the first `first_k_dense_replace` layers stay dense.
        if getattr(config, 'num_experts', None) is not None and layer_idx >= getattr(config, 'first_k_dense_replace', 0):
            self.mlp = BailingMoeV2SparseMoeBlock(config, layer_idx=layer_idx, dtype=dtype, device=device)
        else:
            self.mlp = BailingMoeV2MLP(config,
                                       intermediate_size=config.intermediate_size,
                                       dtype=dtype,
                                       device=device)

        self.input_layernorm = RMSNorm(config.hidden_size,
                                       config.rms_norm_eps,
                                       quant_config=quantization_config,
                                       dtype=dtype,
                                       device=device)
        self.post_attention_layernorm = RMSNorm(config.hidden_size,
                                                config.rms_norm_eps,
                                                dtype=dtype,
                                                device=device)

    def forward(
        self,
        hidden_states: torch.Tensor,
        rotary_pos_emb: Tuple[torch.FloatTensor, torch.FloatTensor],
        past_key_value: Optional[List[torch.FloatTensor]],
        residual: Optional[torch.Tensor] = None,
        attn_metadata: Any = None,
        all_routed_experts: torch.Tensor = None,
    ):
        """Decoder forward."""
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)

        hidden_states = self.self_attn(hidden_states=hidden_states,
                                       rotary_pos_emb=rotary_pos_emb,
                                       past_key_value=past_key_value,
                                       attn_metadata=attn_metadata)

        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        if isinstance(self.mlp, BailingMoeV2SparseMoeBlock):
            hidden_states = self.mlp(hidden_states, all_routed_experts=all_routed_experts)
        else:
            hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


class BailingMoeV2Model(nn.Module):
    """Backbone model."""

    def __init__(self, config: PretrainedConfig, dtype: torch.dtype = None, device: torch.device = None):
        super().__init__()
        self.padding_idx = config.pad_token_id
        self.word_embeddings = nn.Embedding(config.vocab_size,
                                            config.hidden_size,
                                            self.padding_idx,
                                            dtype=dtype,
                                            device=device)

        if get_dist_manager().current_context().dist_config.enable_eplb:
            ep_size, _ = get_ep_world_rank()
            EPLBManager.init_global_eplb_metadata(ep_size=ep_size,
                                                  num_routed_experts=config.num_experts,
                                                  num_hidden_layers=config.num_hidden_layers)

        self.layers = nn.ModuleList([
            BailingMoeV2DecoderLayer(config, layer_idx, dtype=dtype, device=device)
            for layer_idx in range(config.num_hidden_layers)
        ])
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps, dtype=dtype, device=device)
        self.rotary_emb = build_rotary_embedding_from_config(config, device=device)

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        attn_metadata: Any = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        all_routed_experts: torch.Tensor = None,
    ):
        """Backbone forward."""
        if inputs_embeds is None:
            inputs_embeds = self.word_embeddings(input_ids)

        hidden_states = inputs_embeds
        cos, sin = self.rotary_emb(hidden_states, position_ids)
        cos, sin = cos[0], sin[0]
        rotary_pos_emb = (cos, sin)

        residual = None
        for idx, decoder_layer in enumerate(self.layers):
            past_key_value = past_key_values[idx]
            hidden_states, residual = decoder_layer(hidden_states,
                                                    rotary_pos_emb=rotary_pos_emb,
                                                    past_key_value=past_key_value,
                                                    residual=residual,
                                                    attn_metadata=attn_metadata,
                                                    all_routed_experts=all_routed_experts)

        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states

    def get_input_embeddings(self):
        """Get input embeddings."""
        return self.word_embeddings


class BailingMoeV2ForCausalLM(nn.Module, CudaGraphMixin):
    """LMDeploy rewrite for `BailingMoeV2ForCausalLM`."""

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
        self.model = BailingMoeV2Model(config, dtype=dtype, device=device)
        self.lm_head = build_rowwise_linear(config.hidden_size,
                                            config.vocab_size,
                                            bias=False,
                                            dtype=dtype,
                                            device=device)
        bm_ctx = get_build_model_context()
        self.enable_return_routed_experts = bm_ctx.enable_return_routed_experts

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        past_key_values: List[List[torch.Tensor]],
        attn_metadata: Any = None,
        inputs_embeds: torch.Tensor = None,
        **kwargs,
    ):
        """Forward hidden states, optionally returning routed experts."""
        all_routed_experts = None
        if self.enable_return_routed_experts:
            if inputs_embeds is not None:
                num_tokens = inputs_embeds.size(1)
            else:
                num_tokens = input_ids.size(1)
            all_routed_experts = position_ids.new_empty(
                (num_tokens, self.config.num_hidden_layers, self.config.num_experts_per_tok), dtype=torch.uint16)

        hidden_states = self.model(input_ids=input_ids,
                                   position_ids=position_ids,
                                   past_key_values=past_key_values,
                                   attn_metadata=attn_metadata,
                                   inputs_embeds=inputs_embeds,
                                   all_routed_experts=all_routed_experts)
        if all_routed_experts is None:
            return hidden_states
        return dict(hidden_states=hidden_states, all_routed_experts=all_routed_experts)

    def get_logits(self, hidden_states: torch.Tensor):
        """Compute logits."""
        return self.lm_head(hidden_states)

    def get_input_embeddings(self):
        """Get input embeddings."""
        return self.model.get_input_embeddings()

    def prepare_inputs_for_generation(
        self,
        past_key_values: List[List[torch.Tensor]],
        inputs_embeds: Optional[torch.Tensor] = None,
        context: StepContext = None,
    ):
        """Prepare generation inputs."""
        input_ids = context.input_ids
        position_ids = context.position_ids
        attn_metadata = context.attn_metadata

        vision_embeddings = context.input_embeddings
        vision_embedding_indexing = context.input_embedding_indexing
        if vision_embeddings is not None and len(vision_embeddings) > 0:
            if inputs_embeds is None:
                inputs_embeds = self.get_input_embeddings()(input_ids)
            inputs_embeds[:, vision_embedding_indexing, :] = vision_embeddings.to(inputs_embeds)

        return dict(input_ids=input_ids,
                    position_ids=position_ids,
                    past_key_values=past_key_values,
                    attn_metadata=attn_metadata,
                    inputs_embeds=inputs_embeds)

    def _load_weight_experts(self, name: str, loaded_weight: torch.Tensor, params_dict: Dict[str, nn.Parameter],
                             expert_params_mapping: List):
        """Load MoE expert weights."""
        for (param_name, weight_name, expert_id, shard_id) in expert_params_mapping:
            if weight_name not in name:
                continue
            mapped_name = name.replace(weight_name, param_name)
            load_weight(params_dict[mapped_name], loaded_weight, expert_id=expert_id, shard_id=shard_id)
            return
        load_weight(params_dict[name], loaded_weight)

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        """Load Hugging Face checkpoint weights."""
        stacked_params_mapping = [
            ('.gate_up_proj', '.gate_proj', 0),
            ('.gate_up_proj', '.up_proj', 1),
        ]

        expert_params_mapping = []
        for exp_id in range(self.config.num_experts):
            expert_params_mapping.extend([
                ('.experts.gate_up', f'.experts.{exp_id}.gate_proj', exp_id, 'gate'),
                ('.experts.gate_up', f'.experts.{exp_id}.up_proj', exp_id, 'up'),
                ('.experts.down', f'.experts.{exp_id}.down_proj', exp_id, 'down'),
            ])

        params_dict = dict(self.named_parameters())
        for name, loaded_weight in weights:
            if 'rotary_emb.inv_freq' in name:
                continue
            if 'rotary_emb.cos_cached' in name or 'rotary_emb.sin_cached' in name:
                continue
            if self.config.tie_word_embeddings and name == 'lm_head.weight':
                continue
            name = name.replace('.attention.', '.self_attn.')

            if name.endswith('.self_attn.query_key_value.weight'):
                param = params_dict[name]
                q_size = self.config.num_attention_heads * self.config.head_dim
                kv_size = self.config.num_key_value_heads * self.config.head_dim
                q_weight, k_weight, v_weight = loaded_weight.split((q_size, kv_size, kv_size), dim=0)
                load_weight(param, q_weight, shard_id='q')
                load_weight(param, k_weight, shard_id='k')
                load_weight(param, v_weight, shard_id='v')
                continue

            if '.experts.' in name:
                self._load_weight_experts(name, loaded_weight, params_dict, expert_params_mapping=expert_params_mapping)
                continue

            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                mapped_name = name.replace(weight_name, param_name)
                load_weight(params_dict[mapped_name], loaded_weight, shard_id=shard_id)
                break
            else:
                load_weight(params_dict[name], loaded_weight)
