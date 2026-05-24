# Copyright (c) OpenMMLab. All rights reserved.
from typing import TYPE_CHECKING

from lmdeploy.pytorch.config import ModelConfig
from lmdeploy.pytorch.strategies.base.sequence import SequenceStrategy

if TYPE_CHECKING:
    from lmdeploy.pytorch.strategies.base.cudagraph import CudagraphStrategy
    from lmdeploy.pytorch.strategies.base.model_inputs import ModelInputsStrategy
    from lmdeploy.pytorch.strategies.base.sampling import SamplingStrategy
    from lmdeploy.pytorch.strategies.base.model_agent import ModelAgentStrategy
    from lmdeploy.pytorch.strategies.base.engine import EngineStrategy
    from lmdeploy.pytorch.config import CacheConfig, SchedulerConfig
    from lmdeploy.pytorch.config import MiscConfig

from ..base import StrategyFactoryBase


class ARStrategyFactory(StrategyFactoryBase):

    def __init__(self, model_config: ModelConfig, misc_config: 'MiscConfig' = None):
        """config."""
        self.model_config = model_config
        dllm_cfg = getattr(misc_config, 'dllm_config', None) if misc_config is not None else None
        self.enable_delayed_cache = bool(dllm_cfg and getattr(dllm_cfg, 'enable_delayed_cache', False))
        self.dllm_block_length = getattr(dllm_cfg, 'block_length', 1) if dllm_cfg is not None else 1

    def build_cudagraph_strategy(self) -> 'CudagraphStrategy':
        """Build cudagraph strategy."""
        from .cudagraph import ARCudagraphStrategy
        return ARCudagraphStrategy()

    def build_sampling_strategy(self) -> 'SamplingStrategy':
        """Build sampling strategy."""
        from .sampling import ARSamplingStrategy
        pad_token_id = self.model_config.bos_token_id
        pad_token_id = 0 if pad_token_id is None else pad_token_id
        return ARSamplingStrategy(pad_token_id)

    def build_model_inputs_strategy(self) -> 'ModelInputsStrategy':
        """Build model inputs strategy."""
        from .model_inputs import ARModelInputsStrategy
        return ARModelInputsStrategy(block_size=self.dllm_block_length,
                                     enable_delayed_cache=self.enable_delayed_cache,
                                     num_attention_heads=self.model_config.num_attention_heads,
                                     num_key_value_heads=self.model_config.num_key_value_heads)

    def build_model_agent_strategy(self) -> 'ModelAgentStrategy':
        """Build model agent strategy."""
        from .model_agent import ARModelAgentStrategy
        return ARModelAgentStrategy()

    def build_engine_strategy(self, cache_config: 'CacheConfig',
                              scheduler_config: 'SchedulerConfig') -> 'EngineStrategy':
        """Build engine strategy."""
        from .engine import AREngineStrategy
        return AREngineStrategy(cache_config=cache_config, scheduler_config=scheduler_config)

    def build_sequence_strategy(self) -> SequenceStrategy:
        from .sequence import ARSequenceStrategy
        return ARSequenceStrategy()
