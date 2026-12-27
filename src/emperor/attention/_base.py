from copy import deepcopy
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor

from emperor.attention._config import MultiHeadAttentionConfig
from emperor.attention._ops.batching import BatchDimensionManager
from emperor.attention._ops.bias import KeyValueBias
from emperor.attention._ops.zero_attention import ZeroAttention
from emperor.attention._runtime import MultiHeadAttentionInputs
from emperor.attention._validation import MultiHeadAttentionValidator
from emperor.nn import Module

if TYPE_CHECKING:
    from emperor.attention._ops.masking import Mask
    from emperor.attention._ops.processing import ProcessorBase
    from emperor.attention._ops.projection import ProjectorBase
    from emperor.attention._ops.reshaping import ReshaperBase
    from emperor.config import ModelConfig


class AttentionSettings:
    """The constructor fields needed to validate a projection before allocating modules."""

    def __init__(self, cfg: MultiHeadAttentionConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.num_heads = cast(int, self.cfg.num_heads)
        self.batch_size: int = cast(int, self.cfg.batch_size)
        self.embedding_dim = cast(int, self.cfg.embedding_dim)
        self.target_dtype = cast(torch.dtype, self.cfg.target_dtype)
        self.dropout_probability = cast(float, self.cfg.dropout_probability)
        self.query_key_projection_dim = cast(int, self.cfg.query_key_projection_dim)
        self.value_projection_dim = cast(int, self.cfg.value_projection_dim)
        self.target_sequence_length = cast(int, self.cfg.target_sequence_length)
        self.source_sequence_length = cast(int, self.cfg.source_sequence_length)
        self.zero_attention_flag = cast(bool, self.cfg.zero_attention_flag)
        self.add_key_value_bias_flag = cast(bool, self.cfg.add_key_value_bias_flag)
        self.causal_attention_mask_flag = cast(
            bool, self.cfg.causal_attention_mask_flag
        )
        self.batch_first_flag = self.cfg.batch_first_flag


class MultiHeadAttentionAbstract(AttentionSettings, Module):
    projector: "ProjectorBase"
    processor: "ProcessorBase"
    reshaper: "ReshaperBase"
    masks: "Mask"
    VALIDATOR = MultiHeadAttentionValidator
    RESTORE_QUERY_DTYPE = True
    BIAS_HANDLER = KeyValueBias
    ZERO_ATTENTION_HANDLER = ZeroAttention

    def __init__(
        self,
        cfg: "MultiHeadAttentionConfig | ModelConfig",
        overrides: "MultiHeadAttentionConfig | None" = None,
    ) -> None:
        config = getattr(cfg, "multi_head_attention_model_config", cfg)
        self.VALIDATOR.validate_overrides(config, overrides)
        effective_config = self._override_config(config, overrides)
        super().__init__(cast(MultiHeadAttentionConfig, deepcopy(effective_config)))

        self.VALIDATOR.validate(self)
        self.head_dim = self.embedding_dim // self.num_heads
        self.grouped_projection_roots = self.VALIDATOR.resolve_grouped_projection_roots(
            self.cfg
        )

        self.batch_manager = BatchDimensionManager(self.cfg)
        self.bias = self.BIAS_HANDLER(self.cfg)
        self.zero_attention = self.ZERO_ATTENTION_HANDLER(self.cfg)
        self._build_attention_components()
        self.to(dtype=self.target_dtype)

    def expand_attention_batch_capacity(self, multiplier: int) -> None:
        self.VALIDATOR.validate_dimensions(multiplier=multiplier)
        self.batch_size *= multiplier

    def _build_attention_components(self) -> None:
        raise NotImplementedError(
            "_build_attention_components must be implemented by subclass."
        )

    def forward(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        k_padding_mask: Tensor | None = None,
        attention_mask: Tensor | None = None,
        static_k: Tensor | None = None,
        static_v: Tensor | None = None,
        *,
        query_padding_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None, Tensor | None]:
        """Cross-attention may exclude padded target rows from projection and routing statistics."""
        attention_inputs = MultiHeadAttentionInputs(
            query=q,
            key=k,
            value=v,
            key_padding_mask=k_padding_mask,
            attention_mask=attention_mask,
            static_key=static_k,
            static_value=static_v,
            query_padding_mask=query_padding_mask,
        )
        return self._run_attention(attention_inputs)

    def validate_attention_masks(
        self,
        query: Tensor,
        source: Tensor,
        key_padding_mask: Tensor | None,
        attention_mask: Tensor | None,
        *,
        query_padding_mask: Tensor | None = None,
        query_attention_mask: Tensor | None = None,
    ) -> None:
        self.VALIDATOR.validate_attention_masks(
            self,
            MultiHeadAttentionInputs(
                query=query,
                key=source,
                value=source,
                key_padding_mask=key_padding_mask,
                attention_mask=attention_mask,
                query_padding_mask=query_padding_mask,
                query_attention_mask=query_attention_mask,
            ),
        )

    def resolve_input_layout(
        self, attention_inputs: MultiHeadAttentionInputs
    ) -> MultiHeadAttentionInputs:
        self.VALIDATOR.validate_forward_inputs(self, attention_inputs)
        attention_inputs = self.batch_manager.convert_inputs_to_internal_layout(
            attention_inputs
        )
        self.VALIDATOR.validate_runtime_tensors(self, attention_inputs)
        self.VALIDATOR.validate_static_key_value_inputs(self, attention_inputs)
        self.VALIDATOR.validate_runtime_layout(self, attention_inputs)
        return attention_inputs

    def _run_attention(
        self,
        attention_inputs: MultiHeadAttentionInputs,
    ) -> tuple[Tensor, Tensor | None, Tensor | None]:
        query_dtype = attention_inputs.query.dtype
        attention_inputs = self.resolve_input_layout(attention_inputs)
        prepared_inputs, memory_mask = self.masks.prepare_masks(attention_inputs)
        self.VALIDATOR.validate_projection_inputs(
            self, attention_inputs, token_mask=prepared_inputs.attention_mask
        )
        # Decide which chunks can be read before reducing their members.
        # The projector still needs token-only padding for routing and losses.
        memory_masks = self.masks.extend_source_memory_masks(
            prepared_inputs, memory_mask
        )
        attention_inputs = self.projector.compute_qkv_projections(
            prepared_inputs,
            memory_masks=memory_masks if self.cfg.source_memory_flag else None,
        )
        attention_inputs = self.reshaper.reshape_qkv_for_attention(attention_inputs)
        attention_inputs = self.bias.add_kv_learnable_bias_vectors(attention_inputs)
        attention_inputs = self.zero_attention.add_zero_attention(attention_inputs)
        attention_inputs = self.masks.merge_padding_and_attention_mask(attention_inputs)
        attention_output, attention_weights = self.processor.compute_attention(
            attention_inputs
        )
        attention_output = self.batch_manager.restore_output_layout(
            attention_output, attention_inputs
        )
        auxiliary_loss = attention_inputs.projection_state.auxiliary_loss
        if self.RESTORE_QUERY_DTYPE:
            attention_output = attention_output.to(dtype=query_dtype)
        return attention_output, attention_weights, auxiliary_loss
