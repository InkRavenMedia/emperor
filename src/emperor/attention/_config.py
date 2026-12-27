from dataclasses import KW_ONLY, dataclass, replace
from typing import TYPE_CHECKING, cast

from emperor.attention._variants.mixture.config_validation import (
    MixtureAttentionConfigValidator,
)
from emperor.config import BaseOptions, ConfigBase, optional_field

if TYPE_CHECKING:
    from torch import dtype as DType

    from emperor.attention._memory.config import AttentionSourceMemoryConfig
    from emperor.embedding.relative import RelativePositionalEmbeddingConfig
    from emperor.experts import (
        MixtureOfExpertsModelConfig,
        SoftMixtureOfExpertsConfig,
        SparseTopKMixtureOfExpertsConfig,
    )
    from emperor.layers import LayerStackConfig, RecurrentCompositionConfig
    from emperor.linears import LinearLayerConfig
    from emperor.memory import DynamicMemoryConfig

    ProjectionModelConfig = (
        LayerStackConfig
        | RecurrentCompositionConfig
        | LinearLayerConfig
        | MixtureOfExpertsModelConfig
    )


@dataclass
class MultiHeadAttentionConfig(ConfigBase):
    batch_size: int | None = optional_field(
        "Maximum runtime batch size accepted by this attention layer."
    )
    num_heads: int | None = optional_field(
        "Number of attention heads to use for multi-head attention."
    )
    embedding_dim: int | None = optional_field(
        "Dimension of the input embedding vector (input feature size)."
    )
    query_key_projection_dim: int | None = optional_field(
        "Dimension of the query and key projected vectors "
        "(defaults to embedding_dim if 0)."
    )
    value_projection_dim: int | None = optional_field(
        "Dimension of the value projected vectors (defaults to embedding_dim if 0)."
    )
    target_sequence_length: int | None = optional_field(
        "Maximum runtime target/query sequence length."
    )
    source_sequence_length: int | None = optional_field(
        "Maximum runtime selected key/value source sequence length."
    )
    target_dtype: "DType | None" = optional_field(
        "Data type for the attention outputs (e.g. torch.float32)."
    )
    dropout_probability: float | None = optional_field(
        "Dropout probability applied to attention weights (prevents overfitting)."
    )
    zero_attention_flag: bool | None = optional_field(
        "If True, add zero vectors to attention keys/values to allow explicit "
        "non-attending positions."
    )
    causal_attention_mask_flag: bool | None = optional_field(
        "If True, compose a causal mask with any supplied attention mask so "
        "future positions remain inaccessible."
    )
    add_key_value_bias_flag: bool | None = optional_field(
        "If True, add learnable bias vectors to the key and value projections."
    )
    batch_first_flag: bool | None = optional_field(
        "Explicit input layout for batched tensors. True selects [batch, sequence, "
        "embedding], False selects [sequence, batch, embedding], and None requires "
        "an enclosing recurrent layout for batched inputs."
    )
    projection_model_config: "LayerStackConfig | RecurrentCompositionConfig | None" = (
        optional_field(
            "Projection-model configuration used to build the query/key/value/output "
            "projections."
        )
    )
    relative_positional_embedding_config: "RelativePositionalEmbeddingConfig | None" = (
        optional_field("Configuration for the relative positional embedding module.")
    )
    source_memory_flag: bool | None = optional_field(
        "Enable temporary chunk-generated memory sources appended to keys and values. "
        "Requires source_memory_config with chunk_size grouping."
    )
    source_memory_config: "AttentionSourceMemoryConfig | None" = optional_field(
        "Memory generator and chunk grouping configuration; required when source_memory_flag is enabled."
    )

    _: KW_ONLY
    query_model_config: "ProjectionModelConfig | None" = optional_field(
        "Independent query model template. Falls back to projection_model_config."
    )
    key_model_config: "ProjectionModelConfig | None" = optional_field(
        "Independent key model template. Falls back to projection_model_config."
    )
    value_model_config: "ProjectionModelConfig | None" = optional_field(
        "Independent value model template. Falls back to projection_model_config."
    )
    output_model_config: "ProjectionModelConfig | None" = optional_field(
        "Independent output model template. Falls back to projection_model_config."
    )

    def projection_shapes(self) -> dict[str, tuple[int, int]]:
        """Active learned roles and their parent-owned (input, output) widths."""
        width = cast(int, self.embedding_dim)
        query = self.query_key_projection_dim or width
        value = self.value_projection_dim or width
        return {
            "query": (width, query),
            "key": (width, query),
            "value": (width, value),
            "output": (value, width),
        }

    def projection_field(self, role: str) -> str:
        name = f"{role}_model_config"
        return (
            name if getattr(self, name, None) is not None else "projection_model_config"
        )

    def projection_template(self, role: str) -> "ProjectionModelConfig | None":
        return getattr(self, self.projection_field(role))

    def projection_roots(self) -> dict[str, object]:
        return {
            self.projection_field(role): self.projection_template(role)
            for role in self.projection_shapes()
        }


class AttentionNormalizerOptions(BaseOptions):
    SOFTMAX = 0
    SPARSEMAX = 1
    ENTMAX = 2


class SelfAttentionProjectionStrategy(BaseOptions):
    FUSED = 0
    SEPARATE = 1
    FUSED_KEY_VALUE = 2


@dataclass
class SelfAttentionConfig(MultiHeadAttentionConfig):
    average_attention_weights_flag: bool | None = optional_field(
        "If True, average the returned attention weights across heads."
    )
    return_attention_weights_flag: bool | None = optional_field(
        "If True, return the attention weights alongside the attention output."
    )
    projection_strategy: SelfAttentionProjectionStrategy | None = optional_field(
        "Whether Q/K/V use one fused model, a Q model plus a fused K/V model, "
        "or three separate models."
    )
    rotary_base: float | None = optional_field(
        "Optional RoPE frequency base for full-sequence self-attention; no KV cache offsets."
    )

    _: KW_ONLY
    window_radius: int | None = optional_field(
        "Inclusive token radius for dense local self-attention. Zero attends to the current token."
    )
    global_positions: tuple[int, ...] | None = optional_field(
        "Distinct zero-based positions visible to and from every window, subject to all exclusions."
    )
    normalizer: AttentionNormalizerOptions | None = optional_field(
        "Normalize each visible score row with softmax (default), sparsemax or entmax."
    )
    entmax_alpha: float | None = optional_field(
        "Entmax exponent parameter in [1, 2]. The default 1.5 has a closed-form threshold."
    )

    def projection_shapes(self) -> dict[str, tuple[int, int]]:
        width = cast(int, self.embedding_dim)
        if self.projection_strategy == SelfAttentionProjectionStrategy.FUSED:
            return {"qkv": (width, 3 * width), "output": (width, width)}
        if self.projection_strategy == SelfAttentionProjectionStrategy.FUSED_KEY_VALUE:
            return {
                "query": (width, width),
                "key_value": (width, 2 * width),
                "output": (width, width),
            }
        return super().projection_shapes()

    def _registry_owner(self) -> type:
        from emperor.attention._variants.self_attention.layer import SelfAttention

        return SelfAttention


@dataclass
class IndependentAttentionConfig(MultiHeadAttentionConfig):
    def _registry_owner(self) -> type:
        from emperor.attention._variants.independent.layer import IndependentAttention

        return IndependentAttention


class MixtureAttentionConfig(MultiHeadAttentionConfig):
    VALIDATOR = MixtureAttentionConfigValidator

    def projection_shapes(self) -> dict[str, tuple[int, int]]:
        if self.kv_has_expert_axis:
            return {}
        shapes = super().projection_shapes()
        return {"key": shapes["key"], "value": shapes["value"]}

    @property
    def expert_branch_count(self) -> int:
        raise NotImplementedError

    @property
    def kv_has_expert_axis(self) -> bool:
        return False


@dataclass
class SparseTopKAttentionConfig(MixtureAttentionConfig):
    experts_config: "SparseTopKMixtureOfExpertsConfig | None" = optional_field(
        "Indexed query and output projections. Causal attention requires capacity_factor=0."
    )
    use_kv_expert_models_flag: bool | None = optional_field(
        "Route keys and values through the selected experts. Omission uses shared projections."
    )

    @property
    def expert_branch_count(self) -> int:
        experts = self.experts_config
        self.VALIDATOR.validate_expert_config(experts, "Sparse")
        return cast(
            int, cast("SparseTopKMixtureOfExpertsConfig", experts).routing_width
        )

    @property
    def kv_has_expert_axis(self) -> bool:
        return self.use_kv_expert_models_flag is True

    @staticmethod
    def projection_experts_config(
        template: "SparseTopKMixtureOfExpertsConfig",
    ) -> "SparseTopKMixtureOfExpertsConfig":
        from emperor.experts import RoutingInitializationMode

        return replace(
            template,
            routing_initialization_mode=RoutingInitializationMode.DISABLED,
            sampler_config=None,
            weighted_parameters_flag=False,
            compute_expert_mixture_flag=False,
        )

    @staticmethod
    def reduction_experts_config(
        template: "SparseTopKMixtureOfExpertsConfig",
    ) -> "SparseTopKMixtureOfExpertsConfig":
        from emperor.experts import (
            ExpertWeightingPositionOptions,
            RoutingInitializationMode,
        )

        return replace(
            template,
            routing_initialization_mode=RoutingInitializationMode.DISABLED,
            sampler_config=None,
            weighted_parameters_flag=True,
            compute_expert_mixture_flag=True,
            weighting_position_option=ExpertWeightingPositionOptions.AFTER_EXPERTS,
        )

    def _registry_owner(self) -> type:
        from emperor.attention._variants.mixture.layer import SparseTopKAttention

        return SparseTopKAttention


@dataclass
class SoftMixtureAttentionConfig(MixtureAttentionConfig):
    experts_config: "SoftMixtureOfExpertsConfig | None" = optional_field(
        "Learned query slots and token combination weights with shared keys and values."
    )

    @property
    def expert_branch_count(self) -> int:
        experts = self.experts_config
        self.VALIDATOR.validate_expert_config(experts, "Soft")
        return cast(int, cast("SoftMixtureOfExpertsConfig", experts).num_experts)

    def _registry_owner(self) -> type:
        from emperor.attention._variants.mixture.layer import SoftMixtureAttention

        return SoftMixtureAttention


@dataclass
class MixerAttentionConfig(ConfigBase):
    embedding_dim: int | None = optional_field(
        "Exact feature width of each token passed to the mixer."
    )
    sequence_length: int | None = optional_field(
        "Maximum runtime token count and fixed token-mixing width. "
        "Shorter inputs are padded internally and outputs retain the input length."
    )
    batch_first_flag: bool | None = optional_field(
        "Explicit input layout. True selects [batch, sequence, embedding]; "
        "False selects [sequence, batch, embedding]."
    )
    mixing_model_config: "LayerStackConfig | MixtureOfExpertsModelConfig | RecurrentCompositionConfig | None" = optional_field(
        "Model configuration built with sequence_length as both its input and "
        "output dimensions, extended by the configured source-memory capacity. "
        "Direct sequence grouping uses embedding_dim channel rows per sample "
        "in batch-first order."
    )
    source_memory_config: "DynamicMemoryConfig | AttentionSourceMemoryConfig | None" = optional_field(
        "Optional per-token dynamic memory or chunk-compressed attention source memory. "
        "All positions are mixed, then memory output positions are discarded."
    )

    def _registry_owner(self) -> type:
        from emperor.attention._variants.mixer.layer import MixerAttention

        return MixerAttention
