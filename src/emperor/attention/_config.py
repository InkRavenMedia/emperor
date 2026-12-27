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


class ProjectionTemplates:
    """Map each active role to its own model template or the shared default."""

    def projection_shapes(self) -> dict[str, tuple[int, int]]:
        raise NotImplementedError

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


@dataclass
class MultiHeadAttentionConfig(ConfigBase, ProjectionTemplates):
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
    projection_model_config: "ProjectionModelConfig | None" = optional_field(
        "Shared linear, stack, recurrent or independently routed expert template. "
        "Each active role without an override builds its own model."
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


class AttentionScoreOptions(BaseOptions):
    DOT_PRODUCT = 0
    COSINE = 1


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
    num_key_value_heads: int | None = optional_field(
        "Physical K/V heads dividing num_heads. One selects multi-query. Omission retains standard equal-width self attention."
    )
    score_mode: AttentionScoreOptions | None = optional_field(
        "Scaled dot product (default) or normalized cosine with a learned per-head scale."
    )
    cosine_scale: float | None = optional_field(
        "Positive normal multiplier for target_dtype, at most 100. Defaults to 10 and trains in log space."
    )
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

    def projection_widths(self) -> tuple[int, int, int]:
        """Physical widths of the three projections, including compact source heads."""
        heads = self.num_heads or 1
        groups = self.num_key_value_heads or heads
        query = self.query_key_projection_dim or self.embedding_dim or 0
        value = self.value_projection_dim or self.embedding_dim or 0
        return query, query * groups // heads, value * groups // heads

    def projection_shapes(self) -> dict[str, tuple[int, int]]:
        width = cast(int, self.embedding_dim)
        query, key, value = self.projection_widths()
        output = (self.value_projection_dim or width, width)
        if self.projection_strategy == SelfAttentionProjectionStrategy.FUSED:
            return {"qkv": (width, query + key + value), "output": output}
        if self.projection_strategy == SelfAttentionProjectionStrategy.FUSED_KEY_VALUE:
            return {
                "query": (width, query),
                "key_value": (width, key + value),
                "output": output,
            }
        return {
            "query": (width, query),
            "key": (width, key),
            "value": (width, value),
            "output": output,
        }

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

    _: KW_ONLY
    per_sample_routing_flag: bool | None = optional_field(
        "Run coupled expert routing separately on each sample's channel rows. "
        "Required for capacity limits or selection across multiple rows. "
        "Average the sample losses after routing."
    )

    def memory_sequence_length(self) -> int:
        if self.source_memory_config is None:
            return 0
        return self.source_memory_config.source_memory_length(
            cast(int, self.sequence_length)
        )

    def _registry_owner(self) -> type:
        from emperor.attention._variants.mixer.layer import MixerAttention

        return MixerAttention


class SynthesizerModeOptions(BaseOptions):
    FROZEN_RANDOM = 0
    LEARNED = 1
    FACTORIZED = 2
    QUERY_CONDITIONED = 3


@dataclass(kw_only=True)
class SynthesizerAttentionConfig(MultiHeadAttentionConfig):
    mode: SynthesizerModeOptions | None = optional_field(
        "Use frozen random, learned (default), factorized or query-conditioned scores."
    )
    rank: int | None = optional_field(
        "Factorized mode only. Defaults to the smaller of 8 and both position capacities."
    )
    query_offset: int | None = optional_field(
        "Zero-based first target position for table rows and causal visibility. Defaults to zero."
    )
    score_model_config: "ProjectionModelConfig | None" = optional_field(
        "Map rectified query features to one logit per head and configured source position."
    )
    return_attention_weights_flag: bool | None = optional_field(
        "Return the actual weights after dropout. Defaults to False."
    )
    average_attention_weights_flag: bool | None = optional_field(
        "Return the mean across heads when requesting weights. Defaults to False."
    )

    def projection_shapes(self) -> dict[str, tuple[int, int]]:
        shapes = super().projection_shapes()
        active = {"value": shapes["value"], "output": shapes["output"]}
        if self.mode is SynthesizerModeOptions.QUERY_CONDITIONED:
            active["query"] = shapes["query"]
            # Grouping discovers projection roles on unbound templates. Leave
            # the score width unresolved until the parent supplies both sizes.
            active["score"] = (
                shapes["query"][1],
                (self.num_heads or 0) * (self.source_sequence_length or 0),
            )
        return active

    def _registry_owner(self) -> type:
        from emperor.attention._variants.synthesizer.layer import SynthesizerAttention

        return SynthesizerAttention


@dataclass
class LinearAttentionConfig(MultiHeadAttentionConfig):
    epsilon: float | None = optional_field(
        "Positive offset added to the kernel denominator. Defaults to 1e-6."
    )
    chunk_size: int | None = optional_field(
        "Upper bound on causal scan block length. Defaults to 64 and leaves the receptive field unchanged."
    )

    def _registry_owner(self) -> type:
        from emperor.attention._variants.linear_attention.layer import LinearAttention

        return LinearAttention


@dataclass(kw_only=True)
class PerformerAttentionConfig(LinearAttentionConfig):
    feature_count: int | None = optional_field(
        "Number of positive orthogonal random features shared by Q and K. Defaults to 64."
    )
    feature_seed: int | None = optional_field(
        "Seed for the private feature generator. Defaults to 0. Redraws are explicit."
    )
    feature_epsilon: float | None = optional_field(
        "Additive floor on each exponential before feature scaling. Defaults to zero, independent of denominator epsilon."
    )

    def _registry_owner(self) -> type:
        from emperor.attention._variants.performer.layer import PerformerAttention

        return PerformerAttention


@dataclass(kw_only=True)
class LinformerAttentionConfig(MultiHeadAttentionConfig):
    rank: int | None = optional_field(
        "Learned source slots per head. Defaults to the smaller of 64 and source capacity."
    )
    share_heads_flag: bool | None = optional_field(
        "Use one pair of length projections across all heads. Defaults to independent heads."
    )

    def _registry_owner(self) -> type:
        from emperor.attention._variants.linformer.layer import LinformerAttention

        return LinformerAttention


@dataclass
class DifferentialAttentionConfig(MultiHeadAttentionConfig):
    layer_index: int | None = optional_field(
        "Zero-based depth for the starting differential coefficient. Defaults to zero."
    )
    rms_epsilon: float | None = optional_field(
        "Positive offset for per-head RMS normalization. Defaults to 1e-5."
    )

    def _registry_owner(self) -> type:
        from emperor.attention._variants.differential.layer import DifferentialAttention

        return DifferentialAttention


@dataclass(kw_only=True)
class TokenMixerConfig(ConfigBase):
    embedding_dim: int | None = optional_field("Exact input and output channel width.")
    sequence_length: int | None = optional_field(
        "Maximum token length including any prefix tokens. Fixed transforms require this exact length."
    )
    batch_first_flag: bool | None = optional_field(
        "True for batch-first input, False for sequence-first. Unbatched inputs are token-major."
    )
    causal_attention_mask_flag: bool | None = optional_field(
        "Require structural past-only mixing when supported. Defaults to False."
    )
    target_dtype: "DType | None" = optional_field(
        "Floating dtype of learned parameters. Omission uses the default PyTorch dtype."
    )


@dataclass(kw_only=True)
class FourierMixerConfig(TokenMixerConfig):
    fft_norm: str | None = optional_field(
        "Two-axis FFT normalization. Choose backward (default), forward or ortho."
    )

    def _registry_owner(self) -> type:
        from emperor.attention._variants.fourier.layer import FourierMixer

        return FourierMixer


@dataclass(kw_only=True)
class DepthwiseMixerConfig(TokenMixerConfig):
    kernel_size: int | None = optional_field(
        "Positive kernel size, odd for centered convolution. Defaults to 3."
    )
    dilation: int | None = optional_field(
        "Distance between neighboring taps. Defaults to 1."
    )
    grid_shape: tuple[int, int] | None = optional_field(
        "Patch rows and columns in row-major order. Omission selects 1-D sequence mixing."
    )
    special_tokens: int | None = optional_field(
        "Prefix positions excluded from convolution. Defaults to zero."
    )
    special_token_pool_flag: bool | None = optional_field(
        "Return the valid convolved token mean at special positions. Omission preserves the prefix."
    )
    padding_mode: str | None = optional_field(
        "Boundary rule for out-of-range taps. Choose zeros (default), reflect, replicate or circular. Causal mixing requires zeros."
    )
    bias_flag: bool | None = optional_field(
        "Add a learned bias per channel after convolution. Defaults to True."
    )

    def _registry_owner(self) -> type:
        from emperor.attention._variants.depthwise.layer import DepthwiseMixer

        return DepthwiseMixer


@dataclass(kw_only=True)
class LearnedTokenMixerConfig(TokenMixerConfig, ProjectionTemplates):
    projection_model_config: "ProjectionModelConfig | None" = optional_field(
        "Default pointwise model shared as a template by active channel projections."
    )
    output_model_config: "ProjectionModelConfig | None" = optional_field(
        "Override the channel reduction model independently."
    )


@dataclass(kw_only=True)
class GMLPMixerConfig(LearnedTokenMixerConfig):
    input_model_config: "ProjectionModelConfig | None" = optional_field(
        "Override the channel expansion model independently."
    )
    hidden_dim: int | None = optional_field(
        "Channels in each of the two gated halves. Defaults to embedding_dim."
    )
    gate_init_std: float | None = optional_field(
        "Initial spatial weight standard deviation. Defaults to 1e-6. Zero makes an identity gate."
    )
    norm_epsilon: float | None = optional_field(
        "Positive offset added to the gate channel variance. Defaults to 1e-5."
    )

    def projection_shapes(self) -> dict[str, tuple[int, int]]:
        width = cast(int, self.embedding_dim)
        hidden = self.hidden_dim or width
        return {"input": (width, 2 * hidden), "output": (hidden, width)}

    def _registry_owner(self) -> type:
        from emperor.attention._variants.gmlp.layer import GMLPMixer

        return GMLPMixer


@dataclass(kw_only=True)
class RecurrentMixerConfig(LearnedTokenMixerConfig):
    num_heads: int | None = optional_field(
        "Independent recurrent matrix states per sample."
    )
    query_key_projection_dim: int | None = optional_field(
        "Total query and key width across heads. Defaults to embedding_dim."
    )
    value_projection_dim: int | None = optional_field(
        "Total value and gate width across heads. Defaults to embedding_dim."
    )
    query_model_config: "ProjectionModelConfig | None" = optional_field(
        "Override the channel model producing state read queries."
    )
    key_model_config: "ProjectionModelConfig | None" = optional_field(
        "Override the channel model producing write keys."
    )
    value_model_config: "ProjectionModelConfig | None" = optional_field(
        "Override the channel model producing write values."
    )
    gate_model_config: "ProjectionModelConfig | None" = optional_field(
        "Override the channel model producing the output gate preactivation."
    )
    chunk_size: int | None = optional_field(
        "Upper bound on a block of recurrent reads. Defaults to 32 for retention and 64 for delta updates."
    )
    norm_epsilon: float | None = optional_field(
        "Positive offset for normalization of each head. Defaults to 1e-5."
    )

    def projection_shapes(self) -> dict[str, tuple[int, int]]:
        width = cast(int, self.embedding_dim)
        query = self.query_key_projection_dim or width
        value = self.value_projection_dim or width
        return {
            "query": (width, query),
            "key": (width, query),
            "value": (width, value),
            "gate": (width, value),
            "output": (value, width),
        }


@dataclass(kw_only=True)
class RetentionConfig(RecurrentMixerConfig):
    decays: tuple[float, ...] | None = optional_field(
        "Decay per head in [0, 1] per valid token. Defaults to 1 - 2**(-5-h) for head h."
    )

    def _registry_owner(self) -> type:
        from emperor.attention._variants.retention.layer import Retention

        return Retention


@dataclass(kw_only=True)
class GatedDeltaNetConfig(RecurrentMixerConfig):
    decay_model_config: "ProjectionModelConfig | None" = optional_field(
        "Override the model producing one retention logit per head."
    )
    write_model_config: "ProjectionModelConfig | None" = optional_field(
        "Override the model producing one correction-strength logit per head."
    )

    def projection_shapes(self) -> dict[str, tuple[int, int]]:
        shape = (cast(int, self.embedding_dim), cast(int, self.num_heads))
        return {**super().projection_shapes(), "decay": shape, "write": shape}

    def _registry_owner(self) -> type:
        from emperor.attention._variants.gated_delta.layer import GatedDeltaNet

        return GatedDeltaNet


@dataclass(kw_only=True)
class MambaMixerConfig(LearnedTokenMixerConfig):
    input_model_config: "ProjectionModelConfig | None" = optional_field(
        "Override the channel expansion producing the signal and output gate."
    )
    selection_model_config: "ProjectionModelConfig | None" = optional_field(
        "Override the model producing time features, input and readout coefficients."
    )
    step_model_config: "ProjectionModelConfig | None" = optional_field(
        "Override the model mapping time features to per-channel step logits."
    )
    hidden_dim: int | None = optional_field(
        "Inner signal width. Defaults to twice embedding_dim."
    )
    state_dim: int | None = optional_field(
        "Selective state coordinates per signal channel. Defaults to 16."
    )
    kernel_size: int | None = optional_field(
        "Width of the causal convolution before state selection. Defaults to 4."
    )
    time_rank: int | None = optional_field(
        "Intermediate step width. Defaults to embedding_dim divided by 16, rounded up."
    )
    chunk_size: int | None = optional_field(
        "Maximum tokens per selective scan block. Defaults to 32."
    )

    def projection_shapes(self) -> dict[str, tuple[int, int]]:
        width = cast(int, self.embedding_dim)
        hidden = self.hidden_dim or 2 * width
        rank = self.time_rank or (width + 15) // 16
        state = self.state_dim or 16
        return {
            "input": (width, 2 * hidden),
            "selection": (hidden, rank + 2 * state),
            "step": (rank, hidden),
            "output": (hidden, width),
        }

    def _registry_owner(self) -> type:
        from emperor.attention._variants.mamba.layer import MambaMixer

        return MambaMixer


@dataclass(kw_only=True)
class DynamicConvolutionConfig(LearnedTokenMixerConfig):
    generator_model_config: "ProjectionModelConfig | None" = optional_field(
        "Override the model predicting one kernel per token and head."
    )
    num_heads: int | None = optional_field(
        "Channel groups with independent token-conditioned kernels."
    )
    kernel_size: int | None = optional_field(
        "Number of temporal taps. Defaults to 3. Centered kernels need an odd width."
    )
    valid_taps_only_flag: bool | None = optional_field(
        "Normalize over valid neighbors only. Omission normalizes over the entire kernel."
    )

    def projection_shapes(self) -> dict[str, tuple[int, int]]:
        width = cast(int, self.embedding_dim)
        heads = cast(int, self.num_heads)
        return {
            "generator": (width, heads * (self.kernel_size or 3)),
            "output": (width, width),
        }

    def _registry_owner(self) -> type:
        from emperor.attention._variants.dynamic_convolution.layer import (
            DynamicConvolution,
        )

        return DynamicConvolution


@dataclass(kw_only=True)
class HyenaMixerConfig(LearnedTokenMixerConfig):
    input_model_config: "ProjectionModelConfig | None" = optional_field(
        "Override the model producing gates and the signal for causal filtering."
    )
    filter_model_config: "ProjectionModelConfig | None" = optional_field(
        "Override the model mapping sinusoidal lag features to long-filter coefficients."
    )
    hidden_dim: int | None = optional_field(
        "Signal channels per stage. Defaults to embedding_dim."
    )
    order: int | None = optional_field(
        "Number of gates, one more than the number of long filters. Defaults to 2."
    )
    kernel_size: int | None = optional_field(
        "Short causal convolution width. Defaults to 3."
    )
    filter_dim: int | None = optional_field(
        "Width of the sinusoidal lag representation. Defaults to 16."
    )

    def projection_shapes(self) -> dict[str, tuple[int, int]]:
        width = cast(int, self.embedding_dim)
        hidden = self.hidden_dim or width
        order = self.order or 2
        return {
            "input": (width, (order + 1) * hidden),
            "filter": (self.filter_dim or 16, hidden * (order - 1)),
            "output": (hidden, width),
        }

    def _registry_owner(self) -> type:
        from emperor.attention._variants.hyena.layer import HyenaMixer

        return HyenaMixer


class AttentionVariants:
    """Concrete config types by role. Each config retains its own lazy owner."""

    _Projected = (
        SelfAttentionConfig
        | SparseTopKAttentionConfig
        | DifferentialAttentionConfig
        | LinearAttentionConfig
        | PerformerAttentionConfig
        | SynthesizerAttentionConfig
    )
    _Self = (
        _Projected
        | SoftMixtureAttentionConfig
        | GMLPMixerConfig
        | DepthwiseMixerConfig
        | DynamicConvolutionConfig
    )
    Bidirectional = (
        _Self | LinformerAttentionConfig | MixerAttentionConfig | FourierMixerConfig
    )
    Causal = (
        _Self
        | RetentionConfig
        | GatedDeltaNetConfig
        | MambaMixerConfig
        | HyenaMixerConfig
    )
    SelfProcessing = Bidirectional | Causal
    Cross = _Projected | LinformerAttentionConfig | IndependentAttentionConfig
