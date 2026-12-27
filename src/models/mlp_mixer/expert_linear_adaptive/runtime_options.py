from __future__ import annotations

from dataclasses import dataclass, field
from typing import TypedDict

from emperor.augmentations.adaptive_parameters import (
    AdaptiveParameterGroupingScopeOptions,
    AdaptiveParameterInputOrderOptions,
    AxisMaskConfig,
    BankExpansionFactorOptions,
    DecayConfig,
    DynamicDiagonalConfig,
    DynamicWeightConfig,
    GroupingConfig,
    LowRankFactorSourceOptions,
    MaskDimensionOptions,
    SummaryNormalizationOptions,
    WeightNormalizationOptions,
    WeightNormalizationPositionOptions,
)
from emperor.config import ConfigBase
from emperor.experts import (
    DroppedTokenOptions,
    ExpertWeightingPositionOptions,
    MixtureOfExpertsConfig,
    RoutingInitializationMode,
    SoftMixtureOfExpertsConfig,
)
from emperor.halting import HaltingConfig, HaltingHiddenStateModeOptions
from emperor.layers import (
    ActivationOptions,
    GateCompositionConfig,
    LastLayerBiasOptions,
    LayerGateOptions,
    LayerNormPositionOptions,
    NormalizationOptions,
    ResidualConfig,
)
from emperor.memory import (
    DynamicMemoryConfig,
    GatedResidualDynamicMemoryConfig,
    MemoryPositionOptions,
)
from models import _learned_grouping, _sequence_expansion
from models._adaptive_parameters import BiasOption
from models._cluster_config import ClusterOptions
from models._image_patches import ImagePatchEmbedding
from models._recurrent_compression import SequenceRecurrentOptions
from models.mlp_mixer._attention import TokenMixerOptions
from models.mlp_mixer._settings import ImageReadout
from models.mlp_mixer._source_memory import TokenMixerSourceMemoryOptions
from models.mlp_mixer.expert_linear_adaptive import SETTINGS_VALIDATION


@dataclass(frozen=True, slots=True)
class RuntimeOptions(
    _sequence_expansion.SequenceExpansionOptions,
    SequenceRecurrentOptions,
    TokenMixerSourceMemoryOptions,
    TokenMixerOptions,
):
    cluster_options: ClusterOptions | None = field(default=None, kw_only=True)
    residual_coefficient_activation: ActivationOptions = field(
        default=ActivationOptions.SIGMOID, kw_only=True
    )
    hierarchical_masked_word_flag: bool = field(default=False, kw_only=True)
    sequence_length: int = field(default=100, kw_only=True)
    hierarchical_byte_embedding_dim: int = field(default=32, kw_only=True)
    hierarchical_byte_encoder_num_layers: int = field(default=1, kw_only=True)
    hierarchical_byte_feed_forward_dim: int = field(default=64, kw_only=True)
    hierarchical_byte_num_heads: int = field(default=4, kw_only=True)
    hierarchical_max_token_bytes: int = field(default=64, kw_only=True)
    embedding_dropout_probability: float = field(default=0.0, kw_only=True)
    recurrent_min_steps: int = field(default=1, kw_only=True)
    recurrent_ponder_cost_weight: float = field(default=1.0, kw_only=True)
    token_mixer_soft_moe_config: SoftMixtureOfExpertsConfig | None = field(
        default=None, kw_only=True
    )
    soft_moe_config: SoftMixtureOfExpertsConfig | None = field(
        default=None, kw_only=True
    )
    encoder_output_normalization: NormalizationOptions = field(
        default=NormalizationOptions.LAYER_NORM, kw_only=True
    )
    channel_mixer_grouping_scope: AdaptiveParameterGroupingScopeOptions | None
    channel_mixer_group_count: int | None
    channel_mixer_chunk_size: int | None
    channel_mixer_grouping_sequence_length: int | None
    channel_mixer_grouping_input_order: AdaptiveParameterInputOrderOptions | None
    channel_mixer_grouping_method: type[GroupingConfig] | None
    channel_mixer_grouping_summary_normalization: SummaryNormalizationOptions | None
    channel_mixer_grouping_model_config: ConfigBase | None
    channel_mixer_grouping_model_option: _learned_grouping.GroupingModelOptions | None
    channel_mixer_grouping_model_bias_flag: bool | None
    channel_mixer_grouping_attention_hidden_dim: int | None
    channel_mixer_grouping_rms_norm_epsilon: float | None
    weight_factor_source: LowRankFactorSourceOptions | None
    weight_mixture_num_experts: int | None
    bias_mixture_num_experts: int | None
    weight_input_factor_generator_stack_independent_flag: bool
    weight_input_factor_generator_stack_hidden_dim: int | None
    weight_input_factor_generator_stack_layer_norm_position: (
        LayerNormPositionOptions | None
    )
    weight_input_factor_generator_stack_normalization: NormalizationOptions | None = (
        field(default=None, kw_only=True)
    )
    weight_input_factor_generator_stack_num_layers: int | None
    weight_input_factor_generator_stack_activation: ActivationOptions | None
    weight_input_factor_generator_stack_residual_connection_option: (
        type[ResidualConfig] | None
    )
    weight_input_factor_generator_stack_residual_model_flag: bool
    weight_input_factor_generator_stack_residual_block_size: int | None = field(
        default=None, kw_only=True
    )
    weight_input_factor_generator_stack_residual_rms_norm_epsilon: float | None = field(
        default=None, kw_only=True
    )
    weight_input_factor_generator_stack_dropout_probability: float | None
    weight_input_factor_generator_stack_last_layer_bias_option: (
        LastLayerBiasOptions | None
    )
    weight_input_factor_generator_stack_apply_output_postprocessing_flag: bool | None
    weight_input_factor_generator_stack_bias_flag: bool | None
    weight_output_factor_generator_stack_independent_flag: bool
    weight_output_factor_generator_stack_hidden_dim: int | None
    weight_output_factor_generator_stack_layer_norm_position: (
        LayerNormPositionOptions | None
    )
    weight_output_factor_generator_stack_normalization: NormalizationOptions | None = (
        field(default=None, kw_only=True)
    )
    weight_output_factor_generator_stack_num_layers: int | None
    weight_output_factor_generator_stack_activation: ActivationOptions | None
    weight_output_factor_generator_stack_residual_connection_option: (
        type[ResidualConfig] | None
    )
    weight_output_factor_generator_stack_residual_model_flag: bool
    weight_output_factor_generator_stack_residual_block_size: int | None = field(
        default=None, kw_only=True
    )
    weight_output_factor_generator_stack_residual_rms_norm_epsilon: float | None = (
        field(default=None, kw_only=True)
    )
    weight_output_factor_generator_stack_dropout_probability: float | None
    weight_output_factor_generator_stack_last_layer_bias_option: (
        LastLayerBiasOptions | None
    )
    weight_output_factor_generator_stack_apply_output_postprocessing_flag: bool | None
    weight_output_factor_generator_stack_bias_flag: bool | None
    weight_coefficient_generator_stack_independent_flag: bool
    weight_coefficient_generator_stack_hidden_dim: int | None
    weight_coefficient_generator_stack_layer_norm_position: (
        LayerNormPositionOptions | None
    )
    weight_coefficient_generator_stack_normalization: NormalizationOptions | None = (
        field(default=None, kw_only=True)
    )
    weight_coefficient_generator_stack_num_layers: int | None
    weight_coefficient_generator_stack_activation: ActivationOptions | None
    weight_coefficient_generator_stack_residual_connection_option: (
        type[ResidualConfig] | None
    )
    weight_coefficient_generator_stack_residual_model_flag: bool
    weight_coefficient_generator_stack_residual_block_size: int | None = field(
        default=None, kw_only=True
    )
    weight_coefficient_generator_stack_residual_rms_norm_epsilon: float | None = field(
        default=None, kw_only=True
    )
    weight_coefficient_generator_stack_dropout_probability: float | None
    weight_coefficient_generator_stack_last_layer_bias_option: (
        LastLayerBiasOptions | None
    )
    weight_coefficient_generator_stack_apply_output_postprocessing_flag: bool | None
    weight_coefficient_generator_stack_bias_flag: bool | None
    weight_mixture_router_generator_stack_independent_flag: bool
    bias_mixture_router_generator_stack_independent_flag: bool
    weight_mixture_router_generator_stack_hidden_dim: int | None
    bias_mixture_router_generator_stack_hidden_dim: int | None
    weight_mixture_router_generator_stack_layer_norm_position: (
        LayerNormPositionOptions | None
    )
    weight_mixture_router_generator_stack_normalization: NormalizationOptions | None = (
        field(default=None, kw_only=True)
    )
    bias_mixture_router_generator_stack_layer_norm_position: (
        LayerNormPositionOptions | None
    )
    bias_mixture_router_generator_stack_normalization: NormalizationOptions | None = (
        field(default=None, kw_only=True)
    )
    weight_mixture_router_generator_stack_num_layers: int | None
    bias_mixture_router_generator_stack_num_layers: int | None
    weight_mixture_router_generator_stack_activation: ActivationOptions | None
    bias_mixture_router_generator_stack_activation: ActivationOptions | None
    weight_mixture_router_generator_stack_residual_connection_option: (
        type[ResidualConfig] | None
    )
    bias_mixture_router_generator_stack_residual_connection_option: (
        type[ResidualConfig] | None
    )
    weight_mixture_router_generator_stack_residual_model_flag: bool
    weight_mixture_router_generator_stack_residual_block_size: int | None = field(
        default=None, kw_only=True
    )
    weight_mixture_router_generator_stack_residual_rms_norm_epsilon: float | None = (
        field(default=None, kw_only=True)
    )
    bias_mixture_router_generator_stack_residual_model_flag: bool
    bias_mixture_router_generator_stack_residual_block_size: int | None = field(
        default=None, kw_only=True
    )
    bias_mixture_router_generator_stack_residual_rms_norm_epsilon: float | None = field(
        default=None, kw_only=True
    )
    weight_mixture_router_generator_stack_dropout_probability: float | None
    bias_mixture_router_generator_stack_dropout_probability: float | None
    weight_mixture_router_generator_stack_last_layer_bias_option: (
        LastLayerBiasOptions | None
    )
    bias_mixture_router_generator_stack_last_layer_bias_option: (
        LastLayerBiasOptions | None
    )
    weight_mixture_router_generator_stack_apply_output_postprocessing_flag: bool | None
    bias_mixture_router_generator_stack_apply_output_postprocessing_flag: bool | None
    weight_mixture_router_generator_stack_bias_flag: bool | None
    bias_mixture_router_generator_stack_bias_flag: bool | None
    grouping_scope: AdaptiveParameterGroupingScopeOptions | None
    group_count: int | None
    chunk_size: int | None
    grouping_sequence_length: int | None
    grouping_input_order: AdaptiveParameterInputOrderOptions | None
    grouping_method: type[GroupingConfig] | None
    grouping_summary_normalization: SummaryNormalizationOptions | None
    grouping_model_config: ConfigBase | None
    grouping_model_option: _learned_grouping.GroupingModelOptions | None
    grouping_model_bias_flag: bool | None
    grouping_attention_hidden_dim: int | None
    grouping_rms_norm_epsilon: float | None
    batch_size: int
    learning_rate: float
    input_dim: int
    hidden_dim: int
    output_dim: int
    output_bias_flag: bool
    image_patch_size: int
    image_patch_stride: int | None = field(default=None, kw_only=True)
    image_patch_embedding: ImagePatchEmbedding = field(
        default=ImagePatchEmbedding.LINEAR, kw_only=True
    )
    image_readout: ImageReadout = field(default=ImageReadout.MEAN, kw_only=True)
    input_channels: int
    image_height: int
    patch_dropout_probability: float
    patch_bias_flag: bool
    stack_num_layers: int
    layer_norm_position: LayerNormPositionOptions
    normalization: NormalizationOptions = field(
        default=NormalizationOptions.RMS_NORM, kw_only=True
    )
    stack_activation: ActivationOptions
    stack_dropout_probability: float
    mixer_residual_connection_option: type[ResidualConfig]
    mixer_residual_model_flag: bool = field(default=False, kw_only=True)
    mixer_residual_block_size: int | None = field(default=None, kw_only=True)
    mixer_residual_rms_norm_epsilon: float | None = field(default=None, kw_only=True)
    stack_residual_connection_option: type[ResidualConfig] | None
    stack_residual_model_flag: bool = field(default=False, kw_only=True)
    stack_residual_block_size: int | None = field(default=None, kw_only=True)
    stack_residual_rms_norm_epsilon: float | None = field(default=None, kw_only=True)
    stack_last_layer_bias_option: LastLayerBiasOptions
    stack_apply_output_postprocessing_flag: bool
    stack_bias_flag: bool
    submodule_stack_hidden_dim: int
    submodule_stack_layer_norm_position: LayerNormPositionOptions
    submodule_stack_normalization: NormalizationOptions = field(
        default=NormalizationOptions.RMS_NORM, kw_only=True
    )
    submodule_stack_num_layers: int
    submodule_stack_activation: ActivationOptions
    submodule_stack_residual_connection_option: type[ResidualConfig] | None
    submodule_stack_residual_model_flag: bool = field(default=False, kw_only=True)
    submodule_stack_residual_block_size: int | None = field(default=None, kw_only=True)
    submodule_stack_residual_rms_norm_epsilon: float | None = field(
        default=None, kw_only=True
    )
    submodule_stack_dropout_probability: float
    submodule_stack_last_layer_bias_option: LastLayerBiasOptions
    submodule_stack_apply_output_postprocessing_flag: bool
    submodule_stack_bias_flag: bool
    residual_stack_independent_flag: bool
    residual_stack_hidden_dim: int | None
    residual_stack_layer_norm_position: LayerNormPositionOptions | None
    residual_stack_normalization: NormalizationOptions | None = field(
        default=None, kw_only=True
    )
    residual_stack_num_layers: int | None
    residual_stack_activation: ActivationOptions | None
    residual_stack_residual_connection_option: type[ResidualConfig] | None
    residual_stack_residual_model_flag: bool
    residual_stack_residual_block_size: int | None = field(default=None, kw_only=True)
    residual_stack_residual_rms_norm_epsilon: float | None = field(
        default=None, kw_only=True
    )
    residual_stack_dropout_probability: float | None
    residual_stack_last_layer_bias_option: LastLayerBiasOptions | None
    residual_stack_apply_output_postprocessing_flag: bool | None
    residual_stack_bias_flag: bool | None
    token_mixer_source_memory_flag: bool = field(default=False, kw_only=True)
    token_mixer_source_memory_option: type[DynamicMemoryConfig] = field(
        default=GatedResidualDynamicMemoryConfig, kw_only=True
    )
    token_mixer_source_memory_num_memory_slots: int = field(default=4, kw_only=True)
    token_mixer_source_memory_test_time_training_learning_rate: float | None = field(
        default=None, kw_only=True
    )
    token_mixer_source_memory_test_time_training_num_inner_steps: int | None = field(
        default=None, kw_only=True
    )
    token_mixer_stack_hidden_dim: int
    token_mixer_num_layers: int
    token_mixer_stack_activation: ActivationOptions
    token_mixer_stack_dropout_probability: float
    token_mixer_stack_layer_norm_position: LayerNormPositionOptions
    token_mixer_stack_normalization: NormalizationOptions = field(
        default=NormalizationOptions.RMS_NORM, kw_only=True
    )
    token_mixer_stack_residual_connection_option: type[ResidualConfig] | None
    token_mixer_stack_residual_model_flag: bool = field(default=False, kw_only=True)
    token_mixer_stack_residual_block_size: int | None = field(
        default=None, kw_only=True
    )
    token_mixer_stack_residual_rms_norm_epsilon: float | None = field(
        default=None, kw_only=True
    )
    token_mixer_stack_last_layer_bias_option: LastLayerBiasOptions
    token_mixer_stack_apply_output_postprocessing_flag: bool
    channel_mixer_stack_hidden_dim: int
    channel_mixer_num_layers: int
    channel_mixer_stack_activation: ActivationOptions
    channel_mixer_stack_dropout_probability: float
    channel_mixer_stack_layer_norm_position: LayerNormPositionOptions
    channel_mixer_stack_normalization: NormalizationOptions = field(
        default=NormalizationOptions.RMS_NORM, kw_only=True
    )
    channel_mixer_stack_residual_connection_option: type[ResidualConfig] | None
    channel_mixer_stack_residual_model_flag: bool = field(default=False, kw_only=True)
    channel_mixer_stack_residual_block_size: int | None = field(
        default=None, kw_only=True
    )
    channel_mixer_stack_residual_rms_norm_epsilon: float | None = field(
        default=None, kw_only=True
    )
    channel_mixer_stack_last_layer_bias_option: LastLayerBiasOptions
    channel_mixer_stack_apply_output_postprocessing_flag: bool
    stack_gate_flag: bool
    gate_option: LayerGateOptions | None
    gate_composition_option: type[GateCompositionConfig] | None = field(
        default=None, kw_only=True
    )
    gate_activation: ActivationOptions | None
    stack_halting_flag: bool
    halting_option: type[HaltingConfig]
    halting_threshold: float
    halting_dropout: float
    halting_hidden_state_mode: HaltingHiddenStateModeOptions
    memory_flag: bool
    memory_option: type[DynamicMemoryConfig]
    memory_position_option: MemoryPositionOptions
    memory_test_time_training_learning_rate: float | None
    memory_num_memory_slots: int = field(default=4, kw_only=True)
    memory_test_time_training_num_inner_steps: int | None
    recurrent_flag: bool
    recurrent_max_steps: int
    recurrent_initial_iterations: int = field(default=2, kw_only=True)
    recurrent_gradient_transition_count: int | None = field(default=None, kw_only=True)
    recurrent_no_gradient_transition_count: int | None = field(
        default=None, kw_only=True
    )
    recurrent_iteration_increment: int = field(default=1, kw_only=True)
    recurrent_forward_calls_before_iteration_increment: int = field(
        default=1,
        kw_only=True,
    )
    recurrent_smooth_iteration_growth_flag: bool = field(
        default=False,
        kw_only=True,
    )
    recurrent_layer_norm_position: LayerNormPositionOptions
    recurrent_normalization: NormalizationOptions = field(
        default=NormalizationOptions.LAYER_NORM, kw_only=True
    )
    recurrent_residual_connection_option: type[ResidualConfig] | None
    recurrent_residual_model_flag: bool = field(default=False, kw_only=True)
    recurrent_residual_block_size: int | None = field(default=None, kw_only=True)
    recurrent_residual_rms_norm_epsilon: float | None = field(
        default=None, kw_only=True
    )
    recurrent_stack_gate_flag: bool
    recurrent_gate_option: LayerGateOptions | None
    recurrent_gate_composition_option: type[GateCompositionConfig] | None = field(
        default=None, kw_only=True
    )
    recurrent_gate_activation: ActivationOptions | None
    recurrent_stack_halting_flag: bool
    recurrent_halting_option: type[HaltingConfig]
    recurrent_halting_threshold: float
    recurrent_halting_dropout: float
    recurrent_halting_hidden_state_mode: HaltingHiddenStateModeOptions
    recurrent_memory_flag: bool
    gate_stack_independent_flag: bool
    gate_stack_hidden_dim: int | None
    gate_stack_layer_norm_position: LayerNormPositionOptions | None
    gate_stack_normalization: NormalizationOptions | None = field(
        default=None, kw_only=True
    )
    gate_stack_num_layers: int | None
    gate_stack_activation: ActivationOptions | None
    gate_stack_residual_connection_option: type[ResidualConfig] | None
    gate_stack_residual_model_flag: bool = field(default=False, kw_only=True)
    gate_stack_residual_block_size: int | None = field(default=None, kw_only=True)
    gate_stack_residual_rms_norm_epsilon: float | None = field(
        default=None, kw_only=True
    )
    gate_stack_dropout_probability: float | None
    gate_stack_last_layer_bias_option: LastLayerBiasOptions | None
    gate_stack_apply_output_postprocessing_flag: bool | None
    gate_stack_bias_flag: bool | None
    halting_stack_independent_flag: bool
    halting_stack_hidden_dim: int | None
    halting_stack_layer_norm_position: LayerNormPositionOptions | None
    halting_stack_normalization: NormalizationOptions | None = field(
        default=None, kw_only=True
    )
    halting_stack_num_layers: int | None
    halting_stack_activation: ActivationOptions | None
    halting_stack_residual_connection_option: type[ResidualConfig] | None
    halting_stack_residual_model_flag: bool = field(default=False, kw_only=True)
    halting_stack_residual_block_size: int | None = field(default=None, kw_only=True)
    halting_stack_residual_rms_norm_epsilon: float | None = field(
        default=None, kw_only=True
    )
    halting_stack_dropout_probability: float | None
    halting_stack_last_layer_bias_option: LastLayerBiasOptions | None
    halting_stack_apply_output_postprocessing_flag: bool | None
    halting_stack_bias_flag: bool | None
    memory_stack_independent_flag: bool
    memory_stack_hidden_dim: int | None
    memory_stack_layer_norm_position: LayerNormPositionOptions | None
    memory_stack_normalization: NormalizationOptions | None = field(
        default=None, kw_only=True
    )
    memory_stack_num_layers: int | None
    memory_stack_activation: ActivationOptions | None
    memory_stack_residual_connection_option: type[ResidualConfig] | None
    memory_stack_residual_model_flag: bool = field(default=False, kw_only=True)
    memory_stack_residual_block_size: int | None = field(default=None, kw_only=True)
    memory_stack_residual_rms_norm_epsilon: float | None = field(
        default=None, kw_only=True
    )
    memory_stack_dropout_probability: float | None
    memory_stack_last_layer_bias_option: LastLayerBiasOptions | None
    memory_stack_apply_output_postprocessing_flag: bool | None
    memory_stack_bias_flag: bool | None
    recurrent_gate_stack_independent_flag: bool
    recurrent_gate_stack_hidden_dim: int | None
    recurrent_gate_stack_layer_norm_position: LayerNormPositionOptions | None
    recurrent_gate_stack_normalization: NormalizationOptions | None = field(
        default=None, kw_only=True
    )
    recurrent_gate_stack_num_layers: int | None
    recurrent_gate_stack_activation: ActivationOptions | None
    recurrent_gate_stack_residual_connection_option: type[ResidualConfig] | None
    recurrent_gate_stack_residual_model_flag: bool = field(default=False, kw_only=True)
    recurrent_gate_stack_residual_block_size: int | None = field(
        default=None, kw_only=True
    )
    recurrent_gate_stack_residual_rms_norm_epsilon: float | None = field(
        default=None, kw_only=True
    )
    recurrent_gate_stack_dropout_probability: float | None
    recurrent_gate_stack_last_layer_bias_option: LastLayerBiasOptions | None
    recurrent_gate_stack_apply_output_postprocessing_flag: bool | None
    recurrent_gate_stack_bias_flag: bool | None
    recurrent_halting_stack_independent_flag: bool
    recurrent_halting_stack_hidden_dim: int | None
    recurrent_halting_stack_layer_norm_position: LayerNormPositionOptions | None
    recurrent_halting_stack_normalization: NormalizationOptions | None = field(
        default=None, kw_only=True
    )
    recurrent_halting_stack_num_layers: int | None
    recurrent_halting_stack_activation: ActivationOptions | None
    recurrent_halting_stack_residual_connection_option: type[ResidualConfig] | None
    recurrent_halting_stack_residual_model_flag: bool = field(
        default=False, kw_only=True
    )
    recurrent_halting_stack_residual_block_size: int | None = field(
        default=None, kw_only=True
    )
    recurrent_halting_stack_residual_rms_norm_epsilon: float | None = field(
        default=None, kw_only=True
    )
    recurrent_halting_stack_dropout_probability: float | None
    recurrent_halting_stack_last_layer_bias_option: LastLayerBiasOptions | None
    recurrent_halting_stack_apply_output_postprocessing_flag: bool | None
    recurrent_halting_stack_bias_flag: bool | None
    token_mixer_stack_gate_flag: bool
    token_mixer_gate_option: LayerGateOptions | None
    token_mixer_gate_composition_option: type[GateCompositionConfig] | None = field(
        default=None, kw_only=True
    )
    token_mixer_gate_activation: ActivationOptions | None
    token_mixer_gate_stack_independent_flag: bool
    token_mixer_gate_stack_hidden_dim: int | None
    token_mixer_gate_stack_layer_norm_position: LayerNormPositionOptions | None
    token_mixer_gate_stack_normalization: NormalizationOptions | None = field(
        default=None, kw_only=True
    )
    token_mixer_gate_stack_num_layers: int | None
    token_mixer_gate_stack_activation: ActivationOptions | None
    token_mixer_gate_stack_residual_connection_option: type[ResidualConfig] | None
    token_mixer_gate_stack_residual_model_flag: bool = field(
        default=False, kw_only=True
    )
    token_mixer_gate_stack_residual_block_size: int | None = field(
        default=None, kw_only=True
    )
    token_mixer_gate_stack_residual_rms_norm_epsilon: float | None = field(
        default=None, kw_only=True
    )
    token_mixer_gate_stack_dropout_probability: float | None
    token_mixer_gate_stack_last_layer_bias_option: LastLayerBiasOptions | None
    token_mixer_gate_stack_apply_output_postprocessing_flag: bool | None
    token_mixer_gate_stack_bias_flag: bool | None
    token_mixer_stack_halting_flag: bool
    token_mixer_halting_option: type[HaltingConfig]
    token_mixer_halting_threshold: float
    token_mixer_halting_dropout: float
    token_mixer_halting_hidden_state_mode: HaltingHiddenStateModeOptions
    token_mixer_halting_stack_independent_flag: bool
    token_mixer_halting_stack_hidden_dim: int | None
    token_mixer_halting_stack_layer_norm_position: LayerNormPositionOptions | None
    token_mixer_halting_stack_normalization: NormalizationOptions | None = field(
        default=None, kw_only=True
    )
    token_mixer_halting_stack_num_layers: int | None
    token_mixer_halting_stack_activation: ActivationOptions | None
    token_mixer_halting_stack_residual_connection_option: type[ResidualConfig] | None
    token_mixer_halting_stack_residual_model_flag: bool = field(
        default=False, kw_only=True
    )
    token_mixer_halting_stack_residual_block_size: int | None = field(
        default=None, kw_only=True
    )
    token_mixer_halting_stack_residual_rms_norm_epsilon: float | None = field(
        default=None, kw_only=True
    )
    token_mixer_halting_stack_dropout_probability: float | None
    token_mixer_halting_stack_last_layer_bias_option: LastLayerBiasOptions | None
    token_mixer_halting_stack_apply_output_postprocessing_flag: bool | None
    token_mixer_halting_stack_bias_flag: bool | None
    token_mixer_memory_flag: bool
    token_mixer_memory_option: type[DynamicMemoryConfig]
    token_mixer_memory_position_option: MemoryPositionOptions
    token_mixer_memory_test_time_training_learning_rate: float | None
    token_mixer_memory_num_memory_slots: int = field(default=4, kw_only=True)
    token_mixer_memory_test_time_training_num_inner_steps: int | None
    token_mixer_memory_stack_independent_flag: bool
    token_mixer_memory_stack_hidden_dim: int | None
    token_mixer_memory_stack_layer_norm_position: LayerNormPositionOptions | None
    token_mixer_memory_stack_normalization: NormalizationOptions | None = field(
        default=None, kw_only=True
    )
    token_mixer_memory_stack_num_layers: int | None
    token_mixer_memory_stack_activation: ActivationOptions | None
    token_mixer_memory_stack_residual_connection_option: type[ResidualConfig] | None
    token_mixer_memory_stack_residual_model_flag: bool = field(
        default=False, kw_only=True
    )
    token_mixer_memory_stack_residual_block_size: int | None = field(
        default=None, kw_only=True
    )
    token_mixer_memory_stack_residual_rms_norm_epsilon: float | None = field(
        default=None, kw_only=True
    )
    token_mixer_memory_stack_dropout_probability: float | None
    token_mixer_memory_stack_last_layer_bias_option: LastLayerBiasOptions | None
    token_mixer_memory_stack_apply_output_postprocessing_flag: bool | None
    token_mixer_memory_stack_bias_flag: bool | None
    token_mixer_recurrent_flag: bool
    token_mixer_recurrent_max_steps: int
    token_mixer_recurrent_layer_norm_position: LayerNormPositionOptions
    token_mixer_recurrent_normalization: NormalizationOptions = field(
        default=NormalizationOptions.LAYER_NORM, kw_only=True
    )
    token_mixer_recurrent_residual_connection_option: type[ResidualConfig] | None
    token_mixer_recurrent_residual_model_flag: bool = field(default=False, kw_only=True)
    token_mixer_recurrent_residual_block_size: int | None = field(
        default=None, kw_only=True
    )
    token_mixer_recurrent_residual_rms_norm_epsilon: float | None = field(
        default=None, kw_only=True
    )
    token_mixer_recurrent_stack_gate_flag: bool
    token_mixer_recurrent_gate_option: LayerGateOptions | None
    token_mixer_recurrent_gate_composition_option: (
        type[GateCompositionConfig] | None
    ) = field(default=None, kw_only=True)
    token_mixer_recurrent_gate_activation: ActivationOptions | None
    token_mixer_recurrent_gate_stack_independent_flag: bool
    token_mixer_recurrent_gate_stack_hidden_dim: int | None
    token_mixer_recurrent_gate_stack_layer_norm_position: (
        LayerNormPositionOptions | None
    )
    token_mixer_recurrent_gate_stack_normalization: NormalizationOptions | None = field(
        default=None, kw_only=True
    )
    token_mixer_recurrent_gate_stack_num_layers: int | None
    token_mixer_recurrent_gate_stack_activation: ActivationOptions | None
    token_mixer_recurrent_gate_stack_residual_connection_option: (
        type[ResidualConfig] | None
    )
    token_mixer_recurrent_gate_stack_residual_model_flag: bool = field(
        default=False, kw_only=True
    )
    token_mixer_recurrent_gate_stack_residual_block_size: int | None = field(
        default=None, kw_only=True
    )
    token_mixer_recurrent_gate_stack_residual_rms_norm_epsilon: float | None = field(
        default=None, kw_only=True
    )
    token_mixer_recurrent_gate_stack_dropout_probability: float | None
    token_mixer_recurrent_gate_stack_last_layer_bias_option: LastLayerBiasOptions | None
    token_mixer_recurrent_gate_stack_apply_output_postprocessing_flag: bool | None
    token_mixer_recurrent_gate_stack_bias_flag: bool | None
    token_mixer_recurrent_stack_halting_flag: bool
    token_mixer_recurrent_halting_option: type[HaltingConfig]
    token_mixer_recurrent_halting_threshold: float
    token_mixer_recurrent_halting_dropout: float
    token_mixer_recurrent_halting_hidden_state_mode: HaltingHiddenStateModeOptions
    token_mixer_recurrent_halting_stack_independent_flag: bool
    token_mixer_recurrent_halting_stack_hidden_dim: int | None
    token_mixer_recurrent_halting_stack_layer_norm_position: (
        LayerNormPositionOptions | None
    )
    token_mixer_recurrent_halting_stack_normalization: NormalizationOptions | None = (
        field(default=None, kw_only=True)
    )
    token_mixer_recurrent_halting_stack_num_layers: int | None
    token_mixer_recurrent_halting_stack_activation: ActivationOptions | None
    token_mixer_recurrent_halting_stack_residual_connection_option: (
        type[ResidualConfig] | None
    )
    token_mixer_recurrent_halting_stack_residual_model_flag: bool = field(
        default=False, kw_only=True
    )
    token_mixer_recurrent_halting_stack_residual_block_size: int | None = field(
        default=None, kw_only=True
    )
    token_mixer_recurrent_halting_stack_residual_rms_norm_epsilon: float | None = field(
        default=None, kw_only=True
    )
    token_mixer_recurrent_halting_stack_dropout_probability: float | None
    token_mixer_recurrent_halting_stack_last_layer_bias_option: (
        LastLayerBiasOptions | None
    )
    token_mixer_recurrent_halting_stack_apply_output_postprocessing_flag: bool | None
    token_mixer_recurrent_halting_stack_bias_flag: bool | None
    channel_mixer_stack_gate_flag: bool
    channel_mixer_gate_option: LayerGateOptions | None
    channel_mixer_gate_composition_option: type[GateCompositionConfig] | None = field(
        default=None, kw_only=True
    )
    channel_mixer_gate_activation: ActivationOptions | None
    channel_mixer_gate_stack_independent_flag: bool
    channel_mixer_gate_stack_hidden_dim: int | None
    channel_mixer_gate_stack_layer_norm_position: LayerNormPositionOptions | None
    channel_mixer_gate_stack_normalization: NormalizationOptions | None = field(
        default=None, kw_only=True
    )
    channel_mixer_gate_stack_num_layers: int | None
    channel_mixer_gate_stack_activation: ActivationOptions | None
    channel_mixer_gate_stack_residual_connection_option: type[ResidualConfig] | None
    channel_mixer_gate_stack_residual_model_flag: bool = field(
        default=False, kw_only=True
    )
    channel_mixer_gate_stack_residual_block_size: int | None = field(
        default=None, kw_only=True
    )
    channel_mixer_gate_stack_residual_rms_norm_epsilon: float | None = field(
        default=None, kw_only=True
    )
    channel_mixer_gate_stack_dropout_probability: float | None
    channel_mixer_gate_stack_last_layer_bias_option: LastLayerBiasOptions | None
    channel_mixer_gate_stack_apply_output_postprocessing_flag: bool | None
    channel_mixer_gate_stack_bias_flag: bool | None
    channel_mixer_stack_halting_flag: bool
    channel_mixer_halting_option: type[HaltingConfig]
    channel_mixer_halting_threshold: float
    channel_mixer_halting_dropout: float
    channel_mixer_halting_hidden_state_mode: HaltingHiddenStateModeOptions
    channel_mixer_halting_stack_independent_flag: bool
    channel_mixer_halting_stack_hidden_dim: int | None
    channel_mixer_halting_stack_layer_norm_position: LayerNormPositionOptions | None
    channel_mixer_halting_stack_normalization: NormalizationOptions | None = field(
        default=None, kw_only=True
    )
    channel_mixer_halting_stack_num_layers: int | None
    channel_mixer_halting_stack_activation: ActivationOptions | None
    channel_mixer_halting_stack_residual_connection_option: type[ResidualConfig] | None
    channel_mixer_halting_stack_residual_model_flag: bool = field(
        default=False, kw_only=True
    )
    channel_mixer_halting_stack_residual_block_size: int | None = field(
        default=None, kw_only=True
    )
    channel_mixer_halting_stack_residual_rms_norm_epsilon: float | None = field(
        default=None, kw_only=True
    )
    channel_mixer_halting_stack_dropout_probability: float | None
    channel_mixer_halting_stack_last_layer_bias_option: LastLayerBiasOptions | None
    channel_mixer_halting_stack_apply_output_postprocessing_flag: bool | None
    channel_mixer_halting_stack_bias_flag: bool | None
    channel_mixer_memory_flag: bool
    channel_mixer_memory_option: type[DynamicMemoryConfig]
    channel_mixer_memory_position_option: MemoryPositionOptions
    channel_mixer_memory_test_time_training_learning_rate: float | None
    channel_mixer_memory_num_memory_slots: int = field(default=4, kw_only=True)
    channel_mixer_memory_test_time_training_num_inner_steps: int | None
    channel_mixer_memory_stack_independent_flag: bool
    channel_mixer_memory_stack_hidden_dim: int | None
    channel_mixer_memory_stack_layer_norm_position: LayerNormPositionOptions | None
    channel_mixer_memory_stack_normalization: NormalizationOptions | None = field(
        default=None, kw_only=True
    )
    channel_mixer_memory_stack_num_layers: int | None
    channel_mixer_memory_stack_activation: ActivationOptions | None
    channel_mixer_memory_stack_residual_connection_option: type[ResidualConfig] | None
    channel_mixer_memory_stack_residual_model_flag: bool = field(
        default=False, kw_only=True
    )
    channel_mixer_memory_stack_residual_block_size: int | None = field(
        default=None, kw_only=True
    )
    channel_mixer_memory_stack_residual_rms_norm_epsilon: float | None = field(
        default=None, kw_only=True
    )
    channel_mixer_memory_stack_dropout_probability: float | None
    channel_mixer_memory_stack_last_layer_bias_option: LastLayerBiasOptions | None
    channel_mixer_memory_stack_apply_output_postprocessing_flag: bool | None
    channel_mixer_memory_stack_bias_flag: bool | None
    channel_mixer_recurrent_flag: bool
    channel_mixer_recurrent_max_steps: int
    channel_mixer_recurrent_layer_norm_position: LayerNormPositionOptions
    channel_mixer_recurrent_normalization: NormalizationOptions = field(
        default=NormalizationOptions.LAYER_NORM, kw_only=True
    )
    channel_mixer_recurrent_residual_connection_option: type[ResidualConfig] | None
    channel_mixer_recurrent_residual_model_flag: bool = field(
        default=False, kw_only=True
    )
    channel_mixer_recurrent_residual_block_size: int | None = field(
        default=None, kw_only=True
    )
    channel_mixer_recurrent_residual_rms_norm_epsilon: float | None = field(
        default=None, kw_only=True
    )
    channel_mixer_recurrent_stack_gate_flag: bool
    channel_mixer_recurrent_gate_option: LayerGateOptions | None
    channel_mixer_recurrent_gate_composition_option: (
        type[GateCompositionConfig] | None
    ) = field(default=None, kw_only=True)
    channel_mixer_recurrent_gate_activation: ActivationOptions | None
    channel_mixer_recurrent_gate_stack_independent_flag: bool
    channel_mixer_recurrent_gate_stack_hidden_dim: int | None
    channel_mixer_recurrent_gate_stack_layer_norm_position: (
        LayerNormPositionOptions | None
    )
    channel_mixer_recurrent_gate_stack_normalization: NormalizationOptions | None = (
        field(default=None, kw_only=True)
    )
    channel_mixer_recurrent_gate_stack_num_layers: int | None
    channel_mixer_recurrent_gate_stack_activation: ActivationOptions | None
    channel_mixer_recurrent_gate_stack_residual_connection_option: (
        type[ResidualConfig] | None
    )
    channel_mixer_recurrent_gate_stack_residual_model_flag: bool = field(
        default=False, kw_only=True
    )
    channel_mixer_recurrent_gate_stack_residual_block_size: int | None = field(
        default=None, kw_only=True
    )
    channel_mixer_recurrent_gate_stack_residual_rms_norm_epsilon: float | None = field(
        default=None, kw_only=True
    )
    channel_mixer_recurrent_gate_stack_dropout_probability: float | None
    channel_mixer_recurrent_gate_stack_last_layer_bias_option: (
        LastLayerBiasOptions | None
    )
    channel_mixer_recurrent_gate_stack_apply_output_postprocessing_flag: bool | None
    channel_mixer_recurrent_gate_stack_bias_flag: bool | None
    channel_mixer_recurrent_stack_halting_flag: bool
    channel_mixer_recurrent_halting_option: type[HaltingConfig]
    channel_mixer_recurrent_halting_threshold: float
    channel_mixer_recurrent_halting_dropout: float
    channel_mixer_recurrent_halting_hidden_state_mode: HaltingHiddenStateModeOptions
    channel_mixer_recurrent_halting_stack_independent_flag: bool
    channel_mixer_recurrent_halting_stack_hidden_dim: int | None
    channel_mixer_recurrent_halting_stack_layer_norm_position: (
        LayerNormPositionOptions | None
    )
    channel_mixer_recurrent_halting_stack_normalization: NormalizationOptions | None = (
        field(default=None, kw_only=True)
    )
    channel_mixer_recurrent_halting_stack_num_layers: int | None
    channel_mixer_recurrent_halting_stack_activation: ActivationOptions | None
    channel_mixer_recurrent_halting_stack_residual_connection_option: (
        type[ResidualConfig] | None
    )
    channel_mixer_recurrent_halting_stack_residual_model_flag: bool = field(
        default=False, kw_only=True
    )
    channel_mixer_recurrent_halting_stack_residual_block_size: int | None = field(
        default=None, kw_only=True
    )
    channel_mixer_recurrent_halting_stack_residual_rms_norm_epsilon: float | None = (
        field(default=None, kw_only=True)
    )
    channel_mixer_recurrent_halting_stack_dropout_probability: float | None
    channel_mixer_recurrent_halting_stack_last_layer_bias_option: (
        LastLayerBiasOptions | None
    )
    channel_mixer_recurrent_halting_stack_apply_output_postprocessing_flag: bool | None
    channel_mixer_recurrent_halting_stack_bias_flag: bool | None
    adaptive_generator_stack_hidden_dim: int
    adaptive_generator_stack_layer_norm_position: LayerNormPositionOptions
    adaptive_generator_stack_normalization: NormalizationOptions = field(
        default=NormalizationOptions.RMS_NORM, kw_only=True
    )
    adaptive_generator_stack_num_layers: int
    adaptive_generator_stack_activation: ActivationOptions
    adaptive_generator_stack_residual_connection_option: type[ResidualConfig] | None
    adaptive_generator_stack_residual_model_flag: bool = field(
        default=False, kw_only=True
    )
    adaptive_generator_stack_residual_block_size: int | None = field(
        default=None, kw_only=True
    )
    adaptive_generator_stack_residual_rms_norm_epsilon: float | None = field(
        default=None, kw_only=True
    )
    adaptive_generator_stack_dropout_probability: float
    adaptive_generator_stack_last_layer_bias_option: LastLayerBiasOptions
    adaptive_generator_stack_apply_output_postprocessing_flag: bool
    adaptive_generator_stack_bias_flag: bool
    weight_option_flag: bool
    weight_option: type[DynamicWeightConfig] | None
    generator_depth: int
    weight_decay_option: type[DecayConfig] | None
    weight_decay_rate: float
    weight_decay_warmup_batches: int
    weight_normalization_option: WeightNormalizationOptions | None
    weight_normalization_position_option: WeightNormalizationPositionOptions
    weight_bank_expansion_factor: BankExpansionFactorOptions
    weight_generator_stack_independent_flag: bool
    weight_generator_stack_hidden_dim: int | None
    weight_generator_stack_layer_norm_position: LayerNormPositionOptions | None
    weight_generator_stack_normalization: NormalizationOptions | None = field(
        default=None, kw_only=True
    )
    weight_generator_stack_num_layers: int | None
    weight_generator_stack_activation: ActivationOptions | None
    weight_generator_stack_residual_connection_option: type[ResidualConfig] | None
    weight_generator_stack_residual_model_flag: bool = field(
        default=False, kw_only=True
    )
    weight_generator_stack_residual_block_size: int | None = field(
        default=None, kw_only=True
    )
    weight_generator_stack_residual_rms_norm_epsilon: float | None = field(
        default=None, kw_only=True
    )
    weight_generator_stack_dropout_probability: float | None
    weight_generator_stack_last_layer_bias_option: LastLayerBiasOptions | None
    weight_generator_stack_apply_output_postprocessing_flag: bool | None
    weight_generator_stack_bias_flag: bool | None
    bias_option_flag: bool
    bias_option: BiasOption | None
    bias_decay_option: type[DecayConfig] | None
    bias_decay_rate: float
    bias_decay_warmup_batches: int
    bias_bank_expansion_factor: BankExpansionFactorOptions
    bias_generator_stack_independent_flag: bool
    bias_generator_stack_hidden_dim: int | None
    bias_generator_stack_layer_norm_position: LayerNormPositionOptions | None
    bias_generator_stack_normalization: NormalizationOptions | None = field(
        default=None, kw_only=True
    )
    bias_generator_stack_num_layers: int | None
    bias_generator_stack_activation: ActivationOptions | None
    bias_generator_stack_residual_connection_option: type[ResidualConfig] | None
    bias_generator_stack_residual_model_flag: bool = field(default=False, kw_only=True)
    bias_generator_stack_residual_block_size: int | None = field(
        default=None, kw_only=True
    )
    bias_generator_stack_residual_rms_norm_epsilon: float | None = field(
        default=None, kw_only=True
    )
    bias_generator_stack_dropout_probability: float | None
    bias_generator_stack_last_layer_bias_option: LastLayerBiasOptions | None
    bias_generator_stack_apply_output_postprocessing_flag: bool | None
    bias_generator_stack_bias_flag: bool | None
    diagonal_option_flag: bool
    diagonal_option: type[DynamicDiagonalConfig] | None
    diagonal_output_activation: ActivationOptions = field(
        default=ActivationOptions.DISABLED, kw_only=True
    )
    diagonal_generator_stack_independent_flag: bool
    diagonal_generator_stack_hidden_dim: int | None
    diagonal_generator_stack_layer_norm_position: LayerNormPositionOptions | None
    diagonal_generator_stack_normalization: NormalizationOptions | None = field(
        default=None, kw_only=True
    )
    diagonal_generator_stack_num_layers: int | None
    diagonal_generator_stack_activation: ActivationOptions | None
    diagonal_generator_stack_residual_connection_option: type[ResidualConfig] | None
    diagonal_generator_stack_residual_model_flag: bool = field(
        default=False, kw_only=True
    )
    diagonal_generator_stack_residual_block_size: int | None = field(
        default=None, kw_only=True
    )
    diagonal_generator_stack_residual_rms_norm_epsilon: float | None = field(
        default=None, kw_only=True
    )
    diagonal_generator_stack_dropout_probability: float | None
    diagonal_generator_stack_last_layer_bias_option: LastLayerBiasOptions | None
    diagonal_generator_stack_apply_output_postprocessing_flag: bool | None
    diagonal_generator_stack_bias_flag: bool | None
    mask_option_flag: bool
    row_mask_option: type[AxisMaskConfig] | None
    mask_threshold: float
    mask_floor: float
    mask_transition_width: float
    mask_surrogate_scale: float
    mask_dimension_option: MaskDimensionOptions
    mask_generator_stack_independent_flag: bool
    mask_generator_stack_hidden_dim: int | None
    mask_generator_stack_layer_norm_position: LayerNormPositionOptions | None
    mask_generator_stack_normalization: NormalizationOptions | None = field(
        default=None, kw_only=True
    )
    mask_generator_stack_num_layers: int | None
    mask_generator_stack_activation: ActivationOptions | None
    mask_generator_stack_residual_connection_option: type[ResidualConfig] | None
    mask_generator_stack_residual_model_flag: bool = field(default=False, kw_only=True)
    mask_generator_stack_residual_block_size: int | None = field(
        default=None, kw_only=True
    )
    mask_generator_stack_residual_rms_norm_epsilon: float | None = field(
        default=None, kw_only=True
    )
    mask_generator_stack_dropout_probability: float | None
    mask_generator_stack_last_layer_bias_option: LastLayerBiasOptions | None
    mask_generator_stack_apply_output_postprocessing_flag: bool | None
    mask_generator_stack_bias_flag: bool | None
    expert_option: type[MixtureOfExpertsConfig]
    top_k: int
    num_experts: int
    capacity_factor: float
    dropped_token_behavior: DroppedTokenOptions
    weighted_parameters_flag: bool
    compute_expert_mixture_flag: bool
    weighting_position_option: ExpertWeightingPositionOptions
    routing_initialization_mode: RoutingInitializationMode
    sampler_threshold: float
    sampler_filter_above_threshold: bool
    sampler_num_topk_samples: int
    sampler_normalize_probabilities_flag: bool
    sampler_noisy_topk_flag: bool
    sampler_coefficient_of_variation_loss_weight: float
    sampler_switch_loss_weight: float
    sampler_zero_centred_loss_weight: float
    sampler_mutual_information_loss_weight: float
    router_noisy_topk_flag: bool
    router_stack_hidden_dim: int
    router_stack_num_layers: int
    router_stack_activation: ActivationOptions
    router_stack_residual_connection_option: type[ResidualConfig] | None
    router_stack_residual_model_flag: bool = field(default=False, kw_only=True)
    router_stack_residual_block_size: int | None = field(default=None, kw_only=True)
    router_stack_residual_rms_norm_epsilon: float | None = field(
        default=None, kw_only=True
    )
    router_stack_dropout_probability: float
    router_stack_layer_norm_position: LayerNormPositionOptions
    router_stack_normalization: NormalizationOptions = field(
        default=NormalizationOptions.RMS_NORM, kw_only=True
    )
    router_stack_last_layer_bias_option: LastLayerBiasOptions
    router_stack_apply_output_postprocessing_flag: bool
    router_bias_flag: bool
    expert_stack_hidden_dim: int
    expert_stack_num_layers: int
    expert_stack_activation: ActivationOptions
    expert_stack_dropout_probability: float
    expert_stack_layer_norm_position: LayerNormPositionOptions
    expert_stack_normalization: NormalizationOptions = field(
        default=NormalizationOptions.RMS_NORM, kw_only=True
    )
    expert_stack_residual_connection_option: type[ResidualConfig] | None
    expert_stack_residual_model_flag: bool = field(default=False, kw_only=True)
    expert_stack_residual_block_size: int | None = field(default=None, kw_only=True)
    expert_stack_residual_rms_norm_epsilon: float | None = field(
        default=None, kw_only=True
    )
    expert_stack_last_layer_bias_option: LastLayerBiasOptions
    expert_stack_apply_output_postprocessing_flag: bool
    expert_bias_flag: bool
    expert_stack_gate_flag: bool
    expert_gate_option: LayerGateOptions | None
    expert_gate_composition_option: type[GateCompositionConfig] | None = field(
        default=None, kw_only=True
    )
    expert_gate_activation: ActivationOptions | None
    expert_gate_stack_independent_flag: bool
    expert_gate_stack_hidden_dim: int | None
    expert_gate_stack_layer_norm_position: LayerNormPositionOptions | None
    expert_gate_stack_normalization: NormalizationOptions | None = field(
        default=None, kw_only=True
    )
    expert_gate_stack_num_layers: int | None
    expert_gate_stack_activation: ActivationOptions | None
    expert_gate_stack_residual_connection_option: type[ResidualConfig] | None
    expert_gate_stack_residual_model_flag: bool = field(default=False, kw_only=True)
    expert_gate_stack_residual_block_size: int | None = field(
        default=None, kw_only=True
    )
    expert_gate_stack_residual_rms_norm_epsilon: float | None = field(
        default=None, kw_only=True
    )
    expert_gate_stack_dropout_probability: float | None
    expert_gate_stack_last_layer_bias_option: LastLayerBiasOptions | None
    expert_gate_stack_apply_output_postprocessing_flag: bool | None
    expert_gate_stack_bias_flag: bool | None
    expert_stack_halting_flag: bool
    expert_halting_option: type[HaltingConfig]
    expert_halting_threshold: float
    expert_halting_dropout: float
    expert_halting_hidden_state_mode: HaltingHiddenStateModeOptions
    expert_halting_stack_independent_flag: bool
    expert_halting_stack_hidden_dim: int | None
    expert_halting_stack_layer_norm_position: LayerNormPositionOptions | None
    expert_halting_stack_normalization: NormalizationOptions | None = field(
        default=None, kw_only=True
    )
    expert_halting_stack_num_layers: int | None
    expert_halting_stack_activation: ActivationOptions | None
    expert_halting_stack_residual_connection_option: type[ResidualConfig] | None
    expert_halting_stack_residual_model_flag: bool = field(default=False, kw_only=True)
    expert_halting_stack_residual_block_size: int | None = field(
        default=None, kw_only=True
    )
    expert_halting_stack_residual_rms_norm_epsilon: float | None = field(
        default=None, kw_only=True
    )
    expert_halting_stack_dropout_probability: float | None
    expert_halting_stack_last_layer_bias_option: LastLayerBiasOptions | None
    expert_halting_stack_apply_output_postprocessing_flag: bool | None
    expert_halting_stack_bias_flag: bool | None
    expert_memory_flag: bool
    expert_memory_option: type[DynamicMemoryConfig]
    expert_memory_position_option: MemoryPositionOptions
    expert_memory_test_time_training_learning_rate: float | None
    expert_memory_num_memory_slots: int = field(default=4, kw_only=True)
    expert_memory_test_time_training_num_inner_steps: int | None
    expert_memory_stack_independent_flag: bool
    expert_memory_stack_hidden_dim: int | None
    expert_memory_stack_layer_norm_position: LayerNormPositionOptions | None
    expert_memory_stack_normalization: NormalizationOptions | None = field(
        default=None, kw_only=True
    )
    expert_memory_stack_num_layers: int | None
    expert_memory_stack_activation: ActivationOptions | None
    expert_memory_stack_residual_connection_option: type[ResidualConfig] | None
    expert_memory_stack_residual_model_flag: bool = field(default=False, kw_only=True)
    expert_memory_stack_residual_block_size: int | None = field(
        default=None, kw_only=True
    )
    expert_memory_stack_residual_rms_norm_epsilon: float | None = field(
        default=None, kw_only=True
    )
    expert_memory_stack_dropout_probability: float | None
    expert_memory_stack_last_layer_bias_option: LastLayerBiasOptions | None
    expert_memory_stack_apply_output_postprocessing_flag: bool | None
    expert_memory_stack_bias_flag: bool | None
    expert_recurrent_flag: bool
    expert_recurrent_max_steps: int
    expert_recurrent_layer_norm_position: LayerNormPositionOptions
    expert_recurrent_normalization: NormalizationOptions = field(
        default=NormalizationOptions.LAYER_NORM, kw_only=True
    )
    expert_recurrent_residual_connection_option: type[ResidualConfig] | None
    expert_recurrent_residual_model_flag: bool = field(default=False, kw_only=True)
    expert_recurrent_residual_block_size: int | None = field(default=None, kw_only=True)
    expert_recurrent_residual_rms_norm_epsilon: float | None = field(
        default=None, kw_only=True
    )
    expert_recurrent_stack_gate_flag: bool
    expert_recurrent_gate_option: LayerGateOptions | None
    expert_recurrent_gate_composition_option: type[GateCompositionConfig] | None = (
        field(default=None, kw_only=True)
    )
    expert_recurrent_gate_activation: ActivationOptions | None
    expert_recurrent_gate_stack_independent_flag: bool
    expert_recurrent_gate_stack_hidden_dim: int | None
    expert_recurrent_gate_stack_layer_norm_position: LayerNormPositionOptions | None
    expert_recurrent_gate_stack_normalization: NormalizationOptions | None = field(
        default=None, kw_only=True
    )
    expert_recurrent_gate_stack_num_layers: int | None
    expert_recurrent_gate_stack_activation: ActivationOptions | None
    expert_recurrent_gate_stack_residual_connection_option: type[ResidualConfig] | None
    expert_recurrent_gate_stack_residual_model_flag: bool = field(
        default=False, kw_only=True
    )
    expert_recurrent_gate_stack_residual_block_size: int | None = field(
        default=None, kw_only=True
    )
    expert_recurrent_gate_stack_residual_rms_norm_epsilon: float | None = field(
        default=None, kw_only=True
    )
    expert_recurrent_gate_stack_dropout_probability: float | None
    expert_recurrent_gate_stack_last_layer_bias_option: LastLayerBiasOptions | None
    expert_recurrent_gate_stack_apply_output_postprocessing_flag: bool | None
    expert_recurrent_gate_stack_bias_flag: bool | None
    expert_recurrent_stack_halting_flag: bool
    expert_recurrent_halting_option: type[HaltingConfig]
    expert_recurrent_halting_threshold: float
    expert_recurrent_halting_dropout: float
    expert_recurrent_halting_hidden_state_mode: HaltingHiddenStateModeOptions
    expert_recurrent_halting_stack_independent_flag: bool
    expert_recurrent_halting_stack_hidden_dim: int | None
    expert_recurrent_halting_stack_layer_norm_position: LayerNormPositionOptions | None
    expert_recurrent_halting_stack_normalization: NormalizationOptions | None = field(
        default=None, kw_only=True
    )
    expert_recurrent_halting_stack_num_layers: int | None
    expert_recurrent_halting_stack_activation: ActivationOptions | None
    expert_recurrent_halting_stack_residual_connection_option: (
        type[ResidualConfig] | None
    )
    expert_recurrent_halting_stack_residual_model_flag: bool = field(
        default=False, kw_only=True
    )
    expert_recurrent_halting_stack_residual_block_size: int | None = field(
        default=None, kw_only=True
    )
    expert_recurrent_halting_stack_residual_rms_norm_epsilon: float | None = field(
        default=None, kw_only=True
    )
    expert_recurrent_halting_stack_dropout_probability: float | None
    expert_recurrent_halting_stack_last_layer_bias_option: LastLayerBiasOptions | None
    expert_recurrent_halting_stack_apply_output_postprocessing_flag: bool | None
    expert_recurrent_halting_stack_bias_flag: bool | None
    weight_normalization_learnable_scale_flag: bool = False
    weight_share_generator_flag: bool = False

    def __post_init__(self) -> None:
        SETTINGS_VALIDATION.dimensions(self)
        if self.hierarchical_masked_word_flag:
            SETTINGS_VALIDATION.positive_integer(
                "sequence_length", self.sequence_length
            )
        SETTINGS_VALIDATION.flat_stack_controls(self)
        for flag, option in (
            ("weight_option_flag", "weight_option"),
            ("bias_option_flag", "bias_option"),
            ("diagonal_option_flag", "diagonal_option"),
            ("mask_option_flag", "row_mask_option"),
        ):
            if getattr(self, flag) and getattr(self, option) is None:
                raise ValueError(f"{option} must be set when {flag} is True")


__all__ = ["RuntimeOptions"]


class PresetValues(TypedDict, total=False):
    diagonal_option_flag: bool
    layer_norm_position: LayerNormPositionOptions
    memory_flag: bool
    recurrent_flag: bool
    recurrent_stack_gate_flag: bool
    sampler_normalize_probabilities_flag: bool
    sampler_switch_loss_weight: float
    stack_gate_flag: bool
    stack_halting_flag: bool
    expert_option: type[MixtureOfExpertsConfig]
    top_k: int
