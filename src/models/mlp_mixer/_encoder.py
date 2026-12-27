from __future__ import annotations

from collections.abc import Callable
from typing import Final, Protocol, TypeVar, cast

from emperor.attention import AttentionSourceMemoryConfig, MixerAttentionConfig
from emperor.config import ConfigBase
from emperor.experts import MixtureOfExpertsModelConfig, SoftMixtureOfExpertsConfig
from emperor.layers import (
    ActivationOptions,
    LastLayerBiasOptions,
    LayerConfig,
    LayerNormPositionOptions,
    LayerStackConfig,
    NormalizationOptions,
    RecurrentCompositionConfig,
    ResidualConfig,
)
from emperor.linears import LinearLayerConfig
from emperor.memory import (
    DynamicMemoryConfig,
)
from emperor.neuron import NeuronClusterConfig
from emperor.transformer import (
    FeedForwardConfig,
    SoftMoEStackBuilder,
    TransformerEncoderBlockLayerConfig,
    TransformerEncoderLayerConfig,
)
from models import _sequence_expansion
from models._cluster_config import ClusterOptions, build_position_preserving_cluster
from models._image_patches import image_token_counts
from models.mlp_mixer._attention import TokenMixerOptions
from models.mlp_mixer._component_factory import BuildResidual
from models.mlp_mixer._settings import ImageReadout


class _ImageGrid(Protocol):
    image_height: Final[int]
    image_patch_size: Final[int]
    image_patch_stride: Final[int | None]
    image_readout: Final[ImageReadout]


class _OutputSettings(Protocol):
    hidden_dim: Final[int]
    output_bias_flag: Final[bool]
    output_dim: Final[int]


class _EncoderSettings(Protocol):
    batch_size: Final[int]
    hidden_dim: Final[int]
    layer_norm_position: Final[LayerNormPositionOptions]
    mixer_residual_block_size: Final[int | None]
    mixer_residual_connection_option: Final[type[ResidualConfig]]
    mixer_residual_model_flag: Final[bool]
    mixer_residual_rms_norm_epsilon: Final[float | None]
    normalization: Final[NormalizationOptions]
    soft_moe_config: Final[SoftMixtureOfExpertsConfig | None]
    stack_apply_output_postprocessing_flag: Final[bool]
    stack_dropout_probability: Final[float]
    stack_last_layer_bias_option: Final[LastLayerBiasOptions]
    stack_num_layers: Final[int]
    stack_residual_block_size: Final[int | None]
    stack_residual_connection_option: Final[type[ResidualConfig] | None]
    stack_residual_model_flag: Final[bool]
    stack_residual_rms_norm_epsilon: Final[float | None]
    token_mixer_soft_moe_config: Final[SoftMixtureOfExpertsConfig | None]
    token_mixer_source_memory_flag: Final[bool]
    token_mixer_source_memory_test_time_training_learning_rate: Final[float | None]
    token_mixer_source_memory_test_time_training_num_inner_steps: Final[int | None]

    def build_token_mixer_source_memory(
        self,
        template_source: ConfigBase,
        per_token_memory: Callable[[], DynamicMemoryConfig | None],
        test_time_training: bool,
    ) -> DynamicMemoryConfig | AttentionSourceMemoryConfig | None: ...


_Settings = TypeVar("_Settings", bound=_EncoderSettings)


def configure_encoder(
    stage: ConfigBase,
    width: int,
    options: ClusterOptions | None,
    *,
    sequence_length: int,
    fixed_image: bool,
) -> LayerStackConfig | RecurrentCompositionConfig | NeuronClusterConfig:
    if fixed_image:
        stage = _sequence_expansion.with_expansion_attention_capacity(
            stage, sequence_length
        )
    if options is not None:
        return build_position_preserving_cluster(
            stage,
            width,
            options,
            sequence_length=sequence_length,
            fixed_image=fixed_image,
        )
    if not isinstance(stage, (LayerStackConfig, RecurrentCompositionConfig)):
        raise TypeError("Mixer requires an encoder stack or recurrent composition.")
    return stage


def patch_sequence_length(runtime: _ImageGrid) -> int:
    _, sequence_length = image_token_counts(
        runtime.image_height,
        runtime.image_patch_size,
        runtime.image_patch_stride,
        class_token_flag=runtime.image_readout == ImageReadout.CLS,
    )
    return sequence_length


def build_token_attention(
    runtime: _Settings,
    tokens: int,
    *,
    build_token_model: Callable[[_Settings, int], ConfigBase],
    build_source_memory: Callable[[_Settings], DynamicMemoryConfig | None],
) -> MixerAttentionConfig:
    token_mixing_model_config = build_token_model(runtime, tokens)
    token_mixing_config = SoftMoEStackBuilder(
        runtime.token_mixer_soft_moe_config,
        tokens,
    ).build(token_mixing_model_config)
    if not isinstance(
        token_mixing_config,
        (LayerStackConfig, MixtureOfExpertsModelConfig, RecurrentCompositionConfig),
    ):
        raise TypeError(
            "Mixer attention requires a stack, expert model or recurrent composition."
        )
    source_memory_config = None
    if runtime.token_mixer_source_memory_flag:
        source_memory_config = runtime.build_token_mixer_source_memory(
            token_mixing_config,
            lambda: build_source_memory(runtime),
            test_time_training=(
                runtime.token_mixer_source_memory_test_time_training_learning_rate
                is not None
                or runtime.token_mixer_source_memory_test_time_training_num_inner_steps
                is not None
            ),
        )
    return MixerAttentionConfig(
        embedding_dim=runtime.hidden_dim,
        sequence_length=tokens,
        batch_first_flag=True,
        mixing_model_config=token_mixing_config,
        source_memory_config=source_memory_config,
        per_sample_routing_flag=(
            True
            if runtime.token_mixer_soft_moe_config is None
            and getattr(runtime, "capacity_factor", 0)
            else None
        ),
    )


def build_encoder_stack(
    runtime: _Settings,
    tokens: int,
    *,
    build_residual: BuildResidual[_Settings],
    build_attention: Callable[[_Settings, int], MixerAttentionConfig],
    build_channel_model: Callable[[_Settings], ConfigBase],
) -> LayerStackConfig:
    mixer_residual_config = build_residual(
        runtime,
        runtime.mixer_residual_connection_option,
        runtime.mixer_residual_model_flag,
        residual_block_size=runtime.mixer_residual_block_size,
        residual_rms_norm_epsilon=runtime.mixer_residual_rms_norm_epsilon,
    )
    attention_config = cast(TokenMixerOptions, runtime).select_token_mixer(
        build_attention(runtime, tokens),
        runtime.batch_size,
        soft_routing=runtime.token_mixer_soft_moe_config is not None,
    )
    channel_mixing_model_config = build_channel_model(runtime)
    channel_stack_config = SoftMoEStackBuilder(
        runtime.soft_moe_config,
        runtime.hidden_dim,
    ).build(channel_mixing_model_config)
    feed_forward_config = FeedForwardConfig(
        input_dim=runtime.hidden_dim,
        output_dim=runtime.hidden_dim,
        stack_config=cast(
            LayerStackConfig | RecurrentCompositionConfig | MixtureOfExpertsModelConfig,
            channel_stack_config,
        ),
    )
    mixer_layer = TransformerEncoderLayerConfig(
        embedding_dim=runtime.hidden_dim,
        layer_norm_position=runtime.layer_norm_position,
        normalization=runtime.normalization,
        dropout_probability=runtime.stack_dropout_probability,
        residual_config=mixer_residual_config,
        attention_config=attention_config,
        feed_forward_config=feed_forward_config,
    )
    sequence_expansion_config = _sequence_expansion.build_sequence_expansion_config(
        cast(_sequence_expansion.SequenceExpansionOptions, runtime), runtime.hidden_dim
    )
    block_residual_config = build_residual(
        runtime,
        runtime.stack_residual_connection_option,
        runtime.stack_residual_model_flag,
        residual_block_size=runtime.stack_residual_block_size,
        residual_rms_norm_epsilon=runtime.stack_residual_rms_norm_epsilon,
    )
    block_layer = TransformerEncoderBlockLayerConfig(
        sequence_expansion_config=sequence_expansion_config,
        activation=ActivationOptions.DISABLED,
        residual_config=block_residual_config,
        dropout_probability=0.0,
        layer_norm_position=LayerNormPositionOptions.DISABLED,
        normalization=NormalizationOptions.RMS_NORM,
        gate_config=None,
        halting_config=None,
        memory_config=None,
        layer_model_config=mixer_layer,
    )
    stack = LayerStackConfig(
        input_dim=runtime.hidden_dim,
        hidden_dim=runtime.hidden_dim,
        output_dim=runtime.hidden_dim,
        num_layers=runtime.stack_num_layers,
        apply_output_postprocessing_flag=runtime.stack_apply_output_postprocessing_flag,
        last_layer_bias_option=runtime.stack_last_layer_bias_option,
        shared_gate_config=None,
        shared_halting_config=None,
        shared_memory_config=None,
        layer_config=block_layer,
    )
    return stack


def output_config(runtime: _OutputSettings) -> LayerConfig:
    linear_layer_config = LinearLayerConfig(bias_flag=runtime.output_bias_flag)
    return LayerConfig(
        input_dim=runtime.hidden_dim,
        output_dim=runtime.output_dim,
        activation=ActivationOptions.DISABLED,
        residual_config=None,
        dropout_probability=0.0,
        layer_norm_position=LayerNormPositionOptions.DISABLED,
        normalization=NormalizationOptions.RMS_NORM,
        gate_config=None,
        halting_config=None,
        memory_config=None,
        layer_model_config=linear_layer_config,
    )
