from __future__ import annotations

from dataclasses import replace
from functools import partial
from typing import Literal, overload

from emperor.attention import AttentionVariants
from emperor.experts import (
    MixtureOfExpertsLayerConfig,
    MixtureOfExpertsModelConfig,
    SoftMixtureOfExpertsConfig,
    SparseTopKMixtureOfExpertsConfig,
)
from emperor.layers import (
    ActivationOptions,
    AdditiveResidualConfig,
    LayerConfig,
    LayerNormPositionOptions,
    LayerStackConfig,
    NormalizationOptions,
)
from emperor.sampler import RouterConfig, SamplerConfig
from emperor.transformer import (
    DisabledSelfAttentionConfig,
    FeedForwardConfig,
    TransformerDecoderBlockLayerConfig,
    TransformerDecoderLayerConfig,
    TransformerEncoderBlockLayerConfig,
    TransformerEncoderLayerConfig,
)
from models import _attention_source_memory as _source_memory
from models import _sequence_expansion
from models._attention_options import disabled_self_attention
from models._expert_mixture import build_expert_mixture, token_routing_width
from models._residual_stack import residual_source_from_settings
from models.transformer._attention import translation_attention, use_sparse_attention
from models.transformer._experiment_builder import (
    assemble_experiment,
    expanded_stacks,
    position_builder,
)
from models.transformer._stack import (
    build_controlled_stack,
    plain_projection_stack,
    wrap_recurrent_stack,
)
from models.transformer._stack import build_gate as _gate

from ._residual import (
    ResidualStackSource,
    build_residual_config,
    resolve_residual_stack_options,
)
from ._transformer_submodule import (
    configure_transformer_submodule,
)
from .experiment_config import ExperimentConfig
from .runtime_options import (
    ExpertOptions,
    RuntimeOptions,
    TransformerAttentionOptions,
    TransformerFeedForwardOptions,
    TransformerStackOptions,
)


def _sampler(
    runtime: RuntimeOptions,
    input_dim: int,
    options: ExpertOptions,
) -> SamplerConfig:
    model_config = _projection_stack(runtime, options.router_path_options)
    router = RouterConfig(
        input_dim=input_dim,
        num_experts=options.num_experts,
        noisy_topk_flag=options.router_noisy_topk_flag,
        model_config=model_config,
    )
    return SamplerConfig(
        top_k=token_routing_width(options),
        threshold=options.sampler_threshold,
        filter_above_threshold=options.sampler_filter_above_threshold,
        num_topk_samples=options.sampler_num_topk_samples,
        normalize_probabilities_flag=options.normalize_probabilities_flag,
        noisy_topk_flag=options.sampler_noisy_topk_flag,
        num_experts=options.num_experts,
        coefficient_of_variation_loss_weight=(
            options.coefficient_of_variation_loss_weight
        ),
        switch_loss_weight=options.switch_loss_weight,
        zero_centred_loss_weight=options.zero_centred_loss_weight,
        mutual_information_loss_weight=options.mutual_information_loss_weight,
        router_config=router,
    )


def _experts_config(
    runtime: RuntimeOptions,
    input_dim: int,
    output_dim: int,
    options: ExpertOptions,
    *,
    bias_flag: bool = True,
):
    path = options.expert_path_options
    expert_stack = replace(
        path.stack_options, bias_flag=bias_flag and path.stack_options.bias_flag
    )
    sampler_config = None
    if options.expert_option is not SoftMixtureOfExpertsConfig:
        sampler_config = _sampler(runtime, input_dim, options)
    expert_model_config = _projection_stack(
        runtime,
        replace(path, stack_options=expert_stack),
    )
    return build_expert_mixture(
        options,
        input_dim=input_dim,
        output_dim=output_dim,
        sampler_config=sampler_config,
        expert_model_config=expert_model_config,
        slots_per_expert=options.slots_per_expert,
    )


def _residual_stack(runtime: RuntimeOptions):
    return resolve_residual_stack_options(
        residual_source_from_settings(runtime, ResidualStackSource),
        runtime.encoder_attention_options.stack_options,
    )


def _projection_stack(
    runtime: RuntimeOptions,
    options: TransformerAttentionOptions,
):
    stack_options = options.stack_options
    residual_stack_options = _residual_stack(runtime)
    stack = plain_projection_stack(stack_options, residual_stack_options)
    return configure_transformer_submodule(
        stack,
        control_stack=stack,
        path_options=options,
        model_dim=runtime.model_dim,
        residual_stack_options=residual_stack_options,
    )


@overload
def _attention(
    runtime: RuntimeOptions,
    attention_options: TransformerAttentionOptions,
    *,
    target_length: int,
    source_length: int,
    causal: bool,
    self_attention: Literal[True],
) -> AttentionVariants.SelfProcessing | DisabledSelfAttentionConfig: ...


@overload
def _attention(
    runtime: RuntimeOptions,
    attention_options: TransformerAttentionOptions,
    *,
    target_length: int,
    source_length: int,
    causal: bool,
    self_attention: Literal[False],
) -> AttentionVariants.Cross: ...


def _attention(
    runtime: RuntimeOptions,
    attention_options: TransformerAttentionOptions,
    *,
    target_length: int,
    source_length: int,
    causal: bool,
    self_attention: bool,
) -> (
    AttentionVariants.SelfProcessing
    | DisabledSelfAttentionConfig
    | AttentionVariants.Cross
):
    if self_attention:
        disabled = disabled_self_attention(attention_options, causal=causal)
        if disabled is not None:
            return disabled
    if attention_options.source_memory_flag and not self_attention:
        raise ValueError(
            "Source memory is supported only for self-attention, not decoder cross-attention."
        )
    experts = runtime.attention_expert_options
    use_experts = use_sparse_attention(
        attention_options, self_attention, experts.use_kv_expert_models_flag
    )
    source_memory_config = _source_memory.build_source_memory_config(attention_options)
    experts_config = (
        _experts_config(
            runtime,
            runtime.model_dim,
            runtime.model_dim,
            experts,
        )
        if use_experts
        else None
    )
    use_kv_expert_models = (
        use_experts
        and self_attention
        and experts.use_kv_expert_models_flag is not False
    )
    if experts_config is not None and not isinstance(
        experts_config, SparseTopKMixtureOfExpertsConfig
    ):
        raise ValueError("Transformer attention requires sparse Top-K experts.")
    projection_model_config = None
    if not use_kv_expert_models:
        projection_model_config = _projection_stack(runtime, attention_options)
    return translation_attention(
        runtime,
        attention_options,
        target_length=target_length,
        source_length=source_length,
        causal=causal,
        self_attention=self_attention,
        projection=projection_model_config,
        source_memory=source_memory_config,
        experts=experts_config,
        use_kv_expert_models=use_kv_expert_models,
    )


def _expert_feed_forward(
    runtime: RuntimeOptions, ff_options: TransformerFeedForwardOptions
):
    options = runtime.feed_forward_expert_options
    stack_options = ff_options.stack_options
    leaf = _experts_config(
        runtime,
        runtime.model_dim,
        runtime.model_dim,
        options,
        bias_flag=stack_options.bias_flag,
    )
    residual_stack_options = _residual_stack(runtime)
    residual_config = build_residual_config(
        stack_options.residual_connection_option,
        stack_options.residual_model_flag,
        residual_stack_options,
        residual_block_size=stack_options.residual_block_size,
        residual_rms_norm_epsilon=stack_options.residual_rms_norm_epsilon,
    )
    layer_config = MixtureOfExpertsLayerConfig(
        activation=stack_options.activation,
        residual_config=residual_config,
        dropout_probability=stack_options.dropout_probability,
        layer_norm_position=stack_options.layer_norm_position,
        normalization=stack_options.normalization,
        gate_config=None,
        halting_config=None,
        memory_config=None,
        layer_model_config=leaf,
    )
    stack = LayerStackConfig(
        input_dim=runtime.model_dim,
        hidden_dim=stack_options.hidden_dim,
        output_dim=runtime.model_dim,
        num_layers=stack_options.num_layers,
        apply_output_postprocessing_flag=(
            stack_options.apply_output_postprocessing_flag
        ),
        last_layer_bias_option=stack_options.last_layer_bias_option,
        shared_gate_config=None,
        shared_halting_config=None,
        shared_memory_config=None,
        layer_config=layer_config,
    )
    model = MixtureOfExpertsModelConfig(
        input_dim=runtime.model_dim,
        output_dim=runtime.model_dim,
        stack_config=stack,
    )
    configured = configure_transformer_submodule(
        model,
        control_stack=stack,
        path_options=ff_options,
        model_dim=runtime.model_dim,
        residual_stack_options=residual_stack_options,
    )
    return FeedForwardConfig(
        input_dim=runtime.model_dim,
        output_dim=runtime.model_dim,
        stack_config=configured,
    )


def _controlled_stack(
    runtime: RuntimeOptions, options: TransformerStackOptions, layer_config: LayerConfig
):
    return build_controlled_stack(
        runtime,
        options,
        layer_config,
        resolve_residual_stack=_residual_stack,
        wrap_recurrent=partial(wrap_recurrent_stack, runtime, options),
    )


def _encoder(runtime: RuntimeOptions):
    options = runtime.encoder_options
    residual_config = AdditiveResidualConfig()
    attention_config = _attention(
        runtime,
        runtime.encoder_attention_options,
        target_length=runtime.source_sequence_length,
        source_length=runtime.source_sequence_length,
        causal=False,
        self_attention=True,
    )
    feed_forward_config = _expert_feed_forward(
        runtime, runtime.encoder_feed_forward_options
    )
    inner = TransformerEncoderLayerConfig(
        embedding_dim=runtime.model_dim,
        layer_norm_position=options.layer_norm_position,
        normalization=options.normalization,
        dropout_probability=runtime.dropout_probability,
        residual_config=residual_config,
        attention_config=attention_config,
        feed_forward_config=feed_forward_config,
    )
    residual_stack_options = _residual_stack(runtime)
    encoder_residual_config = build_residual_config(
        options.stack_residual_connection_option,
        options.stack_residual_model_flag,
        residual_stack_options,
        residual_block_size=options.stack_residual_block_size,
        residual_rms_norm_epsilon=options.stack_residual_rms_norm_epsilon,
    )
    gate_config = _gate(
        runtime.model_dim,
        options.stack_gate_flag,
        composition_option=options.gate_composition_option,
    )
    sequence_expansion_config = _sequence_expansion.build_sequence_expansion_config(
        options, runtime.model_dim
    )
    layer = TransformerEncoderBlockLayerConfig(
        input_dim=runtime.model_dim,
        output_dim=runtime.model_dim,
        activation=ActivationOptions.DISABLED,
        residual_config=encoder_residual_config,
        dropout_probability=0.0,
        layer_norm_position=LayerNormPositionOptions.DISABLED,
        normalization=NormalizationOptions.RMS_NORM,
        gate_config=gate_config,
        memory_config=None,
        layer_model_config=inner,
        sequence_expansion_config=sequence_expansion_config,
    ).use_gate_defaults()
    return _controlled_stack(runtime, options, layer)


def _decoder(runtime: RuntimeOptions):
    options = runtime.decoder_options
    residual_config = AdditiveResidualConfig()
    self_attention_config = _attention(
        runtime,
        runtime.decoder_self_attention_options,
        target_length=runtime.target_sequence_length,
        source_length=runtime.target_sequence_length,
        causal=True,
        self_attention=True,
    )
    cross_attention_config = _attention(
        runtime,
        runtime.decoder_cross_attention_options,
        target_length=runtime.target_sequence_length,
        source_length=runtime.source_sequence_length,
        causal=False,
        self_attention=False,
    )
    feed_forward_config = _expert_feed_forward(
        runtime, runtime.decoder_feed_forward_options
    )
    inner = TransformerDecoderLayerConfig(
        embedding_dim=runtime.model_dim,
        layer_norm_position=options.layer_norm_position,
        normalization=options.normalization,
        dropout_probability=runtime.dropout_probability,
        residual_config=residual_config,
        self_attention_config=self_attention_config,
        cross_attention_config=cross_attention_config,
        feed_forward_config=feed_forward_config,
    )
    residual_stack_options = _residual_stack(runtime)
    decoder_residual_config = build_residual_config(
        options.stack_residual_connection_option,
        options.stack_residual_model_flag,
        residual_stack_options,
        residual_block_size=options.stack_residual_block_size,
        residual_rms_norm_epsilon=options.stack_residual_rms_norm_epsilon,
    )
    gate_config = _gate(
        runtime.model_dim,
        options.stack_gate_flag,
        composition_option=options.gate_composition_option,
    )
    sequence_expansion_config = _sequence_expansion.build_sequence_expansion_config(
        options, runtime.model_dim
    )
    layer = TransformerDecoderBlockLayerConfig(
        input_dim=runtime.model_dim,
        output_dim=runtime.model_dim,
        activation=ActivationOptions.DISABLED,
        residual_config=decoder_residual_config,
        dropout_probability=0.0,
        layer_norm_position=LayerNormPositionOptions.DISABLED,
        normalization=NormalizationOptions.RMS_NORM,
        gate_config=gate_config,
        memory_config=None,
        layer_model_config=inner,
        sequence_expansion_config=sequence_expansion_config,
    ).use_gate_defaults()
    return _controlled_stack(runtime, options, layer)


def build_experiment_config(runtime: RuntimeOptions) -> ExperimentConfig:
    build_position = position_builder(runtime)
    encoder, decoder = expanded_stacks(runtime, _encoder, _decoder)
    source_position = build_position(runtime.source_sequence_length)
    target_position = build_position(runtime.target_sequence_length)
    return assemble_experiment(
        runtime, ExperimentConfig, encoder, decoder, source_position, target_position
    )
