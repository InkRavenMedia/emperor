from dataclasses import replace

from emperor.augmentations.adaptive_parameters import (
    AdaptiveLinearLayerConfig,
    MatrixWeightsMixtureConfig,
)
from emperor.config import ConfigBase
from emperor.halting import HaltingHiddenStateModeOptions, StickBreakingConfig
from emperor.layers import (
    ActivationOptions,
    AttentionResidualConfig,
    LastLayerBiasOptions,
    LayerConfig,
    LayerNormPositionOptions,
    LayerStackConfig,
    NormalizationOptions,
    RecurrentCompressionConfig,
    RecurrentLayerConfig,
)
from emperor.linears import LinearLayerConfig
from emperor.neuron import (
    AxonsConfig,
    NeuronClusterConfig,
    NeuronConfig,
    NucleusConfig,
    TerminalConfig,
    TerminalConnectionShapeOptions,
)
from emperor.sampler import RouterConfig, SamplerConfig
from emperor.transformer import TransformerEncoderLayerConfig

from .runtime_options import ClusterOptions


def _projection(
    width: int,
    outputs: int,
    last_bias: LastLayerBiasOptions = LastLayerBiasOptions.DEFAULT,
) -> LayerStackConfig:
    layer_model_config = LinearLayerConfig(bias_flag=True)
    layer_config = LayerConfig(
        activation=ActivationOptions.DISABLED,
        dropout_probability=0.0,
        layer_norm_position=LayerNormPositionOptions.DISABLED,
        normalization=NormalizationOptions.RMS_NORM,
        layer_model_config=layer_model_config,
    )
    return LayerStackConfig(
        input_dim=width,
        hidden_dim=width,
        output_dim=outputs,
        num_layers=1,
        last_layer_bias_option=last_bias,
        apply_output_postprocessing_flag=False,
        layer_config=layer_config,
    )


def adaptive_router_template(
    encoder: LayerStackConfig | RecurrentLayerConfig,
) -> LayerStackConfig:
    encoder_stack = encoder
    if isinstance(encoder, RecurrentLayerConfig):
        encoder_stack = encoder.block_config
    assert isinstance(encoder_stack, LayerStackConfig)
    encoder_layer = encoder_stack.layer_config.layer_model_config
    assert isinstance(encoder_layer, TransformerEncoderLayerConfig)
    projection = encoder_layer.attention_config.projection_model_config
    if not isinstance(projection, LayerStackConfig):
        raise ValueError(
            "cluster_adaptive_router_flag requires an attention projection layer stack"
        )
    return projection


def _adaptive_projection(template: LayerStackConfig, outputs: int) -> LayerStackConfig:
    linear = template.layer_config.layer_model_config
    if isinstance(linear, AdaptiveLinearLayerConfig):
        augmentation = linear.adaptive_augmentation_config
        if augmentation is not None and isinstance(
            augmentation.weight_config, MatrixWeightsMixtureConfig
        ):
            # Cluster routers receive one pooled vector per image.
            augmentation = replace(
                augmentation, output_dim=outputs, grouping_config=None
            )
            linear = replace(
                linear, output_dim=outputs, adaptive_augmentation_config=augmentation
            )
            return replace(
                template,
                output_dim=outputs,
                layer_config=replace(template.layer_config, layer_model_config=linear),
            )
    raise ValueError(
        "cluster_adaptive_router_flag requires MatrixWeightsMixtureConfig "
        "in the encoder attention projection"
    )


def _routing_sampler(
    width: int, outputs: int, top_k: int, template: LayerStackConfig | None
) -> SamplerConfig:
    model_config = (
        _projection(width, outputs)
        if template is None
        else _adaptive_projection(template, outputs)
    )
    router_config = RouterConfig(
        input_dim=width,
        num_experts=outputs,
        noisy_topk_flag=False,
        model_config=model_config,
    )
    return SamplerConfig(
        num_experts=outputs,
        top_k=top_k,
        threshold=0.0,
        filter_above_threshold=False,
        num_topk_samples=0,
        normalize_probabilities_flag=top_k > 1,
        noisy_topk_flag=False,
        coefficient_of_variation_loss_weight=0.0,
        switch_loss_weight=0.0,
        zero_centred_loss_weight=0.0,
        mutual_information_loss_weight=0.0,
        router_config=router_config,
    )


def build_cluster_config(
    encoder: ConfigBase,
    width: int,
    options: ClusterOptions,
    *,
    router_template: LayerStackConfig | None = None,
) -> NeuronClusterConfig:
    xy_range = options.terminal_xy_axis_range
    z_range = options.terminal_z_axis_range
    connections = (2 * xy_range.value + 1) ** 2 * (2 * z_range.value + 1)
    terminal_sampler = _routing_sampler(
        width, connections, options.terminal_top_k, router_template
    )
    entry_sampler = None
    if router_template is not None:
        initial_x = options.initial_x_axis_total_neurons or options.x_axis_total_neurons
        initial_y = options.initial_y_axis_total_neurons or options.y_axis_total_neurons
        entry_count = initial_x * initial_y
        entry_sampler = _routing_sampler(
            width,
            entry_count,
            min(options.terminal_top_k, entry_count),
            router_template,
        )
    halting = None
    if options.halting_flag:
        halting_gate_config = _projection(width, 2, LastLayerBiasOptions.DISABLED)
        halting = StickBreakingConfig(
            input_dim=width,
            threshold=options.halting_threshold,
            hidden_state_mode=HaltingHiddenStateModeOptions.RAW,
            dropout_probability=0.0,
            min_steps=options.halting_min_steps,
            ponder_cost_weight=options.halting_ponder_cost_weight,
            halting_gate_config=halting_gate_config,
        )
    nucleus_config = NucleusConfig(model_config=encoder)
    axons_config = AxonsConfig()
    sequence_residual_config = None
    if options.attention_residual_flag:
        sequence_residual_config = AttentionResidualConfig(
            residual_dim=width, block_size=1, rms_norm_epsilon=1e-06
        )
    terminal_config = TerminalConfig(
        input_dim=width,
        connection_shape=TerminalConnectionShapeOptions.BOX,
        xy_axis_range=xy_range,
        z_axis_range=z_range,
        sampler_config=terminal_sampler,
    )
    neuron_config = NeuronConfig(
        nucleus_config=nucleus_config,
        axons_config=axons_config,
        sequence_compression_config=(
            RecurrentCompressionConfig(
                input_dim=width, max_slots=options.nucleus_compression_slots
            )
            if options.nucleus_compression_flag
            else None
        ),
        sequence_residual_config=sequence_residual_config,
        terminal_config=terminal_config,
    )
    return NeuronClusterConfig(
        sequence_routing_mode=options.routing_mode,
        routing_balance_loss_weight=options.routing_balance_loss_weight,
        x_axis_total_neurons=options.x_axis_total_neurons,
        y_axis_total_neurons=options.y_axis_total_neurons,
        z_axis_total_neurons=options.z_axis_total_neurons,
        initial_x_axis_total_neurons=options.initial_x_axis_total_neurons,
        initial_y_axis_total_neurons=options.initial_y_axis_total_neurons,
        initial_z_axis_total_neurons=options.initial_z_axis_total_neurons,
        max_steps=options.max_steps,
        halting_config=halting,
        entry_sampler_config=entry_sampler,
        growth_threshold=options.growth_threshold,
        growth_warmup_steps=options.growth_warmup_steps,
        pruning_threshold=options.pruning_threshold,
        neuron_config=neuron_config,
    )
