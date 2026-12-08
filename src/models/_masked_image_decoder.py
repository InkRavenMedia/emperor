"""Resolve the native adaptive projection for masked-pixel reconstruction."""

from dataclasses import replace

from emperor.attention import MultiHeadAttentionConfig
from emperor.augmentations.adaptive_parameters import (
    AdaptiveLinearLayerConfig,
    AdaptiveParameterAugmentationConfig,
    DynamicBiasConfig,
    GeneratorDynamicBiasConfig,
    MatrixWeightsMixtureConfig,
)
from emperor.experiments.classifier import (
    ImageHeadOptions,
    MaskedImageModelConfig,
    ReconstructionHeadBiasOptions,
    build_image_head_projection_config,
    configure_image_head_generator,
)
from emperor.layers import (
    ActivationOptions,
    LayerConfig,
    LayerStackConfig,
)
from emperor.linears import LinearLayerConfig
from emperor.neuron import NeuronClusterConfig
from emperor.transformer import TransformerEncoderLayerConfig
from models._projection_model import projection_stack_config
from models._sequence_expansion import _expansion_schedule


def _attention_projection(
    config: MaskedImageModelConfig,
) -> AdaptiveLinearLayerConfig | None:
    encoder = getattr(config.experiment_config, "encoder_config", None)
    if isinstance(encoder, NeuronClusterConfig):
        encoder = encoder.neuron_config.nucleus_config.model_config
    _, layers = _expansion_schedule(encoder)
    for layer in layers:
        if not isinstance(layer, TransformerEncoderLayerConfig):
            continue
        attention = layer.attention_config
        if not isinstance(attention, MultiHeadAttentionConfig):
            continue
        template = LayerConfig.find_processing_linear_template(attention)
        if isinstance(template, AdaptiveLinearLayerConfig):
            return template
    return None


def _decoder_bias(
    config: MaskedImageModelConfig,
    projection: AdaptiveLinearLayerConfig | None,
    shared_stack: LayerStackConfig,
) -> tuple[bool, DynamicBiasConfig | None]:
    bias_option = config.reconstruction_head_bias_option
    if bias_option is ReconstructionHeadBiasOptions.DISABLED:
        return False, None
    if bias_option is ReconstructionHeadBiasOptions.STATIC:
        return True, None

    augmentation = (
        projection.adaptive_augmentation_config if projection is not None else None
    )
    native_bias = augmentation.bias_config if augmentation is not None else None
    if (
        bias_option is None
        and config.reconstruction_head_bias_generator_depth is None
        and native_bias is None
        and projection is not None
        and augmentation is not None
        and any(
            (
                augmentation.weight_config,
                augmentation.diagonal_config,
                augmentation.mask_config,
            )
        )
    ):
        return bool(projection.bias_flag), None

    bias = native_bias
    if bias is None or (
        bias_option is ReconstructionHeadBiasOptions.GENERATED
        and not isinstance(bias, GeneratorDynamicBiasConfig)
    ):
        bias = GeneratorDynamicBiasConfig()
    stack = configure_image_head_generator(
        (native_bias.model_config if native_bias is not None else None) or shared_stack,
        depth=config.reconstruction_head_bias_generator_depth,
        residual_option=config.reconstruction_head_residual_option,
    )
    return True, replace(
        bias,
        input_dim=config.hidden_dim,
        output_dim=config.output_dim,
        model_config=stack,
    )


def resolve_reconstruction_head(
    config: MaskedImageModelConfig, *, rows_per_image: int
) -> LinearLayerConfig:
    linear = LinearLayerConfig(
        input_dim=config.hidden_dim, output_dim=config.output_dim, bias_flag=True
    )
    explicit = config.reconstruction_head_adaptive_config
    if (
        config.reconstruction_head_option is ImageHeadOptions.LINEAR
        or explicit is not None
    ):
        return build_image_head_projection_config(
            config.reconstruction_head_option,
            linear,
            explicit,
            bias_option=config.reconstruction_head_bias_option,
            reconstruction_rows_per_image=rows_per_image,
        )

    projection = _attention_projection(config)
    augmentation = (
        projection.adaptive_augmentation_config if projection is not None else None
    )
    shared_stack = augmentation.model_config if augmentation is not None else None
    if shared_stack is None:
        shared_stack = projection_stack_config(
            LinearLayerConfig(bias_flag=True),
            num_layers=1,
            hidden_dim=config.hidden_dim,
        )
        shared_stack.layer_config.activation = ActivationOptions.GELU

    native_weight = augmentation.weight_config if augmentation is not None else None
    weight = (
        native_weight
        if isinstance(native_weight, MatrixWeightsMixtureConfig)
        else MatrixWeightsMixtureConfig(
            num_experts=MaskedImageModelConfig.DEFAULT_RECONSTRUCTION_HEAD_BANK_SIZE
        )
    )
    weight_stack = configure_image_head_generator(
        (native_weight.model_config if native_weight else None) or shared_stack,
        depth=config.reconstruction_head_matrix_scorer_depth,
        residual_option=config.reconstruction_head_residual_option,
    )
    weight = replace(
        weight,
        input_dim=config.hidden_dim,
        output_dim=config.output_dim,
        num_experts=(
            weight.num_experts
            if config.reconstruction_head_bank_size is None
            else config.reconstruction_head_bank_size
        ),
        model_config=weight_stack,
    )
    bias_flag, bias = _decoder_bias(config, projection, shared_stack)
    return build_image_head_projection_config(
        config.reconstruction_head_option,
        replace(linear, bias_flag=bias_flag),
        AdaptiveParameterAugmentationConfig(
            weight_config=weight,
            bias_config=bias,
        ),
        reconstruction_rows_per_image=rows_per_image,
    )
