from copy import deepcopy
from dataclasses import dataclass, replace
from types import ModuleType
from typing import Annotated, Any, TypeVar, cast

from emperor.augmentations.adaptive_parameters import AdaptiveLinearLayerConfig
from emperor.compression import (
    Compression,
    CompressionAxisOptions,
    CompressionConfig,
    CompressionOptions,
    DecoderOptions,
    PatchLayoutConfig,
    RestorationOptions,
)
from emperor.config import ConfigBase
from emperor.experts import MixtureOfExpertsModelConfig
from emperor.layers import (
    ActivationOptions,
    LayerConfig,
    LayerStackConfig,
    RecurrentCompositionConfig,
)
from emperor.linears import LinearLayerConfig
from emperor.transformer import (
    TransformerDecoderBlockLayerConfig,
    TransformerEncoderBlockLayerConfig,
)
from model_runtime.packages.configuration_metadata import Section
from models._adaptive_config_types import recurrent_config_types
from models._projection_model import projection_stack_config
from models._sequence_expansion import expansion_schedule

_Block = TypeVar("_Block", bound=ConfigBase)
_Compression = TypeVar("_Compression", bound=CompressionConfig)


def declare_restoration_options(
    namespace: dict[str, Any], prefix: str, *controllers: str
) -> None:
    image = namespace["__name__"].startswith(("models.vit.", "models.mlp_mixer."))
    features = namespace.get("_COMPRESSION_AXIS") is CompressionAxisOptions.FEATURE
    method = f"{prefix}_OPTION"
    if features or not image:
        namespace.setdefault("_CONFIG_ENUM_CHOICES", {})[method] = tuple(
            option
            for option in CompressionOptions
            if (
                option.supports_features
                if features
                else option
                not in (CompressionOptions.SUPER_TOKEN, CompressionOptions.TOKEN_MIXER)
            )
        )
    if features:
        return
    decoder = f"{prefix}_DECODER_OPTION"
    selector = f"{prefix}_RESTORATION_OPTION"
    gate = f"{prefix}_GENERATOR_GATE_FLAG"
    aliases = namespace.setdefault("_CONFIG_FIELD_METADATA_ALIASES", {})
    fields: dict[str, object] = {decoder: DecoderOptions | None}
    if image:
        fields.update({selector: RestorationOptions | None, gate: bool | None})
    for key, annotation in fields.items():
        namespace[key] = None
        namespace["__annotations__"][key] = annotation
        aliases[key] = aliases.get(method, method)
    rules = namespace.setdefault("CONFIG_FIELD_APPLICABILITY", {})
    enabled = {key: (True,) for key in controllers}
    if image:
        if enabled:
            rules[selector] = enabled
        rules[gate] = {**enabled, selector: (RestorationOptions.PRESERVE_AND_APPEND,)}
        rules[decoder] = {**enabled, selector: (None, RestorationOptions.DECOMPRESS)}
    elif enabled:
        rules[decoder] = enabled


def restoration_updates(
    values: dict[str, Any], source: ModuleType, prefix: str
) -> dict[str, Any]:
    updates: dict[str, Any] = {}
    for suffix in ("restoration_option", "generator_gate_flag", "decoder_option"):
        key = f"{prefix}_{suffix}"
        if hasattr(source, key.upper()):
            updates[suffix] = values.pop(key, getattr(source, key.upper()))
    return updates


def declare_stack_compression(namespace: dict[str, Any], *, tensor: bool) -> None:
    namespace["_COMPRESSION_AXIS"] = (
        CompressionAxisOptions.FEATURE if tensor else CompressionAxisOptions.SEQUENCE
    )
    for owner in ("LAYER", "STACK"):
        section = Section(("Compression", owner.title()))
        for suffix, annotation in (
            ("SLOTS", Annotated[int | None, section]),
            ("OPTION", Annotated[CompressionOptions | None, section]),
            ("CONFIG", Annotated[CompressionConfig | None, section]),
        ):
            key = f"{owner}_COMPRESSION_{suffix}"
            namespace[key] = None
            namespace["__annotations__"][key] = annotation
        namespace.setdefault("_CONFIG_OBJECT_TYPES", {})[
            f"{owner}_COMPRESSION_CONFIG"
        ] = recurrent_config_types()
        declare_restoration_options(namespace, f"{owner}_COMPRESSION")


def resolve_compression(
    config_type: type[CompressionConfig],
    prefix: str,
    config: CompressionConfig | None,
    slots: int | None,
    option: CompressionOptions | None,
    *,
    axis: CompressionAxisOptions,
    scorer: LinearLayerConfig | None = None,
    share: bool | None = None,
    decoder_option: DecoderOptions | None = None,
    restoration_option: RestorationOptions | None = None,
    generator_gate_flag: bool | None = None,
) -> CompressionConfig | None:
    if option is not None and not isinstance(cast(object, option), CompressionOptions):
        raise TypeError(f"{prefix}_option requires a CompressionOptions member.")
    if decoder_option is not None and not isinstance(
        cast(object, decoder_option), DecoderOptions
    ):
        raise TypeError(f"{prefix}_decoder_option requires a DecoderOptions member.")
    if share is not None and type(share) is not bool:
        raise TypeError(f"{prefix}_share_parameters_flag must be a boolean.")
    if (
        config is None
        and slots is None
        and scorer is None
        and not share
        and not generator_gate_flag
    ):
        return None
    if config is None:
        config = config_type()
    if not isinstance(cast(object, config), CompressionConfig):
        raise TypeError(f"{prefix}_config must be a CompressionConfig.")
    if config.input_dim is not None and type(config.input_dim) is not int:
        raise ValueError(f"{prefix}_config input_dim must be an integer.")
    if config.axis is not None and config.axis is not axis:
        raise ValueError(f"{prefix} requires the {axis.name} axis for this model.")
    if slots is not None and config.max_slots not in (None, slots):
        raise ValueError(f"{prefix}_slots conflicts with the configured max_slots.")
    if share is not None and config.share_parameters_flag not in (None, share):
        raise ValueError(
            f"{prefix}_share_parameters_flag conflicts with the configured sharing."
        )
    if option is not None:
        if (
            config.option is not None or config.method_config is not None
        ) and config.selected_option is not option:
            raise ValueError(f"{prefix}_option conflicts with the configured method.")
        if config.option is None:
            config = replace(config, option=option)
    if scorer is not None:
        if not isinstance(cast(object, scorer), LinearLayerConfig):
            raise TypeError(
                f"{prefix}_scorer_config requires a linear or adaptive linear configuration."
            )
        if not config.selected_option.uses_scorer:
            raise ValueError(
                f"{prefix} cannot use a scorer with {config.selected_option.name}."
            )
        config = replace(config, scorer_config=scorer)
    for key, value in (
        ("restoration_option", restoration_option),
        ("generator_gate_flag", generator_gate_flag),
        ("decoder_option", decoder_option),
    ):
        existing = getattr(config, key)
        if value is not None and existing is not None and value is not existing:
            raise ValueError(f"{prefix}_{key} conflicts with the configured {key}.")
    resolved = replace(
        config,
        axis=axis if axis is CompressionAxisOptions.FEATURE else config.axis,
        max_slots=config.max_slots if slots is None else slots,
        decoder_option=config.decoder_option
        if decoder_option is None
        else decoder_option,
        share_parameters_flag=config.share_parameters_flag if share is None else share,
        restoration_option=(
            config.restoration_option
            if restoration_option is None
            else restoration_option
        ),
        generator_gate_flag=(
            config.generator_gate_flag
            if generator_gate_flag is None
            else generator_gate_flag
        ),
    )
    if type(resolved.max_slots) is not int or resolved.max_slots <= 0:
        raise ValueError(f"{prefix}_slots must be a positive integer.")
    Compression.VALIDATOR.validate_restoration(resolved)
    if resolved.selected_option is CompressionOptions.TOKEN_MIXER:
        if resolved.scorer_config is not None:
            raise ValueError(f"{prefix} cannot use a SoftSlot scorer with TOKEN_MIXER.")
    elif resolved.selected_option is CompressionOptions.SOFT_SLOT and (
        resolved.compression_model_config is not None
        or resolved.decompression_model_config is not None
        or (resolved.share_parameters_flag and not resolved.requires_fixed_sequence)
    ):
        raise ValueError(
            f"{prefix} cannot use mixer models or share a SoftSlot scorer."
        )
    Compression.VALIDATOR.validate_selection(resolved)
    return resolved


def stack_compression_updates(
    values: dict[str, Any], source: ModuleType, base: object
) -> dict[str, CompressionConfig | None]:
    updates: dict[str, CompressionConfig | None] = {}
    for prefix in ("stack_compression", "layer_compression"):
        key = f"{prefix}_config"
        updates[key] = resolve_compression(
            CompressionConfig,
            prefix,
            values.pop(key, getattr(base, key, getattr(source, key.upper()))),
            values.pop(f"{prefix}_slots", getattr(source, f"{prefix.upper()}_SLOTS")),
            values.pop(f"{prefix}_option", getattr(source, f"{prefix.upper()}_OPTION")),
            axis=source._COMPRESSION_AXIS,
            **restoration_updates(values, source, prefix),
        )
    return updates


@dataclass(frozen=True, kw_only=True)
class StackCompressionOptions:
    stack_compression_config: CompressionConfig | None = None
    layer_compression_config: CompressionConfig | None = None

    def configure_compression(self, block: _Block) -> _Block:
        if (
            self.stack_compression_config is None
            and self.layer_compression_config is None
        ):
            return block
        if isinstance(block, RecurrentCompositionConfig):
            result = replace(block)
            result.map_transition_configs(self.configure_compression)
            return result
        if (
            isinstance(block, MixtureOfExpertsModelConfig)
            and block.stack_config is not None
        ):
            return replace(
                block, stack_config=self.configure_compression(block.stack_config)
            )
        if not isinstance(block, LayerStackConfig) or block.layer_config is None:
            raise ValueError("Compression requires a processing LayerStackConfig.")
        layer = block.layer_config
        sequence = isinstance(
            layer,
            (TransformerDecoderBlockLayerConfig, TransformerEncoderBlockLayerConfig),
        )
        axis = (
            CompressionAxisOptions.SEQUENCE
            if sequence
            else CompressionAxisOptions.FEATURE
        )
        for spec in (self.stack_compression_config, self.layer_compression_config):
            if spec is not None and spec.axis not in (axis, None):
                raise ValueError(
                    f"This processing stack requires {axis.name} compression."
                )
        outer = self._on_axis(self.stack_compression_config, axis)
        inner = self._on_axis(self.layer_compression_config, axis)
        if axis is CompressionAxisOptions.FEATURE:
            width = block.input_dim if block.input_dim is not None else block.hidden_dim
            if outer is not None:
                validate_compression_width(outer, width, None)
                width = outer.max_slots
            if inner is not None:
                validate_compression_width(inner, width, None)
        return replace(
            block,
            compression_config=outer,
            layer_config=replace(layer, compression_config=inner),
        )

    @staticmethod
    def _on_axis(
        config: CompressionConfig | None, axis: CompressionAxisOptions
    ) -> CompressionConfig | None:
        return replace(config, axis=axis) if config is not None else None


def compressed_length(
    config: CompressionConfig | None, length: int | None
) -> int | None:
    return length if config is None else config.compressed_length(length)


def bind_patch_layout(
    spec: _Compression,
    layout: PatchLayoutConfig | None,
) -> _Compression:
    if spec.patch_layout is not None and spec.patch_layout != layout:
        raise ValueError(
            "Compression patch_layout must match the model's original patch grid."
        )
    if spec.selected_option is CompressionOptions.SUPER_TOKEN and layout is None:
        raise ValueError(
            "SUPER_TOKEN requires the original image patch grid before any outer compression."
        )
    if layout is None or not spec.selected_option.uses_patch_layout:
        return spec
    return replace(spec, patch_layout=layout)


def sequence_compression(
    spec: _Compression, model: ConfigBase, length: int | None
) -> _Compression:
    uses_length = spec.selected_option in (
        CompressionOptions.LOCAL_POOL,
        CompressionOptions.LOCAL_PROJECTION,
        CompressionOptions.LATENT_RESAMPLER,
    )
    if uses_length and length is not None:
        if spec.sequence_length is not None and (
            type(spec.sequence_length) is not int or spec.sequence_length != length
        ):
            raise ValueError(
                f"Compression sequence_length must match {length} input positions."
            )
        spec = replace(spec, sequence_length=length)
    if not spec.requires_fixed_sequence:
        return spec
    if length is None:
        if spec.selected_option is CompressionOptions.SUPER_TOKEN:
            raise ValueError("SUPER_TOKEN requires the original image patch grid.")
        raise ValueError(
            "TOKEN_MIXER and PRESERVE_AND_APPEND require a fixed-length image sequence "
            "without padding or causal masks."
        )
    growth, _ = expansion_schedule(model)
    if growth:
        raise ValueError("Fixed sequence compression cannot wrap sequence expansion.")
    append = spec.restoration_option is RestorationOptions.PRESERVE_AND_APPEND
    if spec.max_slots is None or (
        spec.max_slots > length
        and (append or spec.selected_option is CompressionOptions.TOKEN_MIXER)
    ):
        raise ValueError("Fixed sequence compression requires slots <= input length.")
    if spec.sequence_length is not None and (
        type(spec.sequence_length) is not int or spec.sequence_length != length
    ):
        raise ValueError(
            f"Compression sequence_length must match {length} input positions and be an integer."
        )
    spec = replace(spec, sequence_length=length)
    default_mixer = (
        spec.selected_option is CompressionOptions.TOKEN_MIXER
        and spec.compression_model_config is None
        and spec.decompression_model_config is None
    )
    default_generator = (
        append and spec.max_slots != length and spec.generator_model_config is None
    )
    if not default_mixer and not default_generator:
        return spec
    template = LayerConfig.find_processing_linear_template(model)
    if not isinstance(template, AdaptiveLinearLayerConfig):
        return spec
    augmentation = template.adaptive_augmentation_config
    if augmentation is not None:
        augmentation = replace(augmentation, grouping_config=None)
    projection = replace(
        template,
        input_dim=None,
        output_dim=None,
        adaptive_augmentation_config=augmentation,
    )
    network = projection_stack_config(projection, num_layers=2, hidden_dim=32)
    assert network.layer_config is not None
    network.layer_config.activation = ActivationOptions.GELU
    if default_mixer:
        spec = replace(spec, compression_model_config=network)
        if spec.use_native_decoder:
            return replace(spec, decompression_model_config=deepcopy(network))
    if default_generator:
        spec = replace(spec, generator_model_config=deepcopy(network))
    return spec


def validate_compression_width(
    spec: CompressionConfig, width: int | None, length: int | None
) -> None:
    if width is None:
        return
    if spec.input_dim not in (None, width):
        raise ValueError("Compression input_dim must match the processing width.")
    Compression.VALIDATOR.validate(
        replace(spec, input_dim=width), physical_length=length
    )


def bind_sequence_lengths(
    block: _Block,
    length: int | None,
    layout: PatchLayoutConfig | None = None,
    *,
    inherited_width: int | None = None,
) -> _Block:
    if not isinstance(
        block, (RecurrentCompositionConfig, LayerStackConfig, LayerConfig)
    ):
        return block
    spec = block.compression_config
    result = block
    width = block.input_dim if block.input_dim is not None else inherited_width
    if spec is not None:
        resolved_spec = sequence_compression(
            bind_patch_layout(spec, layout), block, length
        )
        validate_compression_width(resolved_spec, width, length)
        if resolved_spec is not spec:
            result = replace(block, compression_config=resolved_spec)
        layout = None
    inner = compressed_length(spec, length)
    if isinstance(block, RecurrentCompositionConfig):
        changes = {}
        for name, child in block.transition_config_items():
            resolved = bind_sequence_lengths(
                child, inner, layout, inherited_width=width
            )
            if resolved is not child:
                changes[name] = resolved
        if changes:
            result = replace(result, **changes)
    elif isinstance(block, LayerStackConfig) and block.layer_config is not None:
        layer = bind_sequence_lengths(
            block.layer_config, inner, layout, inherited_width=width
        )
        if layer is not block.layer_config:
            result = replace(result, layer_config=layer)
    return result
