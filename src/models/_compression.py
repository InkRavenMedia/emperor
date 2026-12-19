"""Model Package controls for the main processing stack and its layer template."""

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
from models._adaptive_config_types import adaptive_config_types
from models._projection_model import projection_stack_config
from models._sequence_expansion import expansion_schedule

_Block = TypeVar("_Block", bound=ConfigBase)
_Compression = TypeVar("_Compression", bound=CompressionConfig)


def declare_restoration_options(
    namespace: dict[str, Any], prefix: str, *controllers: str
) -> None:
    if not namespace["__name__"].startswith(("models.vit.", "models.mlp_mixer.")):
        return
    selector = f"{prefix}_RESTORATION_OPTION"
    gate = f"{prefix}_GENERATOR_GATE_FLAG"
    aliases = namespace.setdefault("_CONFIG_FIELD_METADATA_ALIASES", {})
    method = f"{prefix}_OPTION"
    for key, annotation in ((selector, RestorationOptions | None), (gate, bool | None)):
        namespace[key] = None
        namespace["__annotations__"][key] = annotation
        aliases[key] = aliases.get(method, method)
    rules = namespace.setdefault("CONFIG_FIELD_APPLICABILITY", {})
    enabled = {key: (True,) for key in controllers}
    if enabled:
        rules[selector] = enabled
    rules[gate] = {**enabled, selector: (RestorationOptions.PRESERVE_AND_APPEND,)}


def restoration_updates(
    values: dict[str, Any], source: ModuleType, prefix: str
) -> dict[str, Any]:
    updates: dict[str, Any] = {}
    for suffix in ("restoration_option", "generator_gate_flag"):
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
        ] = adaptive_config_types()
        declare_restoration_options(namespace, f"{owner}_COMPRESSION")


def resolve_compression(
    config_type: type[_Compression],
    prefix: str,
    config: _Compression | None,
    slots: int | None,
    option: CompressionOptions | None,
    *,
    axis: CompressionAxisOptions,
    scorer: LinearLayerConfig | None = None,
    share: bool | None = None,
    restoration_option: RestorationOptions | None = None,
    generator_gate_flag: bool | None = None,
) -> _Compression | None:
    if option is not None and not isinstance(cast(object, option), CompressionOptions):
        raise TypeError(f"{prefix}_option requires a CompressionOptions member.")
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
    if not isinstance(config, config_type):
        raise TypeError(f"{prefix}_config must be a {config_type.__name__}.")
    if config.axis is not None and config.axis is not axis:
        raise ValueError(f"{prefix} requires the {axis.name} axis for this model.")
    if slots is not None and config.max_slots not in (None, slots):
        raise ValueError(f"{prefix}_slots conflicts with the configured max_slots.")
    if share is not None and config.share_parameters_flag not in (None, share):
        raise ValueError(
            f"{prefix}_share_parameters_flag conflicts with the configured sharing."
        )
    if option is not None and config.option not in (None, option):
        raise ValueError(f"{prefix}_option conflicts with the configured method.")
    for key, value in (
        ("restoration_option", restoration_option),
        ("generator_gate_flag", generator_gate_flag),
    ):
        existing = getattr(config, key)
        if value is not None and existing is not None and value is not existing:
            raise ValueError(f"{prefix}_{key} conflicts with the configured {key}.")
    resolved = replace(
        config,
        axis=axis if axis is CompressionAxisOptions.FEATURE else config.axis,
        max_slots=config.max_slots if slots is None else slots,
        option=option if option is not None else config.option,
        scorer_config=config.scorer_config if scorer is None else scorer,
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
    if resolved.scorer_config is not None and not isinstance(
        cast(object, resolved.scorer_config), LinearLayerConfig
    ):
        raise TypeError(
            f"{prefix}_scorer_config requires a linear or adaptive linear configuration."
        )
    if resolved.option is CompressionOptions.TOKEN_MIXER:
        if resolved.scorer_config is not None:
            raise ValueError(f"{prefix} cannot use a SoftSlot scorer with TOKEN_MIXER.")
    elif (
        resolved.compression_model_config is not None
        or resolved.decompression_model_config is not None
        or (resolved.share_parameters_flag and not resolved.requires_fixed_sequence)
    ):
        raise ValueError(
            f"{prefix} cannot use mixer models or share a SoftSlot scorer."
        )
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
        return replace(
            block,
            compression_config=self._on_axis(self.stack_compression_config, axis),
            layer_config=replace(
                layer,
                compression_config=self._on_axis(self.layer_compression_config, axis),
            ),
        )

    @staticmethod
    def _on_axis(
        config: CompressionConfig | None, axis: CompressionAxisOptions
    ) -> CompressionConfig | None:
        return replace(config, axis=axis) if config is not None else None


def compressed_length(
    config: CompressionConfig | None, length: int | None
) -> int | None:
    if config is None or length is None or config.max_slots is None:
        return length
    return min(length, config.max_slots)


def sequence_compression(
    spec: _Compression, model: ConfigBase, length: int | None
) -> _Compression:
    """Bind the physical input length and the package's adaptive projection template."""
    if not spec.requires_fixed_sequence:
        return spec
    if length is None:
        raise ValueError(
            "TOKEN_MIXER and PRESERVE_AND_APPEND require a fixed-length image sequence "
            "without padding or causal masks."
        )
    growth, _ = expansion_schedule(model)
    if growth:
        raise ValueError("Fixed sequence compression cannot wrap sequence expansion.")
    if spec.max_slots is None or spec.max_slots > length:
        raise ValueError("Fixed sequence compression requires slots <= input length.")
    if spec.sequence_length is not None and (
        type(spec.sequence_length) is not int or spec.sequence_length != length
    ):
        raise ValueError(
            f"Compression sequence_length must match {length} input positions and be an integer."
        )
    spec = replace(spec, sequence_length=length)
    append = spec.restoration_option is RestorationOptions.PRESERVE_AND_APPEND
    default_mixer = (
        spec.option is CompressionOptions.TOKEN_MIXER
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
        if not append:
            return replace(spec, decompression_model_config=deepcopy(network))
    if default_generator:
        spec = replace(spec, generator_model_config=deepcopy(network))
    return spec


def bind_sequence_lengths(block: _Block, length: int | None) -> _Block:
    """Follow only processing boundaries, never generators, routers or projections."""
    if not isinstance(
        block, (RecurrentCompositionConfig, LayerStackConfig, LayerConfig)
    ):
        return block
    spec = block.compression_config
    result = block
    if spec is not None and spec.requires_fixed_sequence:
        result = replace(
            block, compression_config=sequence_compression(spec, block, length)
        )
    inner = compressed_length(spec, length)
    if isinstance(block, RecurrentCompositionConfig):
        changes = {}
        for name, child in block.transition_config_items():
            resolved = bind_sequence_lengths(child, inner)
            if resolved is not child:
                changes[name] = resolved
        if changes:
            result = replace(result, **changes)
    elif isinstance(block, LayerStackConfig) and block.layer_config is not None:
        layer = bind_sequence_lengths(block.layer_config, inner)
        if layer is not block.layer_config:
            result = replace(result, layer_config=layer)
    return result
