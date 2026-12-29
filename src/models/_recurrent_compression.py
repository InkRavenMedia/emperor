from dataclasses import dataclass, replace
from types import ModuleType
from typing import Any

from emperor.compression import (
    CompressionAxisOptions,
    CompressionConfig,
    CompressionOptions,
    PatchLayoutConfig,
)
from emperor.config import ConfigBase
from emperor.layers import (
    RecurrentCompositionConfig,
    RecurrentCompressionConfig,
)
from emperor.linears import LinearLayerConfig
from emperor.neuron import NeuronClusterConfig
from emperor.patch import PatchConfig
from models._adaptive_config_types import adaptive_config_types, recurrent_config_types
from models._compression import (
    bind_patch_layout,
    bind_sequence_lengths,
    compressed_length,
    declare_restoration_options,
    resolve_compression,
    restoration_updates,
    stack_compression_updates,
    validate_compression_width,
)
from models._image_patches import ImagePatchStages
from models._recurrent_roles import restrict_sequence_controls
from models._recurrent_variants import (
    RecurrentResidualOptions,
    RecurrentVariantOptions,
    TranslationVariantOptions,
    declare_variant_options,
    variant_updates,
)
from models._runtime_binding import bind_runtime_options


@dataclass(frozen=True, kw_only=True)
class RecurrentCompressionOptions:
    recurrent_compression_config: CompressionConfig | None = None


@dataclass(frozen=True, kw_only=True)
class SequenceRecurrentOptions(RecurrentCompressionOptions, RecurrentVariantOptions):
    pass


@dataclass(frozen=True, kw_only=True)
class TranslationRecurrentOptions(
    RecurrentCompressionOptions, TranslationVariantOptions
):
    pass


@dataclass(frozen=True, kw_only=True)
class SequenceResidualOptions(RecurrentCompressionOptions, RecurrentResidualOptions):
    pass


def declare_compression_options(namespace: dict[str, Any]) -> None:
    if namespace["__name__"].startswith(("models.gpt.", "models.transformer.")):
        key = "DECODER_TOKEN_KL_THRESHOLD"
        namespace[key] = None
        namespace["__annotations__"][key] = float | None
        namespace.setdefault("_CONFIG_FIELD_METADATA_ALIASES", {})[key] = (
            "RECURRENT_FLAG"
        )
        conditions = {
            "RECURRENT_FLAG": (True,),
            "RECURRENT_STACK_HALTING_FLAG": (False,),
        }
        visible = {
            k: v
            for k, v in conditions.items()
            if k not in namespace.get("CONFIG_SCHEMA_SKIP_KEYS", ())
        }
        if visible:
            namespace.setdefault("CONFIG_FIELD_APPLICABILITY", {})[key] = visible
    fields = {
        "RECURRENT_COMPRESSION_CONFIG": CompressionConfig,
        "RECURRENT_COMPRESSION_SLOTS": int,
        "RECURRENT_COMPRESSION_OPTION": CompressionOptions,
        "RECURRENT_COMPRESSION_SHARE_PARAMETERS_FLAG": bool,
        "RECURRENT_COMPRESSION_SCORER_CONFIG": LinearLayerConfig,
    }
    aliases = namespace.setdefault("_CONFIG_FIELD_METADATA_ALIASES", {})
    for key, field_type in fields.items():
        namespace.setdefault(key, None)
        namespace["__annotations__"][key] = field_type | None
        aliases[key] = "RECURRENT_FLAG"
    object_types = namespace.setdefault("_CONFIG_OBJECT_TYPES", {})
    object_types["RECURRENT_COMPRESSION_CONFIG"] = recurrent_config_types()
    object_types["RECURRENT_COMPRESSION_SCORER_CONFIG"] = adaptive_config_types()
    declare_restoration_options(namespace, "RECURRENT_COMPRESSION", "RECURRENT_FLAG")
    restrict_sequence_controls(namespace)


def declare_sequence_options(
    namespace: dict[str, Any],
    *,
    include_residual: bool = False,
    translation: bool = False,
) -> None:
    options = RecurrentResidualOptions if include_residual else RecurrentVariantOptions
    if translation:
        options = TranslationVariantOptions
    declare_variant_options(namespace, options)
    declare_compression_options(namespace)
    if namespace["__name__"].startswith(("models.vit.", "models.bert.")):
        from models._supervision import declare_supervision_options

        declare_supervision_options(namespace)


def compression_from_config(source: ModuleType) -> CompressionConfig | None:
    return _compression_from_values({}, source, None)


def _compression_from_values(
    values: dict[str, Any], source: ModuleType, base: RecurrentCompressionOptions | None
) -> CompressionConfig | None:
    compression = values.pop(
        "recurrent_compression_config",
        getattr(base, "recurrent_compression_config", None)
        or getattr(source, "RECURRENT_COMPRESSION_CONFIG", None),
    )
    slots = values.pop(
        "recurrent_compression_slots", source.RECURRENT_COMPRESSION_SLOTS
    )
    if slots is not None and isinstance(compression, CompressionConfig):
        compression = replace(compression, max_slots=slots)
    return resolve_compression(
        RecurrentCompressionConfig,
        "recurrent_compression",
        compression,
        slots,
        values.pop("recurrent_compression_option", source.RECURRENT_COMPRESSION_OPTION),
        scorer=values.pop(
            "recurrent_compression_scorer_config",
            source.RECURRENT_COMPRESSION_SCORER_CONFIG,
        ),
        share=values.pop(
            "recurrent_compression_share_parameters_flag",
            source.RECURRENT_COMPRESSION_SHARE_PARAMETERS_FLAG,
        ),
        axis=CompressionAxisOptions.SEQUENCE,
        **restoration_updates(values, source, "recurrent_compression"),
    )


def _compression_updates(
    values: dict[str, Any], source: ModuleType, base: RecurrentCompressionOptions | None
) -> dict[str, Any]:
    return stack_compression_updates(values, source, base) | {
        "recurrent_compression_config": _compression_from_values(values, source, base)
    }


def bind_compression_options(config: ModuleType):
    return bind_runtime_options(config, _compression_updates)


def sequence_updates(
    values: dict[str, Any],
    source: ModuleType,
    base: SequenceRecurrentOptions
    | SequenceResidualOptions
    | TranslationRecurrentOptions
    | None,
) -> dict[str, Any]:
    updates = variant_updates(values, source, base) | {
        "recurrent_compression_config": _compression_from_values(values, source, base)
    }
    if hasattr(source, "_SUPERVISION_FIELDS"):
        from models._supervision import supervision_updates

        updates.update(supervision_updates(values, source))
    return updates


def sequence_options_from_config(source: ModuleType) -> dict[str, Any]:
    return sequence_updates({}, source, None)


def bind_sequence_options(config: ModuleType):
    return bind_runtime_options(config, sequence_updates)


def configure_sequence_stacks(
    experiment: ConfigBase,
    compression: CompressionConfig | None,
    sequence_length: int | None = None,
    *,
    image_height: int | None = None,
) -> ConfigBase:
    image_length = sequence_length if isinstance(experiment, ImagePatchStages) else None
    image_layout = None
    patch = getattr(experiment, "patch_config", None)
    if image_height is not None and isinstance(patch, PatchConfig):
        geometry = patch.geometry()
        rows, columns = geometry.grid(image_height, image_height)
        image_layout = PatchLayoutConfig(
            rows=rows, columns=columns, prefix_tokens=geometry.prefix_tokens
        )
    changes = {}
    attached = False
    for name in ("encoder_config", "decoder_config", "neuron_cluster_config"):
        stage = getattr(experiment, name, None)
        if not isinstance(stage, ConfigBase):
            continue
        block = stage
        length = image_length
        layout = image_layout
        outer = None
        if isinstance(stage, NeuronClusterConfig):
            neuron = stage.neuron_config
            assert neuron is not None and neuron.nucleus_config is not None
            nucleus = neuron.nucleus_config
            block = nucleus.model_config
            if neuron.sequence_compression_config is not None:
                outer = bind_patch_layout(neuron.sequence_compression_config, layout)
                validate_compression_width(outer, outer.input_dim, length)
                length = compressed_length(outer, length)
                layout = None
        if block is None:
            continue
        resolved = block
        if compression is not None and isinstance(block, RecurrentCompositionConfig):
            resolved = replace(block, compression_config=compression)
            attached = True
        resolved = bind_sequence_lengths(resolved, length, layout)
        if compression is not None and isinstance(resolved, RecurrentCompositionConfig):
            from models._sequence_expansion import (
                bind_expansion_compression_capacity,
                expansion_config,
            )

            if expansion_config(resolved) is not None:
                from copy import deepcopy

                resolved = deepcopy(resolved)
                bind_expansion_compression_capacity(resolved)
        if resolved is block and outer is None:
            continue
        if isinstance(stage, NeuronClusterConfig):
            neuron = stage.neuron_config
            assert neuron is not None and neuron.nucleus_config is not None
            nucleus = replace(neuron.nucleus_config, model_config=resolved)
            changes[name] = replace(
                stage,
                neuron_config=replace(
                    neuron, nucleus_config=nucleus, sequence_compression_config=outer
                ),
            )
        else:
            changes[name] = resolved
    if compression is not None and not attached:
        raise ValueError(
            "Recurrent compression requires an enabled recurrent encoder or decoder stack."
        )
    return replace(experiment, **changes) if changes else experiment
