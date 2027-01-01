from copy import deepcopy
from dataclasses import dataclass, fields, replace
from types import ModuleType
from typing import Any

from emperor.attention import MixerAttentionConfig, TokenMixerConfig
from emperor.compression import CompressionConfig, CrossAttentionDecoderConfig
from emperor.config import ConfigBase
from emperor.embedding.absolute import (
    TextLearnedPositionalEmbeddingConfig,
    TextSinusoidalPositionalEmbeddingConfig,
)
from emperor.layers import (
    HierarchicalReasoningModelRecurrentConfig,
    LayerStackConfig,
    RecurrentCompositionConfig,
    RecurrentIterationSchedule,
    RecurrentLayerConfig,
    TinyRecursiveModelRecurrentConfig,
)
from emperor.neuron import NeuronClusterConfig, NeuronSequenceRoutingOptions
from emperor.transformer import (
    DisabledSelfAttentionConfig,
    SequenceExpansionConfig,
    TransformerDecoderBlockLayer,
    TransformerDecoderBlockLayerConfig,
    TransformerDecoderLayerConfig,
    TransformerEncoderBlockLayer,
    TransformerEncoderBlockLayerConfig,
    TransformerEncoderLayerConfig,
)
from emperor.transformer.sequence_expansion import (
    ExpansionOwner,
    ExpansionPolicy,
    SequenceExpansion,
)
from models._sequence_expansion_controls import (
    SequenceExpansionFlatOptions,
    prefer_scoped_sequence_controls,
    resolve_sequence_expansion_model,
    resolve_sequence_expansion_positions,
)


@dataclass(frozen=True, kw_only=True)
class SequenceExpansionOptions(SequenceExpansionFlatOptions):
    sequence_expansion_flag: bool = False
    sequence_expansion_config: SequenceExpansionConfig | None = None
    sequence_expansion_max_new_tokens: int | None = None
    sequence_expansion_model_config: ConfigBase | None = None
    sequence_expansion_positional_embedding_config: (
        TextLearnedPositionalEmbeddingConfig
        | TextSinusoidalPositionalEmbeddingConfig
        | None
    ) = None


SEQUENCE_EXPANSION_FIELDS = tuple(
    field.name for field in fields(SequenceExpansionOptions)
)


def sequence_expansion_defaults(
    config_module: ModuleType, prefix: str = ""
) -> dict[str, Any]:
    defaults: dict[str, Any] = {}
    for name in SEQUENCE_EXPANSION_FIELDS:
        value = getattr(config_module, f"{prefix}{name.upper()}")
        if prefix and value is None:
            value = getattr(config_module, name.upper())
        defaults[name] = value
    return defaults


def scoped_sequence_expansion_updates(updates: dict[str, object]) -> dict[str, object]:
    resolved = {
        name: value
        for name, value in updates.items()
        if name not in SEQUENCE_EXPANSION_FIELDS or value is not None
    }
    config = resolved.get("sequence_expansion_config")
    has_scoped_model = resolved.get("sequence_expansion_model_config") is not None
    has_scoped_positions = (
        resolved.get("sequence_expansion_positional_embedding_config") is not None
    )
    if isinstance(config, SequenceExpansionConfig):
        for name in ("max_new_tokens", "model_config", "positional_embedding_config"):
            if getattr(config, name) is not None:
                resolved.setdefault(f"sequence_expansion_{name}", None)
        has_scoped_model |= config.model_config is not None
        has_scoped_positions |= config.positional_embedding_config is not None
    prefer_scoped_sequence_controls(
        resolved,
        has_model_config=has_scoped_model,
        has_position_config=has_scoped_positions,
    )
    return resolved


def build_sequence_expansion_config(
    options: SequenceExpansionOptions, embedding_dim: int
) -> SequenceExpansionConfig | None:
    if not options.sequence_expansion_flag:
        if options.sequence_expansion_owner not in (None, ExpansionOwner.DISABLED):
            raise ValueError("An expansion owner requires sequence_expansion_flag.")
        return None
    config = options.sequence_expansion_config
    if config is not None and not isinstance(config, SequenceExpansionConfig):
        raise TypeError("sequence_expansion_config must be SequenceExpansionConfig.")
    if config is None:
        config = SequenceExpansionConfig()
    else:
        config = deepcopy(config)
    controls = {
        f.name: value
        for f in fields(ExpansionPolicy)
        if (value := getattr(options, "sequence_expansion_" + f.name)) is not None
    }
    if controls:
        if (
            config.policy
            and controls.get("owner", config.policy.owner) is not config.policy.owner
        ):
            raise ValueError(
                "Conflicting flat and structured sequence expansion owners."
            )
        config.policy = replace(config.policy or ExpansionPolicy(), **controls)
    if config.policy and config.policy.owner is ExpansionOwner.DISABLED:
        return None
    max_new_tokens = options.sequence_expansion_max_new_tokens
    model_config = config.model_config
    model_override = options.sequence_expansion_model_config
    if model_override is not None:
        model_config = deepcopy(model_override)
    position_config = config.positional_embedding_config
    position_override = options.sequence_expansion_positional_embedding_config
    if position_override is not None:
        position_config = deepcopy(position_override)
    expansion_model_config = resolve_sequence_expansion_model(
        model_config, options, embedding_dim
    )
    positional_embedding_config = resolve_sequence_expansion_positions(
        position_config, options
    )
    if max_new_tokens is None:
        max_new_tokens = config.max_new_tokens
    resolved = replace(
        config,
        embedding_dim=embedding_dim,
        max_new_tokens=max_new_tokens,
        model_config=expansion_model_config,
        positional_embedding_config=positional_embedding_config,
    )
    SequenceExpansion.VALIDATOR.validate_config(resolved)
    return resolved


def expanded_sequence_capacity(config: ConfigBase, input_length: int) -> int:
    return _capacity(config, input_length, 1)


def expansion_config(config: ConfigBase | None) -> SequenceExpansionConfig | None:
    if isinstance(config, NeuronClusterConfig):
        return expansion_config(_nucleus(config))
    if isinstance(config, LayerStackConfig):
        return expansion_config(config.layer_config)
    if isinstance(config, RecurrentCompositionConfig):
        found = [
            e
            for transition in config.transition_configs()
            if (e := expansion_config(transition)) is not None
        ]
        if (
            found
            and any(e.policy is not None for e in found)
            and any(e != found[0] for e in found)
        ):
            raise ValueError(
                "Conflicting expansion owners or schedules across recurrent roles."
            )
        return found[0] if found else None
    return getattr(config, "sequence_expansion_config", None)


def _nucleus(config: NeuronClusterConfig) -> ConfigBase:
    if (
        config.neuron_config is None
        or config.neuron_config.nucleus_config is None
        or config.neuron_config.nucleus_config.model_config is None
    ):
        raise ValueError("Cluster expansion requires a nucleus.")
    return config.neuron_config.nucleus_config.model_config


def _capacity(config: ConfigBase, input_length: int, passes: int) -> int:
    growth, _ = expansion_schedule(config)
    expansion = expansion_config(config)
    if expansion is None or expansion.policy is None:
        return input_length + growth * passes
    policy = expansion.policy
    if policy.before_neuron and not isinstance(config, NeuronClusterConfig):
        passes = policy.event_count(passes)
    added = growth * passes
    if policy.budget is not None:
        added = min(added, policy.budget)
    if policy.max_length is not None:
        added = min(added, max(0, policy.max_length - input_length))
    return input_length + added


def with_expansion_attention_capacity(
    config: ConfigBase,
    input_length: int,
    source_capacity: int | None = None,
    *,
    passes: int = 1,
    private_positions: int = 0,
) -> ConfigBase:
    growth, _ = expansion_schedule(config)
    if growth == 0 and source_capacity is None and private_positions == 0:
        return config
    config = deepcopy(config)
    _, layers = expansion_schedule(config)
    capacity = _capacity(config, input_length, passes) + private_positions
    expansion = expansion_config(config)
    if expansion and expansion.policy:
        position = expansion.positional_embedding_config
        if (
            position
            and not getattr(position, "auto_expand_flag", False)
            and (position.num_embeddings or 0) < capacity
        ):
            raise ValueError(
                "Expansion positional embedding capacity is smaller than the expanded sequence."
            )
        capacity = _processing_capacity(config, capacity)
    for layer in layers:
        if isinstance(layer, TransformerDecoderLayerConfig):
            self_attention = layer.self_attention_config
            cross_attention = layer.cross_attention_config
            if growth:
                TransformerDecoderBlockLayer.VALIDATOR.validate_expansion_components(
                    layer
                )
        elif isinstance(layer, TransformerEncoderLayerConfig):
            self_attention = layer.attention_config
            cross_attention = None
            if growth:
                TransformerEncoderBlockLayer.VALIDATOR.validate_expansion_components(
                    layer
                )
        else:
            raise TypeError(
                "Expansion requires a Transformer encoder or decoder layer."
            )
        if self_attention is None:
            raise ValueError("Expansion requires a configured self-attention path.")
        if isinstance(self_attention, (MixerAttentionConfig, TokenMixerConfig)):
            self_attention.sequence_length = capacity
        elif not isinstance(self_attention, DisabledSelfAttentionConfig):
            self_attention.target_sequence_length = capacity
            self_attention.source_sequence_length = capacity
        if cross_attention is not None:
            cross_attention.target_sequence_length = capacity
            if source_capacity is not None:
                cross_attention.source_sequence_length = source_capacity
    return config


def bind_expansion_compression_capacity(config: ConfigBase) -> None:
    """Finish binding a private stage when outer compressors are attached after sizing."""
    expansion = expansion_config(config)
    if expansion is None or expansion.policy is None or not expansion.policy.enabled:
        return
    _, layers = expansion_schedule(config)
    for layer in layers:
        attention = getattr(layer, "self_attention_config", None) or getattr(
            layer, "attention_config", None
        )
        if attention is None or isinstance(attention, DisabledSelfAttentionConfig):
            continue
        if isinstance(attention, (MixerAttentionConfig, TokenMixerConfig)):
            attention.sequence_length = _processing_capacity(
                config, attention.sequence_length or 0
            )
        else:
            width = _processing_capacity(config, attention.target_sequence_length or 0)
            attention.target_sequence_length = attention.source_sequence_length = width
            cross = getattr(layer, "cross_attention_config", None)
            if cross is not None:
                cross.target_sequence_length = width


def _processing_capacity(config: ConfigBase, logical: int) -> int:
    """Check restoration tables and reserve room for full slot banks on short prefixes."""
    stages = [config]
    if isinstance(config, NeuronClusterConfig):
        stages.append(_nucleus(config))
    if isinstance(stages[-1], RecurrentCompositionConfig):
        stages.extend(stages[-1].transition_configs())
    stages.extend(
        [
            stage.layer_config
            for stage in stages
            if isinstance(stage, LayerStackConfig) and stage.layer_config is not None
        ]
    )
    capacity = logical
    for stage in stages:
        compression = getattr(stage, "compression_config", None)
        if isinstance(stage, NeuronClusterConfig) and stage.neuron_config is not None:
            compression = stage.neuron_config.sequence_compression_config
        if not isinstance(compression, CompressionConfig):
            continue
        if compression.requires_fixed_sequence:
            raise ValueError(
                "Scheduled expansion requires variable-length restoration."
            )
        slots = compression.max_slots or 0
        decoder = compression.resolved_decoder()
        if isinstance(decoder, CrossAttentionDecoderConfig):
            validator = getattr(decoder.registry_owner(), "VALIDATOR", None)
            if validator is None:
                raise TypeError(
                    "Expansion requires a decoder with capacity validation."
                )
            validator.validate_length(decoder, logical, slots)
        capacity = max(capacity, slots)
    return capacity


def expansion_schedule(config: ConfigBase | None) -> tuple[int, list[ConfigBase]]:
    """Bound logical additions before global clipping, and identify attention templates."""
    if config is None:
        return 0, []
    if isinstance(config, NeuronClusterConfig):
        growth, layers = expansion_schedule(_nucleus(config))
        visits = (config.max_steps or 0) + 1
        if config.sequence_routing_mode is NeuronSequenceRoutingOptions.SEQUENTIAL:
            visits = (
                (config.x_axis_total_neurons or 1)
                * (config.y_axis_total_neurons or 1)
                * (config.z_axis_total_neurons or 1)
            )
        expansion = expansion_config(config)
        if expansion and expansion.policy and expansion.policy.before_neuron:
            visits = expansion.policy.event_count(visits)
        return growth * visits, layers
    expansion = expansion_config(config)
    policy = expansion.policy if expansion else None
    count = (
        (policy.fixed_count if policy else None)
        or (expansion.max_new_tokens if expansion else 0)
        or 0
    )
    if policy and not policy.enabled:
        count = 0
    if isinstance(config, LayerStackConfig):
        growth, layers = expansion_schedule(config.layer_config)
        depth = config.num_layers or 0
        if policy and policy.owner is ExpansionOwner.LAYER:
            return count * policy.event_count(depth), layers
        if policy and policy.owner is ExpansionOwner.NEURON:
            return count, layers
        return depth * growth, layers
    if isinstance(config, RecurrentCompositionConfig) and policy and policy.enabled:
        if policy.owner in (ExpansionOwner.NEURON, ExpansionOwner.RECURRENT):
            layers = [
                layer
                for block in config.transition_configs()
                for layer in expansion_schedule(block)[1]
            ]
            if policy.owner is ExpansionOwner.NEURON:
                return count, layers
            assert expansion is not None
            SequenceExpansion.VALIDATOR.validate_recurrent_placement(
                expansion, path="recurrent", recurrent_config=config
            )
            maximum = RecurrentIterationSchedule.describe(config).maximum_iterations
            return count * (
                1 if policy.on_entry else policy.event_count(maximum)
            ), layers
    if isinstance(config, RecurrentLayerConfig):
        growth, layers = expansion_schedule(config.block_config)
        return (config.max_steps or 0) * growth, layers
    if isinstance(config, TinyRecursiveModelRecurrentConfig):
        growth, layers = expansion_schedule(config.block_config)
        calls = (config.answer_update_count or 0) * (
            (config.latent_updates_per_answer_update or 0) + 1
        )
        return calls * growth, layers
    if isinstance(config, HierarchicalReasoningModelRecurrentConfig):
        high, high_layers = expansion_schedule(config.high_block_config)
        low, low_layers = expansion_schedule(config.low_block_config)
        return (config.high_cycles or 0) * (
            high + (config.low_cycles or 0) * low
        ), high_layers + low_layers
    if isinstance(
        config, (TransformerEncoderBlockLayerConfig, TransformerDecoderBlockLayerConfig)
    ):
        if config.layer_model_config is None:
            raise ValueError("Transformer expansion requires a layer model.")
        return count, [config.layer_model_config]
    return 0, []
