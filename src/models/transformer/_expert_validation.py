from __future__ import annotations

import math
from numbers import Integral, Real
from typing import Final, Protocol

from emperor.experts import (
    MixtureOfExpertsConfig,
    SoftMixtureOfExpertsConfig,
    SparseTopKMixtureOfExpertsConfig,
)
from models.transformer._attention import attention_enabled

from ._submodule import PathSettings, StackSettings


class _OptionalDimensions(Protocol):
    hidden_dim: Final[int | None]
    num_layers: Final[int | None]
    dropout_probability: Final[float | None]


class _StackCounts(Protocol):
    num_layers: Final[int]
    recurrent_max_steps: Final[int]


class _AttentionPath(PathSettings[_OptionalDimensions, StackSettings], Protocol):
    num_heads: Final[int]
    enabled_flag: Final[bool]


class _Experts(Protocol):
    use_kv_expert_models_flag: Final[bool | None]
    expert_option: Final[type[MixtureOfExpertsConfig]]
    slots_per_expert: Final[int]
    num_experts: Final[int]
    top_k: Final[int]
    switch_loss_weight: Final[float]
    capacity_factor: Final[float]


class ExpertSettings(Protocol):
    batch_size: Final[int]
    learning_rate: Final[float]
    vocab_size: Final[int]
    model_dim: Final[int]
    source_sequence_length: Final[int]
    target_sequence_length: Final[int]
    dropout_probability: Final[float]
    encoder_options: Final[_StackCounts]
    decoder_options: Final[_StackCounts]
    encoder_attention_options: Final[_AttentionPath]
    decoder_self_attention_options: Final[_AttentionPath]
    decoder_cross_attention_options: Final[_AttentionPath]
    encoder_feed_forward_options: Final[
        PathSettings[_OptionalDimensions, StackSettings]
    ]
    decoder_feed_forward_options: Final[
        PathSettings[_OptionalDimensions, StackSettings]
    ]
    attention_expert_options: Final[_Experts]
    feed_forward_expert_options: Final[_Experts]


def _positive_integer(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer.")
    if value <= 0:
        raise ValueError(f"{name} must be positive.")


def _number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a number.")
    resolved = float(value)
    if not math.isfinite(resolved):
        raise ValueError(f"{name} must be finite.")
    return resolved


def _positive_number(name: str, value: object) -> None:
    if _number(name, value) <= 0:
        raise ValueError(f"{name} must be positive.")


def _non_negative_number(name: str, value: object) -> None:
    if _number(name, value) < 0:
        raise ValueError(f"{name} must be non-negative.")


def _probability(name: str, value: object) -> None:
    resolved = _number(name, value)
    if not 0.0 <= resolved <= 1.0:
        raise ValueError(f"{name} must be in [0.0, 1.0].")


def _optional_positive_integer(name: str, value: object | None) -> None:
    if value is not None:
        _positive_integer(name, value)


def _optional_positive_number(name: str, value: object | None) -> None:
    if value is not None:
        _positive_number(name, value)


def _validate_controller_stack(name: str, options: _OptionalDimensions) -> None:
    _optional_positive_integer(f"{name}_hidden_dim", options.hidden_dim)
    _optional_positive_integer(f"{name}_num_layers", options.num_layers)
    if options.dropout_probability is not None:
        _probability(
            f"{name}_dropout_probability",
            options.dropout_probability,
        )


def _validate_path(
    name: str, options: PathSettings[_OptionalDimensions, StackSettings]
) -> None:
    stack = options.stack_options
    _positive_integer(f"{name}_stack_hidden_dim", stack.hidden_dim)
    _positive_integer(f"{name}_num_layers", stack.num_layers)
    _probability(f"{name}_stack_dropout_probability", stack.dropout_probability)
    controllers = options.layer_controller_options
    _probability(f"{name}_halting_threshold", controllers.halting_threshold)
    _probability(f"{name}_halting_dropout", controllers.halting_dropout)
    _validate_controller_stack(f"{name}_gate_stack", controllers.gate_stack_options)
    _validate_controller_stack(
        f"{name}_halting_stack",
        controllers.halting_stack_options,
    )

    memory = options.dynamic_memory_options
    _optional_positive_number(
        f"{name}_memory_test_time_training_learning_rate",
        memory.memory_test_time_training_learning_rate,
    )
    _optional_positive_integer(
        f"{name}_memory_test_time_training_num_inner_steps",
        memory.memory_test_time_training_num_inner_steps,
    )
    _validate_controller_stack(f"{name}_memory_stack", memory.memory_stack_options)

    recurrent = options.recurrent_controller_options
    _positive_integer(f"{name}_recurrent_max_steps", recurrent.recurrent_max_steps)
    _probability(
        f"{name}_recurrent_halting_threshold",
        recurrent.recurrent_halting_threshold,
    )
    _probability(
        f"{name}_recurrent_halting_dropout",
        recurrent.recurrent_halting_dropout,
    )
    _validate_controller_stack(
        f"{name}_recurrent_gate_stack",
        recurrent.recurrent_gate_stack_options,
    )
    _validate_controller_stack(
        f"{name}_recurrent_halting_stack",
        recurrent.recurrent_halting_stack_options,
    )


def _validate_experts(name: str, options: _Experts) -> None:
    _positive_integer(f"{name}_num_experts", options.num_experts)
    if options.expert_option is SoftMixtureOfExpertsConfig:
        _positive_integer(f"{name}_slots_per_expert", options.slots_per_expert)
        return
    _non_negative_number(f"{name}_switch_loss_weight", options.switch_loss_weight)
    if options.expert_option is SparseTopKMixtureOfExpertsConfig:
        _positive_integer(f"{name}_top_k", options.top_k)
        if options.top_k >= options.num_experts:
            raise ValueError(f"{name}_top_k must be less than {name}_num_experts.")
        _non_negative_number(f"{name}_capacity_factor", options.capacity_factor)


def validate_runtime(runtime: ExpertSettings) -> None:
    _positive_integer("batch_size", runtime.batch_size)
    _positive_number("learning_rate", runtime.learning_rate)
    _positive_integer("vocab_size", runtime.vocab_size)
    if runtime.vocab_size <= 3:
        raise ValueError("vocab_size must be greater than the PAD/BOS/EOS token IDs.")
    _positive_integer("model_dim", runtime.model_dim)
    for name, length in (
        ("source_sequence_length", runtime.source_sequence_length),
        ("target_sequence_length", runtime.target_sequence_length),
    ):
        _positive_integer(name, length)
        if length < 2:
            raise ValueError(f"{name} must be at least 2.")
    _probability("dropout_probability", runtime.dropout_probability)

    for name, options in (
        ("encoder", runtime.encoder_options),
        ("decoder", runtime.decoder_options),
    ):
        _positive_integer(f"{name}_num_layers", options.num_layers)
        _positive_integer(f"{name}_recurrent_max_steps", options.recurrent_max_steps)

    attention_paths = (
        ("encoder_attn", runtime.encoder_attention_options),
        ("decoder_self_attn", runtime.decoder_self_attention_options),
        ("decoder_cross_attn", runtime.decoder_cross_attention_options),
    )
    for name, options in attention_paths:
        if not attention_enabled(name, options):
            continue
        _positive_integer(f"{name}_num_heads", options.num_heads)
        if runtime.model_dim % options.num_heads:
            raise ValueError(f"{name}_num_heads must divide model_dim.")
        _validate_path(name, options)
        if (
            name != "decoder_cross_attn"
            and runtime.attention_expert_options.use_kv_expert_models_flag is not False
        ):
            layer = options.layer_controller_options
            recurrent = options.recurrent_controller_options
            if (
                layer.stack_gate_flag and layer.gate_composition_option is not None
            ) or (
                recurrent.recurrent_flag
                and recurrent.recurrent_stack_gate_flag
                and recurrent.recurrent_gate_composition_option is not None
            ):
                raise ValueError(
                    f"{name} gate composition requires expert_attention_use_kv_expert_models_flag=False."
                )

    for name, options in (
        ("encoder_ff", runtime.encoder_feed_forward_options),
        ("decoder_ff", runtime.decoder_feed_forward_options),
    ):
        _validate_path(name, options)

    if (
        runtime.attention_expert_options.use_kv_expert_models_flag
        and not runtime.encoder_attention_options.enabled_flag
        and not runtime.decoder_self_attention_options.enabled_flag
    ):
        raise ValueError(
            "Transformer expert key/value projections require self-attention."
        )
    _validate_experts("attention_expert", runtime.attention_expert_options)
    _validate_experts("feed_forward_expert", runtime.feed_forward_expert_options)
