from __future__ import annotations

from collections.abc import Mapping
from enum import Enum
from typing import Any, cast

from emperor.config import ModelConfig
from model_runtime.inspection.errors import InspectionError
from model_runtime.inspection.runtime_defaults import (
    RuntimeDefaultsSpec,
    raise_runtime_defaults_inspection_error,
    runtime_defaults_spec,
)
from model_runtime.packages import ModelPackage, RuntimeDefaultsError
from model_runtime.packages.inspection_limits import (
    ESTIMATED_PARAMETER_RESIDENCY_BYTES,
    InspectionFieldProductLimit,
)

_DENSE_PARAMETER_ALLOWANCE = 6
_PARAMETER_MEMORY_SHARE_DIVISOR = 2
_CONTEXTUAL_BYTE_FEATURE_WIDTH = 9  # Eight bits and a byte-presence mask.
_WEIGHT_BANK_COUNT = "weight_mixture_num_experts"
_BIAS_BANK_COUNT = "bias_mixture_num_experts"
_BACKBONE_LAYER_FIELDS = (
    "stack_num_layers",
    "encoder_stack_num_layers",
    "decoder_stack_num_layers",
)
_EFFECTIVE_CONFIGURATION_FIELDS = (
    ("input_dim", "INPUT_DIM"),
    ("hidden_dim", "HIDDEN_DIM"),
    ("output_dim", "OUTPUT_DIM"),
    ("sequence_length", "SEQUENCE_LENGTH"),
)


def _numeric(value: Any) -> int | float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value


def _effective_values(
    spec: RuntimeDefaultsSpec,
    overrides: Mapping[str, Any],
    preset: Enum,
    effective_configuration: ModelConfig | None = None,
) -> dict[str, tuple[str, int | float]]:
    effective: dict[str, tuple[str, int | float]] = {}
    for config_key in spec.supported_keys:
        model_param = spec.model_parameter(config_key)
        value = overrides.get(model_param, spec.current_value(config_key))
        numeric = _numeric(value)
        if numeric is not None:
            effective[model_param] = (config_key, numeric)

    for model_param, lock in spec.locks_for_preset(preset).items():
        numeric = _numeric(lock.value)
        if numeric is not None:
            config_key = spec.resolve_key(model_param) or model_param.upper()
            effective[model_param] = (config_key, numeric)

    if effective_configuration is not None:
        for field_name, config_key in _EFFECTIVE_CONFIGURATION_FIELDS:
            numeric = _numeric(getattr(effective_configuration, field_name))
            if numeric is not None:
                effective[field_name] = (config_key, numeric)
    return effective


def _positive_ints_ending_with(
    effective: Mapping[str, tuple[str, int | float]],
    suffixes: str | tuple[str, ...],
    *,
    exclude: tuple[str, ...] = (),
) -> tuple[int, ...]:
    return tuple(
        int(value)
        for model_param, (_, value) in effective.items()
        if model_param.endswith(suffixes)
        and not model_param.endswith(exclude)
        and isinstance(value, int)
        and not isinstance(value, bool)
        and value > 0
    )


def _field_product(
    effective_by_key: Mapping[str, int | float],
    factors: tuple[tuple[str, ...], ...],
) -> int | None:
    product = 1
    for alternatives in factors:
        value = next(
            (effective_by_key[key] for key in alternatives if key in effective_by_key),
            None,
        )
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            return None
        product *= value
    return product


class _InspectionPreflight:
    def __init__(
        self,
        package: ModelPackage,
        overrides: Mapping[str, Any],
        preset: Enum,
        memory_limit_bytes: int | None,
        effective_configuration: ModelConfig | None = None,
    ) -> None:
        self._spec = runtime_defaults_spec(package)
        self._limits = self._spec.inspection_limits
        self._effective = _effective_values(
            self._spec,
            overrides,
            preset,
            effective_configuration,
        )
        self._effective_by_key = {
            config_key.upper(): value for config_key, value in self._effective.values()
        }
        self._supported_keys = {key.upper() for key in self._spec.supported_keys}
        self._memory_limit_bytes = memory_limit_bytes
        self._overrides = overrides
        self._preset = preset
        self._separate_matrix_banks = self._uses_separate_matrix_banks()
        self._estimate_values = self._effective
        if "CLUSTER_FLAG" in self._supported_keys and not self._runtime_flag(
            "CLUSTER_FLAG", "parameter estimate"
        ):
            self._estimate_values = {
                key: value
                for key, value in self._effective.items()
                if not key.startswith("cluster_")
            }

    def _runtime_flag(self, flag: str, label: str) -> bool:
        if flag not in self._supported_keys:
            raise InspectionError(
                f"Inspection {label} declares unknown Runtime Defaults field '{flag}'."
            )
        parameter = self._spec.model_parameter(flag)
        lock = self._spec.locks_for_preset(self._preset).get(parameter)
        value = (
            lock.value
            if lock is not None
            else self._overrides.get(parameter, self._spec.current_value(flag))
        )
        if not isinstance(value, bool):
            raise InspectionError(f"Inspection {label} requires a boolean '{flag}'.")
        return value

    def _uses_separate_matrix_banks(self) -> bool:
        if flag := self._limits.matrix_bank_estimate_when_true:
            return self._runtime_flag(flag, "matrix-bank estimate")
        if flag := self._limits.matrix_bank_estimate_when_false:
            return not self._runtime_flag(flag, "matrix-bank estimate")
        return False

    def validate(self) -> int:
        self._validate_maximum_declarations()
        self._validate_field_values()
        multiplier = self._dense_parameter_multiplier()
        estimate = self._parameter_estimate(multiplier)
        maximum, maximum_source = self._maximum_parameter_estimate()
        if estimate > maximum:
            raise InspectionError(
                f"Inspection estimated parameter count {estimate} exceeds the "
                f"{maximum_source} of {maximum}."
            )
        return estimate

    def _validate_maximum_declarations(self) -> None:
        unknown_keys = sorted(set(self._limits.field_maximums) - self._supported_keys)
        if unknown_keys:
            raise InspectionError(
                "Inspection field maximums declare unknown Runtime Defaults "
                f"field(s): {', '.join(unknown_keys)}."
            )

    def _validate_field_values(self) -> None:
        for config_key, value in self._effective.values():
            maximum = self._limits.maximum_for(config_key)
            if maximum is not None and value > maximum:
                raise InspectionError(
                    f"Runtime Defaults field '{config_key}' value {value} exceeds "
                    f"the Inspection maximum of {maximum}."
                )

    def _validate_product_keys(
        self,
        product_limit: InspectionFieldProductLimit,
    ) -> None:
        for alternatives in product_limit.factors:
            for field_key in alternatives:
                if field_key not in self._supported_keys:
                    raise InspectionError(
                        f"Inspection product '{product_limit.label}' declares "
                        f"unknown Runtime Defaults field '{field_key}'."
                    )

    def _dense_parameter_multiplier(self) -> int:
        multiplier = 1
        for product_limit in self._limits.field_product_limits:
            self._validate_product_keys(product_limit)
            if product_limit.enabled_when and not self._runtime_flag(
                product_limit.enabled_when, f"product '{product_limit.label}'"
            ):
                continue
            product = _field_product(
                self._effective_by_key,
                product_limit.factors,
            )
            if product is None:
                raise InspectionError(
                    f"Inspection product '{product_limit.label}' could not resolve "
                    "positive integer Runtime Defaults factors."
                )
            if product > product_limit.maximum:
                raise InspectionError(
                    f"Runtime Defaults {product_limit.label} {product} exceeds "
                    f"the Inspection maximum of {product_limit.maximum}."
                )
            if product_limit.repeats_dense_parameter_estimate:
                multiplier *= product
        return multiplier

    def _parameter_bank_estimate(
        self, hidden_dimension: int, layer_count: int, expert_count: int
    ) -> int:
        effective = self._estimate_values
        weight_count = max(
            _positive_ints_ending_with(effective, _WEIGHT_BANK_COUNT), default=0
        )
        bias_count = max(
            _positive_ints_ending_with(effective, _BIAS_BANK_COUNT), default=0
        )
        bank_parameters = hidden_dimension * (
            hidden_dimension * weight_count + bias_count
        )
        if not bank_parameters:
            return 0

        backbone_depth = max(
            1,
            sum(
                value
                for key, (_, value) in effective.items()
                if key in _BACKBONE_LAYER_FIELDS
                and isinstance(value, int)
                and value > 0
            ),
        )
        expert_depth = max(
            _positive_ints_ending_with(
                effective,
                ("expert_stack_num_layers", "ff_num_layers", "ff_stack_num_layers"),
            ),
            default=1,
        )
        # Budget the two feed-forward arms and an additional adaptive router
        # projection per expert layer at each backbone layer.
        expert_projections = 3 * backbone_depth * expert_count * expert_depth
        attention_projections = 4 * backbone_depth  # Separate Q, K, V, and output.
        return (
            layer_count + expert_projections + attention_projections
        ) * bank_parameters

    def _parameter_estimate(self, dense_multiplier: int) -> int:
        effective = self._estimate_values
        hidden_dimension = max(
            _positive_ints_ending_with(
                effective,
                ("hidden_dim", "model_dim", "embedding_dim"),
            ),
            default=0,
        )
        input_dimensions = _positive_ints_ending_with(effective, "input_dim")
        output_dimensions = _positive_ints_ending_with(
            effective,
            "output_dim",
        )
        vocabulary_sizes = _positive_ints_ending_with(
            effective,
            "vocab_size",
        )
        sequence_lengths = _positive_ints_ending_with(
            effective,
            "sequence_length",
        )
        layer_count = max(
            1,
            sum(_positive_ints_ending_with(effective, "num_layers")),
        )
        expansion_position_counts = _positive_ints_ending_with(
            effective, "sequence_expansion_positional_embedding_num_embeddings"
        )
        byte_positions = _positive_ints_ending_with(
            effective, "hierarchical_max_token_bytes"
        )
        contextual_byte_counts = _positive_ints_ending_with(
            effective, "contextual_embedding_max_token_bytes"
        )
        expert_count = max(
            _positive_ints_ending_with(
                effective,
                "num_experts",
                exclude=(_WEIGHT_BANK_COUNT, _BIAS_BANK_COUNT)
                if self._separate_matrix_banks
                else (),
            ),
            default=1,
        )
        embedding_and_io_width = sum(
            (
                *input_dimensions,
                *output_dimensions,
                *vocabulary_sizes,
                *sequence_lengths,
                layer_count * sum(expansion_position_counts),
                *byte_positions,
                _CONTEXTUAL_BYTE_FEATURE_WIDTH * sum(contextual_byte_counts),
            )
        )
        shared_estimate = hidden_dimension * embedding_and_io_width
        dense_estimate = (
            _DENSE_PARAMETER_ALLOWANCE
            * hidden_dimension
            * hidden_dimension
            * layer_count
            * expert_count
        )
        bank_estimate = (
            self._parameter_bank_estimate(hidden_dimension, layer_count, expert_count)
            if self._separate_matrix_banks
            else 0
        )
        return shared_estimate + (dense_estimate + bank_estimate) * dense_multiplier

    def _maximum_parameter_estimate(self) -> tuple[int, str]:
        maximum = self._limits.maximum_parameter_estimate
        maximum_source = "Model Package limit"
        if self._memory_limit_bytes is not None:
            memory_derived_maximum = self._memory_limit_bytes // (
                _PARAMETER_MEMORY_SHARE_DIVISOR * ESTIMATED_PARAMETER_RESIDENCY_BYTES
            )
            if memory_derived_maximum < maximum:
                maximum = memory_derived_maximum
                maximum_source = "memory-derived maximum"
        return maximum, maximum_source


def preflight_inspection_configuration(
    package: ModelPackage,
    overrides: Mapping[str, Any],
    preset: Enum,
    *,
    memory_limit_bytes: int | None = None,
    effective_configuration: ModelConfig | None = None,
) -> int:
    """Validate construction bounds and return a structural parameter estimate."""

    untrusted_configuration = cast(object, effective_configuration)
    if untrusted_configuration is None:
        validated_configuration = None
    elif isinstance(untrusted_configuration, ModelConfig):
        validated_configuration = untrusted_configuration
    else:
        raise TypeError("Inspection effective configuration must be a ModelConfig.")
    try:
        raw_estimate = _InspectionPreflight(
            package,
            overrides,
            preset,
            memory_limit_bytes,
        ).validate()
        if validated_configuration is None:
            return raw_estimate
        effective_estimate = _InspectionPreflight(
            package,
            overrides,
            preset,
            memory_limit_bytes,
            validated_configuration,
        ).validate()
        return max(raw_estimate, effective_estimate)
    except RuntimeDefaultsError as exc:
        raise_runtime_defaults_inspection_error(exc)


__all__ = ["preflight_inspection_configuration"]
