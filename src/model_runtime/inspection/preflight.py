from __future__ import annotations

from collections.abc import Mapping
from enum import Enum
from typing import TYPE_CHECKING, Any, cast

from emperor.config import ConfigBase, ModelConfig
from model_runtime.inspection._compression_estimate import CompressionEstimate
from model_runtime.inspection._config_tree import ConfigTree
from model_runtime.inspection._recurrent_estimate import RecurrentEstimate
from model_runtime.inspection._supervision_estimate import SupervisionEstimate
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

if TYPE_CHECKING:
    from emperor.augmentations.adaptive_parameters import (
        AdaptiveParameterAugmentationConfig,
    )
    from emperor.experiments.classifier import (
        MaskedImageModelConfig,
        MixedImageClassifierConfig,
    )

_DENSE_PARAMETER_ALLOWANCE = 6
_PARAMETER_MEMORY_SHARE_DIVISOR = 2
_CONTEXTUAL_BYTE_FEATURE_WIDTH = 9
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


def _adaptive_image_head_configurations(
    configuration: ModelConfig | None,
) -> tuple[MaskedImageModelConfig | None, MixedImageClassifierConfig | None]:
    if configuration is None:
        return None, None
    from emperor.experiments.classifier import (
        ImageHeadOptions,
        MaskedImageModelConfig,
        MixedImageClassifierConfig,
    )

    if (
        isinstance(configuration, MaskedImageModelConfig)
        and configuration.reconstruction_head_option is ImageHeadOptions.ADAPTIVE_LINEAR
        and not hasattr(configuration, "reconstruction_head_config")
    ):
        return configuration, None
    if (
        isinstance(configuration, MixedImageClassifierConfig)
        and configuration.mixed_image_head_option is ImageHeadOptions.ADAPTIVE_LINEAR
    ):
        return None, configuration
    return None, None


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
        self._configuration = effective_configuration
        self._reconstruction_head_config, self._mixed_image_head_config = (
            _adaptive_image_head_configurations(effective_configuration)
        )
        self._resolved_image_heads = tuple(
            head
            for name in ("classifier_head_config", "reconstruction_head_config")
            if (head := getattr(effective_configuration, name, None)) is not None
        )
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

    def _runtime_value(self, key: str, label: str) -> object:
        if key not in self._supported_keys:
            raise InspectionError(
                f"Inspection {label} declares unknown Runtime Defaults field '{key}'."
            )
        parameter = self._spec.model_parameter(key)
        lock = self._spec.locks_for_preset(self._preset).get(parameter)
        return (
            lock.value
            if lock is not None
            else self._overrides.get(parameter, self._spec.current_value(key))
        )

    def _runtime_flag(self, flag: str, label: str) -> bool:
        value = self._runtime_value(flag, label)
        if not isinstance(value, bool):
            raise InspectionError(f"Inspection {label} requires a boolean '{flag}'.")
        return value

    def _uses_separate_matrix_banks(self) -> bool:
        condition = self._limits.matrix_bank_estimate_when
        if condition is None:
            return False
        key, expected = condition
        if isinstance(expected, bool):
            return self._runtime_flag(key, "matrix-bank estimate") is expected
        actual = self._runtime_value(key, "matrix-bank estimate")
        if isinstance(expected, str):
            # Resolve class selectors only during inspection. Catalog discovery
            # must not import the attention implementation or its training stack.
            expected = self._spec.parse_value(key, expected)
        return actual is expected

    def validate(self, minimum_estimate: int = 0) -> int:
        self._validate_maximum_declarations()
        self._validate_field_values()
        compression = CompressionEstimate(
            self._limits, self._configured_adaptive_head_estimate, ConfigTree.sizes
        )
        supervision = SupervisionEstimate(self._limits)
        if self._configuration is None:
            for key, value in self._overrides.items():
                if not isinstance(value, ConfigBase):
                    continue
                if self._spec.is_supervision_key(key):
                    supervision.validate_sizes(value)
                elif "compression" in key.lower():
                    compression.validate_sizes(value)
        multiplier = self._dense_parameter_multiplier()
        estimate = max(
            minimum_estimate,
            self._parameter_estimate(multiplier)
            + self._recurrent_gate_estimate(multiplier)
            + self._role_estimate(multiplier),
        )
        estimate += self._feedback_estimate(multiplier)
        estimate += compression.total(self._configuration, multiplier)
        if (
            self._configuration is not None
            and "OUTPUT_SUPERVISION_CONFIGS" in self._supported_keys
        ):
            estimate += supervision.total(self._configuration)
        maximum, maximum_source = self._maximum_parameter_estimate()
        if estimate > maximum:
            raise InspectionError(
                f"Inspection estimated parameter count {estimate} exceeds the "
                f"{maximum_source} of {maximum}."
            )
        return estimate

    def _feedback_estimate(self, initial_sites: int) -> int:
        config = self._configuration
        if config is None:
            return 0
        if "FEEDBACK_OPTION" not in self._supported_keys:
            return 0
        from emperor.neuron import LocalLearningBatch, WeightedReadinessVoteConfig

        cluster = LocalLearningBatch.cluster_for(config)
        if cluster is None:
            return 0
        learning = cluster.learning_config
        assert learning is not None
        width = config.hidden_dim
        if width is None:
            raise InspectionError("Neuron feedback requires a resolved hidden_dim.")
        projections = learning.feedback.projections
        heads = projections.readouts()
        per_site = 0
        if isinstance(learning.exit, WeightedReadinessVoteConfig):
            gate = learning.exit.model_config
            per_site = width + 1 if gate is None else self._gate_estimate(gate, width)
        for layer in (
            projections.trunk,
            heads.reconstruction,
            heads.memory,
            heads.synthetic,
        ):
            if layer is None:
                continue
            per_site += width * (width + int(bool(layer.bias_flag)))
            augmentation = getattr(layer, "adaptive_augmentation_config", None)
            if augmentation is not None:
                per_site += self._configured_adaptive_head_estimate(
                    augmentation, width, width
                )
        return initial_sites * per_site

    def _role_estimate(self, initial_sites: int) -> int:
        """Count resolved projections before allocating the cluster or query banks."""
        config = self._configuration
        if (
            config is None
            or "CLUSTER_RESIDUAL_QUERY_MODEL_CONFIG" not in self._supported_keys
        ):
            return 0
        from emperor.layers import AttentionResidualConfig
        from emperor.neuron import NeuronHaltingOwnerOptions

        encoder = getattr(config.experiment_config, "encoder_config", None)
        neuron = getattr(encoder, "neuron_config", None)
        width = config.hidden_dim or 1
        total = 0
        if neuron is not None and encoder is not None:
            gate = getattr(encoder.halting_config, "halting_gate_config", None)
            if gate is not None:
                per_site = (
                    encoder.halting_owner is NeuronHaltingOwnerOptions.WINNING_NEURON
                )
                total += self._gate_estimate(gate, width) * (
                    initial_sites if per_site else 1
                )
            reader = neuron.sequence_residual_config
            if reader is not None and reader.model_config is not None:
                total += initial_sites * self._projection_estimate(
                    reader.model_config, width
                )
            encoder = neuron.nucleus_config.model_config
        # The structured recurrent gate is already included by _recurrent_gate_estimate.
        if self._overrides.get("recurrent_halting_model_option") is not None:
            gate = getattr(
                getattr(encoder, "halting_config", None), "halting_gate_config", None
            )
            if gate is not None:
                total += initial_sites * self._gate_estimate(gate, width)
        history = getattr(encoder, "residual_config", None)
        if (
            isinstance(history, AttentionResidualConfig)
            and history.model_config is not None
        ):
            copies = (
                1
                if history.share_model_flag
                else (getattr(encoder, "max_steps", 1) or 1)
            )
            total += (
                initial_sites
                * copies
                * self._projection_estimate(history.model_config, width)
            )
        return total

    def _projection_estimate(self, model: ConfigBase, width: int) -> int:
        from emperor.layers import LayerStackConfig

        if isinstance(model, LayerStackConfig):
            return self._gate_estimate(model, width)
        augmentation = getattr(model, "adaptive_augmentation_config", None)
        cost = width * (width + 1)
        if augmentation is not None:
            cost += self._configured_adaptive_head_estimate(augmentation, width, width)
        return cost

    def _recurrent_gate_estimate(self, initial_sites: int) -> int:
        key = "RECURRENT_HALTING_MODEL_CONFIG"
        if key not in self._supported_keys:
            return 0
        gate = self._runtime_value(key, "recurrent gate")
        if not isinstance(gate, ConfigBase):
            return 0
        width = self._effective_by_key.get("MODEL_DIM") or self._effective_by_key.get(
            "HIDDEN_DIM"
        )
        if not isinstance(width, int):
            raise InspectionError("Recurrent ACT requires a resolved feature width.")
        copies = initial_sites + int("DECODER_NUM_LAYERS" in self._supported_keys)
        return copies * self._gate_estimate(gate, width)

    def _gate_estimate(self, gate: ConfigBase, width: int) -> int:
        from emperor.augmentations.adaptive_parameters import AdaptiveLinearLayerConfig
        from emperor.layers import LayerStackConfig

        if not isinstance(gate, LayerStackConfig):
            raise InspectionError("Expected a LayerStackConfig for a scalar gate.")
        for name, value in ConfigTree.sizes(gate):
            limit = self._limits.maximum_for(name)
            if limit is not None and value > limit:
                raise InspectionError(
                    f"Gate field '{name}' value {value} exceeds the Inspection maximum of {limit}."
                )
        depth = gate.num_layers or 1
        size = max(width, gate.hidden_dim or width)
        estimate = _DENSE_PARAMETER_ALLOWANCE * depth * size * (size + 1)
        layer = gate.layer_config.layer_model_config if gate.layer_config else None
        if (
            isinstance(layer, AdaptiveLinearLayerConfig)
            and layer.adaptive_augmentation_config is not None
        ):
            estimate += depth * self._configured_adaptive_head_estimate(
                layer.adaptive_augmentation_config, size, size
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
        reconstruction = self._reconstruction_head_config
        mixed = self._mixed_image_head_config
        for config_key, value in self._effective.values():
            if (
                config_key.startswith("RECONSTRUCTION_HEAD_")
                and (
                    reconstruction is None
                    or reconstruction.reconstruction_head_adaptive_config is not None
                )
            ) or (
                config_key.startswith("MIXED_IMAGE_HEAD_")
                and (
                    mixed is None or mixed.mixed_image_head_adaptive_config is not None
                )
            ):
                continue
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
        expert_projections = 3 * backbone_depth * expert_count * expert_depth
        attention_projections = 4 * backbone_depth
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
            effective,
            (
                "sequence_expansion_positional_embedding_num_embeddings",
                "sequence_expansion_max_new_tokens",
                "sequence_expansion_budget",
                "continuation_length",
            ),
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
                else ("output_weight_mixture_num_experts",),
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
        transitions = RecurrentEstimate(
            self._limits,
            self._supported_keys,
            self._effective_by_key,
            self._runtime_value,
            self._configured_adaptive_head_estimate,
            _DENSE_PARAMETER_ALLOWANCE,
        )
        return (
            shared_estimate
            + transitions.total(hidden_dimension, dense_estimate + bank_estimate)
            * dense_multiplier
            + self._reconstruction_head_estimate()
            + self._mixed_image_head_estimate()
            + self._resolved_image_head_estimate()
        )

    def _resolved_image_head_estimate(self) -> int:
        return sum(
            self._configured_adaptive_head_estimate(
                augmentation, head.input_dim or 0, head.output_dim or 0
            )
            for head in self._resolved_image_heads
            if (augmentation := getattr(head, "adaptive_augmentation_config", None))
            is not None
        )

    def _reconstruction_head_estimate(self) -> int:
        config = self._reconstruction_head_config
        if config is None:
            return 0
        if config.reconstruction_head_adaptive_config is not None:
            return self._configured_adaptive_head_estimate(
                config.reconstruction_head_adaptive_config,
                config.hidden_dim or 0,
                config.output_dim or 0,
            )
        from emperor.experiments.classifier import ReconstructionHeadBiasOptions

        bank_size = config.reconstruction_head_bank_size
        if bank_size is None:
            attention_counts = _positive_ints_ending_with(
                self._effective, "attn_weight_mixture_num_experts"
            )
            bank_size = max(
                (config.DEFAULT_RECONSTRUCTION_HEAD_BANK_SIZE, *attention_counts)
            )
        hidden_dim = config.hidden_dim or 0
        output_dim = config.output_dim or 0
        generator_widths = _positive_ints_ending_with(
            self._effective,
            (
                "adaptive_generator_stack_hidden_dim",
                "weight_generator_stack_hidden_dim",
                "weight_mixture_router_generator_stack_hidden_dim",
                "bias_generator_stack_hidden_dim",
            ),
        )
        generator_width = max((hidden_dim, *generator_widths))
        scorer_depth = config.reconstruction_head_matrix_scorer_depth or 1
        bias_depth = config.reconstruction_head_bias_generator_depth or 1
        if config.reconstruction_head_bias_option in (
            ReconstructionHeadBiasOptions.DISABLED,
            ReconstructionHeadBiasOptions.STATIC,
        ):
            bias_depth = 1
        additional_hidden_layers = (scorer_depth - 1) + (bias_depth - 1)
        return (
            bank_size * hidden_dim * output_dim
            + additional_hidden_layers * generator_width**2
        )

    def _mixed_image_head_estimate(self) -> int:
        config = self._mixed_image_head_config
        if config is None:
            return 0
        if config.mixed_image_head_adaptive_config is not None:
            return self._configured_adaptive_head_estimate(
                config.mixed_image_head_adaptive_config,
                config.hidden_dim or 0,
                config.output_dim or 0,
            )
        from emperor.experiments.classifier import ImageHeadBiasOptions

        bank_size = config.mixed_image_head_bank_size or config.DEFAULT_NUM_EXPERTS
        scorer_depth = (
            config.mixed_image_head_matrix_scorer_depth
            or config.DEFAULT_SCORER_NUM_LAYERS
        )
        hidden_dim = config.hidden_dim or 0
        output_dim = config.output_dim or 0
        generator_output_widths = (scorer_depth - 1) * hidden_dim + bank_size
        bias_option = config.mixed_image_head_bias_option
        bias_depth = config.mixed_image_head_bias_generator_depth
        if bias_option is ImageHeadBiasOptions.GENERATED or (
            bias_option is None and bias_depth is not None
        ):
            generator_output_widths += ((bias_depth or 1) - 1) * hidden_dim + output_dim
        return (
            bank_size * hidden_dim * output_dim
            + (hidden_dim + 1) * generator_output_widths
        )

    def _configured_adaptive_head_estimate(
        self, config: AdaptiveParameterAugmentationConfig, inputs: int, outputs: int
    ) -> int:
        from emperor.augmentations.adaptive_parameters import (
            HypernetworkDynamicWeightConfig,
            LayeredWeightedBankDynamicWeightConfig,
            MatrixBiasMixtureConfig,
            MatrixWeightsMixtureConfig,
            SoftWeightedBankDynamicWeightConfig,
            WeightedBankDynamicBiasConfig,
        )

        generator_width = inputs
        layers = 0
        depth_copies = 1
        for field, value in ConfigTree.sizes(config):
            maximum = self._limits.maximum_for(field)
            if field == "generator_depth":
                maximum = self._limits.maximum_layer_count
                depth_copies = max(depth_copies, value)
            elif field in {"group_count", "chunk_size"}:
                maximum = self._limits.maximum_sequence_length
            if maximum is not None and value > maximum:
                raise InspectionError(
                    f"Adaptive head field '{field}' value {value} exceeds "
                    f"the Inspection maximum of {maximum}."
                )
            if field in {"hidden_dim", "model_dim", "embedding_dim"}:
                generator_width = max(generator_width, value)
            elif field == "num_layers":
                layers += value

        bank_parameters = 0
        generated_width = 0
        weight = config.weight_config
        if isinstance(weight, MatrixWeightsMixtureConfig):
            experts = weight.num_experts or 0
            bank_parameters += experts * inputs * outputs
            generated_width += experts
        elif isinstance(weight, HypernetworkDynamicWeightConfig):
            generated_width += (weight.generator_depth or 1) * inputs * outputs
        elif isinstance(
            weight,
            (
                LayeredWeightedBankDynamicWeightConfig,
                SoftWeightedBankDynamicWeightConfig,
            ),
        ):
            factor = getattr(weight.bank_expansion_factor, "value", 1)
            bank_rows = (weight.generator_depth or 1) * factor * inputs
            bank_parameters += bank_rows * outputs
            generated_width += bank_rows * (
                inputs if isinstance(weight, SoftWeightedBankDynamicWeightConfig) else 1
            )
        elif weight is not None:
            generated_width += (weight.generator_depth or 1) * (inputs + outputs)

        bias = config.bias_config
        if isinstance(bias, MatrixBiasMixtureConfig):
            experts = bias.num_experts or 0
            bank_parameters += experts * outputs
            generated_width += experts
        elif isinstance(bias, WeightedBankDynamicBiasConfig):
            factor = getattr(bias.bank_expansion_factor, "value", 1)
            bank_parameters += factor * outputs
            generated_width += factor
        elif bias is not None:
            generated_width += outputs

        if config.diagonal_config is not None:
            generated_width += inputs + outputs
        if config.mask_config is not None:
            generated_width += inputs + outputs
        if config.grouping_config is not None:
            generated_width += 2 * inputs
        generator_parameters = (generator_width + 1) * (
            generated_width
            + _DENSE_PARAMETER_ALLOWANCE * layers * depth_copies * generator_width
        )
        return bank_parameters + generator_parameters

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
        if overrides.get("cluster_regions") is not None:
            from model_runtime.packages._cluster_regions import RegionalModels

            regions = RegionalModels.resolve(package, preset, overrides)
            for values in regions.edits().values():
                estimate = _InspectionPreflight(
                    package, values, preset, memory_limit_bytes, validated_configuration
                ).validate()
                raw_estimate = max(raw_estimate, estimate)
        if validated_configuration is None:
            return raw_estimate
        try:
            package.validate_expansion(validated_configuration)
        except (ValueError, TypeError) as error:
            raise InspectionError(str(error)) from error
        return _InspectionPreflight(
            package,
            overrides,
            preset,
            memory_limit_bytes,
            validated_configuration,
        ).validate(minimum_estimate=raw_estimate)
    except RuntimeDefaultsError as exc:
        raise_runtime_defaults_inspection_error(exc)


__all__ = ["preflight_inspection_configuration"]
