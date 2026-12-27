from dataclasses import replace
from typing import TYPE_CHECKING, cast

import torch

from emperor._validation import ValidatorBase
from emperor.attention._grouping_validation import AttentionGroupingValidator
from emperor.attention._memory.validation import AttentionSourceMemoryValidator
from emperor.attention._shape_validation import AttentionValidatorBase

if TYPE_CHECKING:
    from torch import Tensor

    from emperor.attention._base import MultiHeadAttentionAbstract
    from emperor.attention._config import MultiHeadAttentionConfig
    from emperor.attention._runtime import (
        MultiHeadAttentionInputs,
    )


class MultiHeadAttentionValidator(
    AttentionValidatorBase, AttentionGroupingValidator, ValidatorBase
):
    MEMORY_VALIDATOR = AttentionSourceMemoryValidator
    PROJECTION_ROLES = ("query", "key", "value", "output")
    OPTIONAL_FIELDS = {
        "projection_model_config",
        "query_model_config",
        "key_model_config",
        "value_model_config",
        "output_model_config",
        "relative_positional_embedding_config",
        "batch_first_flag",
        "source_memory_flag",
        "source_memory_config",
    }

    @staticmethod
    def validate_overrides(config: object, overrides: object) -> None:
        from emperor.attention._config import MultiHeadAttentionConfig

        if overrides is not None and type(overrides) not in (
            type(config),
            MultiHeadAttentionConfig,
        ):
            raise TypeError(
                f"Attention overrides must be {type(config).__name__} or "
                f"MultiHeadAttentionConfig, received {type(overrides).__name__}."
            )

    @classmethod
    def validate(cls, model: "MultiHeadAttentionAbstract") -> None:
        cls.validate_required_fields(model.cfg)
        cls.validate_field_types(model.cfg)
        cls.validate_batch_first_flag(model.batch_first_flag)
        cls.validate_integer_dimension_types(model)
        cls.validate_projection_dimensions(model)
        cls.validate_dropout_probability(model.dropout_probability)
        cls.validate_target_dtype(model.target_dtype)
        cls.validate_nested_configurations(model.cfg)
        cls.validate_relative_configuration(model)
        cls.validate_source_memory(model)
        cls.validate_dimensions(
            batch_size=model.batch_size,
            num_heads=model.num_heads,
            embedding_dim=model.embedding_dim,
            target_sequence_length=model.target_sequence_length,
            source_sequence_length=model.source_sequence_length,
        )
        cls.validate_head_divisibility(model)
        cls.validate_grouping_configuration(model)
        cls.validate_projection_roles(model.cfg)
        cls.validate_projection_isolation(model.cfg)

    @classmethod
    def validate_projection_roles(cls, cfg: "MultiHeadAttentionConfig") -> None:
        from emperor.experts import MixtureOfExpertsModelConfig
        from emperor.layers import LayerStackConfig, RecurrentCompositionConfig
        from emperor.linears import LinearLayerConfig

        shapes = cfg.projection_shapes()
        for role in cls.PROJECTION_ROLES:
            name = f"{role}_model_config"
            template = getattr(cfg, name)
            if template is None:
                continue
            if not isinstance(
                template,
                (
                    LayerStackConfig,
                    RecurrentCompositionConfig,
                    LinearLayerConfig,
                    MixtureOfExpertsModelConfig,
                ),
            ):
                raise TypeError(
                    f"{name} requires a linear layer, layer stack, recurrent composition or expert model config."
                )
            if role not in shapes:
                raise ValueError(f"{name} is unused by this projection strategy.")
        checked: set[tuple[int, int, int]] = set()
        for role, (inputs, outputs) in shapes.items():
            template = cfg.projection_template(role)
            if template is None:
                raise ValueError(
                    f"projection_model_config is required for the {role} projection."
                )
            if isinstance(template, RecurrentCompositionConfig) and role in (
                "qkv",
                "key_value",
            ):
                # The Self validator owns the existing fused-strategy error.
                continue
            signature = (id(template), inputs, outputs)
            if signature not in checked:
                cls.validate_projection_state(template, cfg.projection_field(role))
                cls.validate_projection_stack(template, inputs, outputs)
                checked.add(signature)

    @staticmethod
    def validate_projection_state(template: object, path: str) -> None:
        from emperor.experts import (
            MixtureOfExpertsLayerConfig,
            MixtureOfExpertsModelConfig,
            RoutingInitializationMode,
            TokenMixtureOfExpertsConfig,
        )
        from emperor.layers import LayerStackConfig

        if isinstance(template, LayerStackConfig) and isinstance(
            template.layer_config, MixtureOfExpertsLayerConfig
        ):
            raise ValueError(
                f"{path} requires a MixtureOfExpertsModelConfig to carry expert assignments."
            )
        if isinstance(template, MixtureOfExpertsModelConfig) and isinstance(
            template.stack_config, LayerStackConfig
        ):
            leaf = getattr(
                template.stack_config.layer_config, "layer_model_config", None
            )
            if isinstance(leaf, TokenMixtureOfExpertsConfig) and (
                leaf.routing_initialization_mode is RoutingInitializationMode.DISABLED
                or leaf.compute_expert_mixture_flag is not True
            ):
                raise ValueError(
                    f"{path} requires internal routing and a reduced mixture per token."
                )

    @classmethod
    def validate_projection_stack(
        cls, template: object, input_dim: int, output_dim: int
    ) -> None:
        from emperor.augmentations.adaptive_parameters import AdaptiveLinearLayerConfig
        from emperor.experts import MixtureOfExpertsModelConfig
        from emperor.layers import (
            Layer,
            LayerConfig,
            LayerStack,
            LayerStackConfig,
            RecurrentCompositionConfig,
        )
        from emperor.linears import LinearAbstract, LinearLayerConfig

        if isinstance(template, LinearLayerConfig):
            linear = replace(template, input_dim=input_dim, output_dim=output_dim)
            linear_validator = cast(
                type[LinearAbstract], linear.registry_owner()
            ).VALIDATOR
            if isinstance(linear, AdaptiveLinearLayerConfig):
                linear.VALIDATOR.validate_config(
                    linear, input_dim=input_dim, output_dim=output_dim
                )
            else:
                linear_validator.validate_required_fields(linear)
                linear_validator.validate_field_types(linear)
        elif type(template) is LayerConfig:
            layer = replace(template, input_dim=input_dim, output_dim=output_dim)
            layer_owner = cast(type[Layer], layer.registry_owner())
            layer_owner.VALIDATOR.validate_config(layer)
            cls.validate_projection_stack(
                layer.layer_model_config, input_dim, output_dim
            )
        elif isinstance(template, LayerStackConfig):
            stack = replace(template, input_dim=input_dim, output_dim=output_dim)
            owner = cast(type[LayerStack], stack.registry_owner())
            owner.VALIDATOR.validate_config(stack)
            for child in owner.resolved_layer_configs(stack):
                cls.validate_projection_stack(
                    child, cast(int, child.input_dim), cast(int, child.output_dim)
                )
        elif isinstance(template, RecurrentCompositionConfig):
            if input_dim != output_dim:
                raise ValueError(
                    "Projection input_dim and output_dim must be equal for recurrent composition."
                )
            recurrent = replace(template, input_dim=input_dim, output_dim=output_dim)
            recurrent.registry_owner().VALIDATOR.validate_config(recurrent)
            for block in recurrent.transition_configs():
                cls.validate_projection_stack(block, input_dim, output_dim)
        elif isinstance(template, MixtureOfExpertsModelConfig):
            if not isinstance(template.stack_config, LayerStackConfig):
                raise TypeError(
                    "An expert projection needs a LayerStackConfig as stack_config."
                )
            stack = replace(
                template.stack_config, input_dim=input_dim, output_dim=output_dim
            )
            cls.validate_projection_stack(stack, input_dim, output_dim)
            expert_validator = template.registry_owner().VALIDATOR
            expert_validator.validate_expert_template(stack)
            assert stack.layer_config is not None
            expert_validator.validate_expert_leaf_configuration(
                stack, stack.layer_config.layer_model_config
            )

    @staticmethod
    def validate_optional_flag(name: str, value: object) -> None:
        if value is not None and not isinstance(value, bool):
            raise TypeError(f"{name} must be a bool when supplied.")

    @staticmethod
    def validate_batch_first_flag(batch_first_flag: bool | None) -> None:
        if batch_first_flag is not None and type(batch_first_flag) is not bool:
            raise TypeError(
                "batch_first_flag must be True, False, or None, received "
                f"{batch_first_flag!r}."
            )

    @staticmethod
    def validate_integer_dimension_types(
        model: "MultiHeadAttentionAbstract",
    ) -> None:
        for name in (
            "batch_size",
            "num_heads",
            "embedding_dim",
            "query_key_projection_dim",
            "value_projection_dim",
            "target_sequence_length",
            "source_sequence_length",
        ):
            value = getattr(model, name)
            if type(value) is not int:
                raise TypeError(f"{name} must be int, received {type(value).__name__}.")

    @staticmethod
    def validate_projection_dimensions(
        model: "MultiHeadAttentionAbstract",
    ) -> None:
        for name, value in (
            ("query_key_projection_dim", model.query_key_projection_dim),
            ("value_projection_dim", model.value_projection_dim),
        ):
            if value < 0:
                raise ValueError(f"{name} must be 0 or greater, received {value}.")

    @staticmethod
    def validate_dropout_probability(dropout_probability: float) -> None:
        if not 0.0 <= dropout_probability <= 1.0:
            raise ValueError(
                "dropout probability is invalid: dropout_probability must be between "
                f"0 and 1 inclusive, received {dropout_probability}."
            )

    @staticmethod
    def validate_target_dtype(target_dtype: object) -> None:
        if not isinstance(target_dtype, torch.dtype):
            raise TypeError(
                "target_dtype must be a torch dtype, received "
                f"{type(target_dtype).__name__}."
            )
        if not target_dtype.is_floating_point:
            raise ValueError(
                f"target_dtype must be a floating torch dtype, received {target_dtype}."
            )

    @classmethod
    def validate_nested_configurations(cls, cfg: "MultiHeadAttentionConfig") -> None:
        from emperor.embedding.relative import (
            RelativePositionalEmbeddingConfig,
        )
        from emperor.layers import LayerStackConfig, RecurrentCompositionConfig

        projection = cast(object, cfg.projection_model_config)
        if projection is not None and not isinstance(
            projection,
            (LayerStackConfig, RecurrentCompositionConfig),
        ):
            raise TypeError(
                "projection model configuration must be a LayerStackConfig or "
                "RecurrentCompositionConfig, received "
                f"{type(cfg.projection_model_config).__name__}."
            )
        relative_config = cast(object, cfg.relative_positional_embedding_config)
        if relative_config is not None and not isinstance(
            relative_config,
            RelativePositionalEmbeddingConfig,
        ):
            raise TypeError(
                "relative positional embedding configuration must be a "
                "RelativePositionalEmbeddingConfig or None, received "
                f"{type(relative_config).__name__}."
            )

    @classmethod
    def validate_source_memory(cls, model: "MultiHeadAttentionAbstract") -> None:
        enabled = model.cfg.source_memory_flag
        config = model.cfg.source_memory_config
        cls.validate_optional_flag("source_memory_flag", enabled)
        if not enabled:
            if config is not None:
                cls.MEMORY_VALIDATOR.validate_config_type(config)
            return
        cls.MEMORY_VALIDATOR.validate_projection_widths(
            model.embedding_dim,
            model.query_key_projection_dim or model.embedding_dim,
            model.value_projection_dim or model.embedding_dim,
        )
        cls.MEMORY_VALIDATOR.validate_source_memory_config(config)

    @staticmethod
    def validate_relative_configuration(
        model: "MultiHeadAttentionAbstract",
    ) -> None:
        relative_config = model.cfg.relative_positional_embedding_config
        if relative_config is None:
            return
        if relative_config.num_heads != model.num_heads:
            raise ValueError(
                "relative positional embedding num_heads must match attention "
                f"num_heads, got {relative_config.num_heads} and {model.num_heads}."
            )
        effective_qk_width = model.query_key_projection_dim or model.embedding_dim
        if relative_config.embedding_dim != effective_qk_width:
            raise ValueError(
                "relative positional embedding embedding_dim must match effective "
                "query/key projection width, got "
                f"{relative_config.embedding_dim} and {effective_qk_width}."
            )

    @classmethod
    def validate_projection_inputs(
        cls,
        model: "MultiHeadAttentionAbstract",
        attention_inputs: "MultiHeadAttentionInputs",
        *,
        token_mask: "Tensor | None",
    ) -> None:
        cls.validate_grouping_forward_inputs(model, attention_inputs)

    @classmethod
    def validate_forward_inputs(
        cls,
        model: "MultiHeadAttentionAbstract",
        attention_inputs: "MultiHeadAttentionInputs",
    ) -> None:
        cls.validate_input_shapes(
            attention_inputs.query,
            attention_inputs.key,
            attention_inputs.value,
            attention_inputs.key_padding_mask,
            attention_inputs.attention_mask,
        )

    @staticmethod
    def validate_runtime_layout(
        model: "MultiHeadAttentionAbstract",
        attention_inputs: "MultiHeadAttentionInputs",
    ) -> None:
        runtime_layout = attention_inputs.runtime_layout
        if runtime_layout is None:
            raise RuntimeError("Attention runtime layout has not been resolved.")
        configured_and_actual = (
            ("batch_size", model.batch_size, runtime_layout.batch_size),
            (
                "target_sequence_length",
                model.target_sequence_length,
                runtime_layout.target_sequence_length,
            ),
            (
                "source_sequence_length",
                model.source_sequence_length,
                runtime_layout.source_sequence_length,
            ),
        )
        for name, configured_maximum, actual in configured_and_actual:
            if actual > configured_maximum:
                raise ValueError(
                    f"Runtime {name} ({actual}) exceeds configured maximum "
                    f"({configured_maximum})."
                )

    @staticmethod
    def validate_runtime_tensors(
        model: "MultiHeadAttentionAbstract",
        attention_inputs: "MultiHeadAttentionInputs",
    ) -> None:
        query = attention_inputs.query
        key = attention_inputs.key
        value = attention_inputs.value
        if query.size(0) <= 0:
            raise RuntimeError("query sequence length must be greater than 0.")
        if key.size(0) <= 0 or value.size(0) <= 0:
            raise RuntimeError("key and value sequence lengths must be greater than 0.")
        batch_sizes = (query.size(1), key.size(1), value.size(1))
        if len(set(batch_sizes)) != 1:
            raise RuntimeError(
                "query, key, and value batch sizes must match, got "
                f"{batch_sizes[0]}, {batch_sizes[1]}, and {batch_sizes[2]}."
            )
        if batch_sizes[0] <= 0:
            raise RuntimeError("runtime batch size must be greater than 0.")
        for name, tensor in (
            ("query", query),
            ("key", key),
            ("value", value),
        ):
            if tensor.size(-1) != model.embedding_dim:
                raise RuntimeError(
                    f"{name} embedding width must be {model.embedding_dim}, got "
                    f"{tensor.size(-1)}."
                )
        dtypes = (query.dtype, key.dtype, value.dtype)
        if len(set(dtypes)) != 1:
            raise RuntimeError(
                "query, key, and value dtypes must match, got "
                f"{dtypes[0]}, {dtypes[1]}, and {dtypes[2]}."
            )
        if not all(torch.is_floating_point(tensor) for tensor in (query, key, value)):
            raise RuntimeError("query, key, and value must be floating point tensors.")
        devices = (query.device, key.device, value.device)
        if len(set(devices)) != 1:
            raise RuntimeError(
                "query, key, and value devices must match, got "
                f"{devices[0]}, {devices[1]}, and {devices[2]}."
            )

    @classmethod
    def validate_static_key_value_inputs(
        cls,
        model: "MultiHeadAttentionAbstract",
        attention_inputs: "MultiHeadAttentionInputs",
    ) -> None:
        static_keys = attention_inputs.static_key
        static_values = attention_inputs.static_value
        runtime_layout = attention_inputs.runtime_layout
        cls.validate_static_projection_shapes(
            model,
            static_keys,
            static_values,
            runtime_layout,
        )
        for name, tensor in (
            ("static_keys", static_keys),
            ("static_values", static_values),
        ):
            if tensor is None:
                continue
            if tensor.dtype != attention_inputs.query.dtype:
                raise RuntimeError(
                    f"{name} dtype must match query dtype, got "
                    f"{tensor.dtype} and {attention_inputs.query.dtype}."
                )
            if tensor.device != attention_inputs.query.device:
                raise RuntimeError(
                    f"{name} device must match query device, got "
                    f"{tensor.device} and {attention_inputs.query.device}."
                )
        key_source_length = (
            static_keys.size(1)
            if static_keys is not None
            else attention_inputs.key.size(0)
        )
        value_source_length = (
            static_values.size(1)
            if static_values is not None
            else attention_inputs.value.size(0)
        )
        if key_source_length != value_source_length:
            raise RuntimeError(
                "Selected key and value sources must have equal sequence lengths, "
                f"got {key_source_length} and {value_source_length}."
            )

    @staticmethod
    def validate_attention_masks(
        model: "MultiHeadAttentionAbstract", inputs: "MultiHeadAttentionInputs"
    ) -> None:
        resolved = model.resolve_input_layout(inputs)
        prepared, _ = model.masks.prepare_masks(resolved)
        model.VALIDATOR.validate_projection_inputs(
            model, resolved, token_mask=prepared.attention_mask
        )

    @staticmethod
    def validate_projection_template(template: object) -> None:
        if template is None:
            raise ValueError("Shared projections require projection_model_config.")
