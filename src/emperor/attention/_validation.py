from typing import TYPE_CHECKING, cast

import torch

from emperor._validation import ValidatorBase
from emperor.attention._grouping_validation import AttentionGroupingValidator
from emperor.attention._memory.validation import AttentionSourceMemoryValidator
from emperor.attention._shape_validation import AttentionValidatorBase

if TYPE_CHECKING:
    from torch import Tensor

    from emperor.attention._base import AttentionSettings, MultiHeadAttentionAbstract
    from emperor.attention._config import MultiHeadAttentionConfig
    from emperor.attention._runtime import (
        MultiHeadAttentionInputs,
    )


class MultiHeadAttentionValidator(
    AttentionValidatorBase, AttentionGroupingValidator, ValidatorBase
):
    MEMORY_VALIDATOR = AttentionSourceMemoryValidator
    PROJECTION_ROLES: tuple[str, ...] = ("query", "key", "value", "output")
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
    def validate_config(cls, cfg: "MultiHeadAttentionConfig") -> None:
        from emperor.attention._base import AttentionSettings

        cls.validate(AttentionSettings(cfg))

    @classmethod
    def validate(cls, model: "AttentionSettings") -> None:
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
        model: "AttentionSettings",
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
        model: "AttentionSettings",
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

        projection = cast(object, cfg.projection_model_config)
        if projection is not None and not cls.is_projection_template(projection):
            raise TypeError(
                "projection model configuration must be a LayerStackConfig, "
                "RecurrentCompositionConfig, LinearLayerConfig or MixtureOfExpertsModelConfig, received "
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
    def validate_source_memory(cls, model: "AttentionSettings") -> None:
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
        cls.MEMORY_VALIDATOR.validate_source_memory_config(
            config, embedding_dim=model.embedding_dim
        )

    @staticmethod
    def validate_relative_configuration(
        model: "AttentionSettings",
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

    @staticmethod
    def uses_query_padding(inputs: "MultiHeadAttentionInputs") -> bool:
        return (
            inputs.query is inputs.key is inputs.value
            and inputs.static_key is None
            and inputs.static_value is None
        )

    @classmethod
    def validate_projection_inputs(
        cls,
        model: "MultiHeadAttentionAbstract",
        attention_inputs: "MultiHeadAttentionInputs",
        *,
        token_mask: "Tensor | None",
    ) -> None:
        if attention_inputs.query_padding_mask is not None and cls.uses_query_padding(
            attention_inputs
        ):
            raise ValueError(
                "query_padding_mask is for cross-attention. Shared Q/K/V use k_padding_mask."
            )
        cls.validate_grouping_forward_inputs(model, attention_inputs)
        if model.cfg.source_memory_flag:
            cls.MEMORY_VALIDATOR.validate_inputs(attention_inputs)
        if (
            attention_inputs.static_key is not None
            or attention_inputs.static_value is not None
        ) and (model.projector.projections.has_source_penalty):
            raise ValueError(
                "A routed key or value with penalties or balancing cannot be replaced with static KV."
            )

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

    @classmethod
    def validate_runtime_layout(
        cls,
        model: "MultiHeadAttentionAbstract",
        attention_inputs: "MultiHeadAttentionInputs",
    ) -> None:
        runtime_layout = attention_inputs.runtime_layout
        if runtime_layout is None:
            raise RuntimeError("Attention runtime layout has not been resolved.")
        from emperor.supervision import SupervisionContext

        scope = SupervisionContext.current()
        logical_batch = runtime_layout.batch_size
        if (
            scope is not None
            and scope.batch_size
            and logical_batch == scope.rows.numel()
        ):
            logical_batch = min(logical_batch, scope.batch_size)
        configured_and_actual = (
            ("batch_size", model.batch_size, logical_batch),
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


class SummaryAttentionValidator(MultiHeadAttentionValidator):
    SUPPORTS_SLOT_DROPOUT = False

    @classmethod
    def validate(cls, model: "AttentionSettings") -> None:
        super().validate(model)
        if not cls.SUPPORTS_SLOT_DROPOUT and model.dropout_probability != 0:
            raise ValueError(
                "Attention weight dropout_probability must be zero for summary attention."
            )
        if model.cfg.relative_positional_embedding_config is not None:
            raise ValueError(
                "Summary attention does not support relative positional logits."
            )
        if (
            model.zero_attention_flag
            or model.add_key_value_bias_flag
            or model.cfg.source_memory_flag
        ):
            raise ValueError(
                "Summary attention does not support source memory, zero attention or key/value bias."
            )

    @classmethod
    def validate_forward_inputs(
        cls,
        model: "MultiHeadAttentionAbstract",
        attention_inputs: "MultiHeadAttentionInputs",
    ) -> None:
        super().validate_forward_inputs(model, attention_inputs)
        inputs = attention_inputs
        cls.validate_key_value_projection_shapes(inputs.key, inputs.value)
        if inputs.static_key is not None or inputs.static_value is not None:
            raise ValueError(
                "Summary attention does not support static keys or values."
            )
        if inputs.attention_mask is not None:
            raise ValueError("Summary attention does not support pair attention masks.")
        if model.causal_attention_mask_flag and (
            inputs.query is not inputs.key or inputs.query is not inputs.value
        ):
            raise ValueError(
                "Causal summary attention requires self-attention over a shared tensor."
            )
        cls.validate_hard_padding(inputs.key_padding_mask)
