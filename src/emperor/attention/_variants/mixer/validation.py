from collections.abc import Iterator
from typing import TYPE_CHECKING, Protocol, cast

import torch
from torch import Tensor

from emperor._validation import (
    AdaptiveGroupingTraversal,
    ConfigurationVisit,
    ValidatorBase,
)
from emperor.attention._projection_validation import ProjectionTemplateValidator
from emperor.layers import LayerState

if TYPE_CHECKING:
    from emperor.attention._config import MixerAttentionConfig
    from emperor.attention._memory.model import AttentionSourceMemory
    from emperor.attention._variants.mixer.layer import MixerAttention
    from emperor.config import ConfigBase

    class _MemoryValidator(Protocol):
        def validate_source_memory_config(self, config: ConfigBase) -> None: ...

    class _MemoryOwner(Protocol):
        VALIDATOR: _MemoryValidator


class MixerAttentionValidator(ProjectionTemplateValidator, ValidatorBase):
    MIXING_PATH = "MixerAttentionConfig.mixing_model_config"
    OPTIONAL_FIELDS = {
        "source_memory_config",
        "per_sample_routing_flag",
    }

    @classmethod
    def validate_config(cls, cfg: "MixerAttentionConfig") -> None:
        cls.validate_required_fields(cfg)
        cls.validate_field_types(cfg)
        cls.validate_dimensions(
            embedding_dim=cast(int, cfg.embedding_dim),
            sequence_length=cast(int, cfg.sequence_length),
        )
        if cfg.source_memory_config is not None:
            cls.validate_memory_config(
                cfg.source_memory_config, embedding_dim=cfg.embedding_dim
            )
        per_sample = cfg.per_sample_routing_flag
        if per_sample is not None and type(per_sample) is not bool:
            raise TypeError("per_sample_routing_flag must be a bool or None.")
        cls._validate_mixing_model_config(
            cfg.mixing_model_config, per_sample=per_sample is True
        )
        width = cast(int, cfg.sequence_length) + cfg.memory_sequence_length()
        cls.validate_projection_stack(cfg.mixing_model_config, width, width)
        AdaptiveGroupingTraversal(
            cfg.mixing_model_config,
            root=cls.MIXING_PATH,
        ).validate_sequence_input(
            sequence_length=cast(int, cfg.embedding_dim), input_order="BATCH_FIRST"
        )

    @staticmethod
    def validate_memory_config(
        memory_config: object, *, embedding_dim: int | None = None
    ) -> None:
        from emperor.attention._memory.config import AttentionSourceMemoryConfig
        from emperor.memory import DynamicMemoryConfig

        if not isinstance(
            memory_config, (DynamicMemoryConfig, AttentionSourceMemoryConfig)
        ):
            raise TypeError(
                "source_memory_config must be a DynamicMemoryConfig or AttentionSourceMemoryConfig."
            )
        if isinstance(memory_config, AttentionSourceMemoryConfig):
            source = cast("type[AttentionSourceMemory]", memory_config.registry_owner())
            source.VALIDATOR.validate_source_memory_config(
                memory_config, embedding_dim=embedding_dim
            )
            return
        owner = cast("_MemoryOwner", memory_config.registry_owner())
        owner.VALIDATOR.validate_source_memory_config(memory_config)

    @classmethod
    def _validate_mixing_model_config(
        cls, mixing_model_config: object, *, per_sample: bool = False
    ) -> None:
        from emperor.experts import (
            MixtureOfExpertsModelConfig,
            SoftMixtureOfExpertsConfig,
        )
        from emperor.layers import LayerStackConfig, RecurrentCompositionConfig

        if not isinstance(
            mixing_model_config,
            (
                LayerStackConfig,
                MixtureOfExpertsModelConfig,
                RecurrentCompositionConfig,
            ),
        ):
            raise TypeError(
                "mixing_model_config must be a LayerStackConfig or "
                "RecurrentCompositionConfig, or a MixtureOfExpertsModelConfig for "
                "MixerAttention, got "
                f"{type(mixing_model_config).__name__}."
            )
        cls._validate_required_nested_mixing_configs(mixing_model_config)
        coupled = False
        for visit in cls._mixing_components(mixing_model_config):
            if isinstance(visit.config, SoftMixtureOfExpertsConfig) and not isinstance(
                mixing_model_config, MixtureOfExpertsModelConfig
            ):
                raise ValueError(
                    "Soft MoE token mixing requires a direct MixtureOfExpertsModelConfig."
                )
            if per_sample:
                cls.validate_projection_routing(visit.config, visit.path)
                coupled |= cls.couples_projection_rows(visit.config)
            else:
                cls.validate_independent_routing(visit.config, visit.path)
        if per_sample and not coupled:
            raise ValueError(
                "per_sample_routing_flag requires routing that couples channel rows."
            )
        if isinstance(mixing_model_config, LayerStackConfig):
            cls.validate_projection_state(mixing_model_config, cls.MIXING_PATH)

    @classmethod
    def _mixing_components(cls, config: object) -> Iterator[ConfigurationVisit]:
        from emperor.experts import SoftMixtureOfExpertsConfig

        # The stored scoring template intentionally leaves its linear layer
        # empty. Inspect the same inherited expert projection used at build.
        for visit in ConfigurationVisit.walk(
            config, cls.MIXING_PATH, stop_at=SoftMixtureOfExpertsConfig
        ):
            yield visit
            if isinstance(visit.config, SoftMixtureOfExpertsConfig):
                yield from ConfigurationVisit.walk(
                    visit.config.expert_model_config,
                    visit.path + ".expert_model_config",
                )
                router = visit.config.resolve_router_config()
                yield from ConfigurationVisit.walk(
                    router.router_config, visit.path + ".router_config"
                )

    @classmethod
    def _validate_required_nested_mixing_configs(cls, config: object) -> None:
        from emperor.experts import MixtureOfExpertsModelConfig
        from emperor.layers import RecurrentCompositionConfig

        if isinstance(config, MixtureOfExpertsModelConfig):
            if config.stack_config is None:
                raise ValueError(
                    "stack_config is required for a MixerAttention "
                    "MixtureOfExpertsModelConfig."
                )
            cls._validate_required_nested_mixing_configs(config.stack_config)
        elif isinstance(config, RecurrentCompositionConfig):
            missing_fields = config.missing_transition_config_fields()
            if missing_fields:
                missing_field_list = " and ".join(missing_fields)
                raise ValueError(
                    f"{missing_field_list} is required for a MixerAttention "
                    f"{type(config).__name__}."
                )
            for transition_config in config.transition_configs():
                cls._validate_required_nested_mixing_configs(transition_config)

    @classmethod
    def validate_forward_inputs(
        cls,
        model: "MixerAttention",
        q: "Tensor",
        k: "Tensor",
        v: "Tensor",
        key_padding_mask: "Tensor | None",
        attention_mask: "Tensor | None",
        static_k: "Tensor | None",
        static_v: "Tensor | None",
    ) -> None:
        cls._validate_self_processing(q, k, v)
        cls._validate_unsupported_inputs(
            attention_mask,
            static_k,
            static_v,
        )
        cls._validate_runtime_tensor(model, q)
        cls._validate_padding_mask(model, q, key_padding_mask)

    @staticmethod
    def _validate_self_processing(q: object, k: object, v: object) -> None:
        if q is not k or q is not v:
            raise RuntimeError(
                "MixerAttention requires q, k, and v to be the same tensor object."
            )

    @staticmethod
    def _validate_unsupported_inputs(
        attention_mask: "Tensor | None",
        static_k: "Tensor | None",
        static_v: "Tensor | None",
    ) -> None:
        if attention_mask is not None:
            raise RuntimeError("MixerAttention does not support attention masks.")
        if static_k is not None or static_v is not None:
            raise RuntimeError(
                "MixerAttention does not support static key/value projections."
            )

    @staticmethod
    def _validate_runtime_tensor(
        model: "MixerAttention",
        tensor: "Tensor",
    ) -> None:
        if not torch.is_tensor(tensor):
            raise TypeError(
                f"MixerAttention input must be a Tensor, got {type(tensor).__name__}."
            )
        if tensor.dim() != 3:
            raise RuntimeError(
                f"MixerAttention input must be rank three, got rank {tensor.dim()}."
            )
        if not torch.is_floating_point(tensor):
            raise RuntimeError("MixerAttention input must be floating point.")
        if any(dimension <= 0 for dimension in tensor.shape):
            raise RuntimeError(
                "MixerAttention batch, sequence, and embedding dimensions "
                "must be non-empty."
            )

        sequence_axis = 0
        if model.batch_first_flag:
            sequence_axis = 1
        actual_sequence_length = tensor.size(sequence_axis)
        if actual_sequence_length > model.sequence_length:
            raise RuntimeError(
                "MixerAttention sequence length must be at most "
                f"{model.sequence_length}, got {actual_sequence_length}."
            )
        actual_embedding_dim = tensor.size(-1)
        if actual_embedding_dim != model.embedding_dim:
            raise RuntimeError(
                "MixerAttention embedding width must be exactly "
                f"{model.embedding_dim}, got {actual_embedding_dim}."
            )

    @staticmethod
    def _validate_padding_mask(
        model: "MixerAttention", tensor: Tensor, padding_mask: object
    ) -> None:
        if padding_mask is None:
            return
        if model.batch_first_flag:
            expected_mask_shape = tensor.shape[:2]
        else:
            expected_mask_shape = (tensor.size(1), tensor.size(0))
        if (
            not isinstance(padding_mask, Tensor)
            or padding_mask.shape != expected_mask_shape
        ):
            raise ValueError(
                "MixerAttention key padding mask must match batch and sequence dimensions."
            )
        if padding_mask.device != tensor.device:
            raise ValueError(
                "MixerAttention key padding mask must match the input device."
            )
        if padding_mask.dtype != torch.bool and (
            not padding_mask.is_floating_point()
            or not ((padding_mask == 0) | padding_mask.isneginf()).all()
        ):
            raise ValueError(
                "MixerAttention key padding mask must be Boolean or additive 0/-inf."
            )

    @staticmethod
    def validate_mixing_state(
        state: object,
        mixing_input: "Tensor",
    ) -> None:
        if not isinstance(state, LayerState):
            raise RuntimeError(
                "MixerAttention mixing model must return a LayerState, got "
                f"{type(state).__name__}."
            )
        mixed_vectors = state.hidden
        if not torch.is_tensor(mixed_vectors):
            raise RuntimeError(
                "MixerAttention mixing model LayerState.hidden must be a Tensor."
            )
        if mixed_vectors.shape != mixing_input.shape:
            raise RuntimeError(
                "MixerAttention mixing model must preserve input shape "
                f"{tuple(mixing_input.shape)}, got {tuple(mixed_vectors.shape)}."
            )
        if mixed_vectors.dtype != mixing_input.dtype:
            raise RuntimeError(
                "MixerAttention mixing model must preserve dtype "
                f"{mixing_input.dtype}, got {mixed_vectors.dtype}."
            )
        if mixed_vectors.device != mixing_input.device:
            raise RuntimeError(
                "MixerAttention mixing model must preserve device "
                f"{mixing_input.device}, got {mixed_vectors.device}."
            )

    @staticmethod
    def validate_overrides(config: object, overrides: object) -> None:
        if overrides is not None and type(overrides) is not type(config):
            raise TypeError("Mixer attention overrides require MixerAttentionConfig.")
