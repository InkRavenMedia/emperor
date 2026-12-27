from dataclasses import replace
from typing import TYPE_CHECKING, Protocol, cast

import torch

from emperor.attention._config import SoftMixtureAttentionConfig
from emperor.attention._variants.mixture.validation import (
    MixtureOfAttentionHeadsValidator,
)
from emperor.experts import SoftMixtureOfExpertsConfig
from emperor.nn import SoftSlotRouting

if TYPE_CHECKING:
    from emperor.attention._base import AttentionSettings, MultiHeadAttentionAbstract
    from emperor.attention._runtime import (
        AttentionRuntimeLayout,
        MultiHeadAttentionInputs,
    )
    from emperor.sampler import RouterConfig

    class _SlotValidator(Protocol):
        def validate_expert_stack(
            self, config: object, *, input_order: str
        ) -> None: ...
        def has_grouping(self, config: object) -> bool: ...

    class _SoftExpertValidator(Protocol):
        ROUTER_VALIDATOR: _SlotValidator

        def validate_config(
            self, config: SoftMixtureOfExpertsConfig, *, input_dim: int, output_dim: int
        ) -> None: ...

    class _SoftExpertOwner(Protocol):
        VALIDATOR: _SoftExpertValidator


class SoftMixtureAttentionValidator(MixtureOfAttentionHeadsValidator):
    @staticmethod
    def supports_grouped_padding(model: "MultiHeadAttentionAbstract") -> bool:
        return True

    @classmethod
    def validate(cls, model: "AttentionSettings") -> None:
        super().validate(model)
        config = cast(SoftMixtureAttentionConfig, model.cfg)
        experts = config.experts_config
        if not isinstance(experts, SoftMixtureOfExpertsConfig):
            raise TypeError("Soft attention requires SoftMixtureOfExpertsConfig.")
        if not isinstance(model.batch_first_flag, bool):
            raise ValueError("Soft MoE attention requires explicit batch_first_flag.")
        if model.cfg.relative_positional_embedding_config is not None:
            raise ValueError(
                "Soft MoE attention does not support relative positions for slots."
            )
        cls.validate_independent_rows(
            experts.expert_model_config, "experts_config.expert_model_config"
        )
        validator = cast("_SoftExpertOwner", experts.registry_owner()).VALIDATOR
        validator.validate_config(
            experts,
            input_dim=model.embedding_dim,
            output_dim=model.embedding_dim,
        )
        cls.validate_projection_stack(
            experts.expert_model_config,
            model.embedding_dim,
            model.query_key_projection_dim or model.embedding_dim,
        )
        resolved = replace(
            experts,
            input_dim=model.embedding_dim,
            output_dim=model.query_key_projection_dim or model.embedding_dim,
        )
        router = cast("RouterConfig", resolved.resolve_router_config().router_config)
        cls.validate_independent_rows(router, "experts_config.router_config")
        slot_count = cast(int, experts.num_experts) * cast(
            int, experts.slots_per_expert
        )
        cls.validate_projection_stack(
            router.model_config, model.embedding_dim, slot_count
        )
        for template in config.projection_roots().values():
            validator.ROUTER_VALIDATOR.validate_expert_stack(
                template, input_order="SEQUENCE_FIRST"
            )
        if model.causal_attention_mask_flag and validator.ROUTER_VALIDATOR.has_grouping(
            model.cfg
        ):
            raise ValueError(
                "Soft MoE adaptive grouping is unsupported for causal attention."
            )

    @classmethod
    def validate_forward_inputs(
        cls,
        model: "MultiHeadAttentionAbstract",
        attention_inputs: "MultiHeadAttentionInputs",
    ) -> None:
        super().validate_forward_inputs(model, attention_inputs)
        if (
            attention_inputs.query is not attention_inputs.key
            or attention_inputs.query is not attention_inputs.value
        ):
            raise ValueError(
                "Soft MoE attention requires self-attention with shared query/key/value inputs."
            )
        if (
            attention_inputs.static_key is not None
            or attention_inputs.static_value is not None
        ):
            raise ValueError(
                "Soft MoE attention does not support static key/value inputs."
            )
        if attention_inputs.attention_mask is not None:
            raise ValueError(
                "Soft MoE attention does not support token-pair attention masks; use a padding mask."
            )
        padding_mask = attention_inputs.key_padding_mask
        if padding_mask is None or padding_mask.dtype == torch.bool:
            return
        allowed_padding_values = (padding_mask == 0) | padding_mask.isneginf()
        if not allowed_padding_values.all():
            raise ValueError(
                "Soft MoE attention padding masks must be Boolean or additive 0/-inf."
            )

    @staticmethod
    def validate_projection_layout(layout: "AttentionRuntimeLayout | None") -> None:
        if layout is None:
            raise RuntimeError("Soft attention requires a resolved runtime layout.")

    @staticmethod
    def validate_query_routing(routing: object) -> None:
        if not isinstance(routing, SoftSlotRouting):
            raise RuntimeError(
                "Soft attention output requires the query routing weights."
            )
