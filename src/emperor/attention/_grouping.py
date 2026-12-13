"""Adaptive projection grouping constraints at construction and during forward."""

from typing import TYPE_CHECKING, Protocol, cast

import torch

from emperor._validation import (
    _adaptive_grouping_configs,
    _adaptive_grouping_visits,
    _validate_adaptive_sequence_input,
    _validate_grouped_row_preservation,
)

if TYPE_CHECKING:
    from emperor.attention._base import MultiHeadAttentionAbstract
    from emperor.attention._runtime import MultiHeadAttentionInputs
    from emperor.augmentations.adaptive_parameters import (
        AdaptiveParameterAugmentationConfig,
        AdaptiveParameterGroupingScopeOptions,
        AdaptiveParameterInputOrderOptions,
        GroupingConfig,
    )

    class _GroupingValidator(Protocol):
        def validate_grouping_expert_input(
            self, config: AdaptiveParameterAugmentationConfig, *, path: str
        ) -> None: ...

    class _GroupingOwner(Protocol):
        VALIDATOR: _GroupingValidator


class AttentionGroupingValidator:
    @staticmethod
    def grouping_child_boundaries(config: object) -> dict[str, str]:
        return {"projection_model_config": "branch"}

    @classmethod
    def grouping_configuration_roots(
        cls, model: "MultiHeadAttentionAbstract"
    ) -> tuple[tuple[str, object], ...]:
        return (
            (
                f"{type(model.cfg).__name__}.projection_model_config",
                model.cfg.projection_model_config,
            ),
        )

    @classmethod
    def validate_grouping_configuration(
        cls, model: "MultiHeadAttentionAbstract"
    ) -> None:
        for root, config in cls.grouping_configuration_roots(model):
            for visit in _adaptive_grouping_visits(config, root=root):
                path = visit.path
                augmentation = cast("AdaptiveParameterAugmentationConfig", visit.config)
                grouping = cast("GroupingConfig", augmentation.grouping_config)
                if visit.expert_path is not None:
                    validator = cast(
                        "_GroupingOwner", augmentation.registry_owner()
                    ).VALIDATOR
                    validator.validate_grouping_expert_input(augmentation, path=path)
                else:
                    scope = cast(
                        "AdaptiveParameterGroupingScopeOptions", grouping.scope
                    )
                    if scope.name != "SEQUENCE":
                        raise ValueError(
                            f"{path} requires SEQUENCE grouping for token attention; ROWS mixes samples."
                        )
                    order = cast(
                        "AdaptiveParameterInputOrderOptions", grouping.input_order
                    )
                    if order.name != "SEQUENCE_FIRST":
                        raise ValueError(
                            f"{path} input_order must be SEQUENCE_FIRST for attention projections."
                        )
                if model.causal_attention_mask_flag:
                    raise ValueError(
                        f"Adaptive grouping context sharing is restricted by causal attention at {path}."
                    )
        _validate_grouped_row_preservation(model.cfg, root=type(model.cfg).__name__)

    @classmethod
    def resolve_grouped_projection_roots(
        cls, model: "MultiHeadAttentionAbstract"
    ) -> tuple[tuple[str, object], ...]:
        """Only grouped projections need sequence checks during a forward."""
        return tuple(
            (root, config)
            for root, config in cls.grouping_configuration_roots(model)
            if next(_adaptive_grouping_configs(config, root=root), None) is not None
        )

    @classmethod
    def validate_grouping_forward_inputs(
        cls,
        model: "MultiHeadAttentionAbstract",
        attention_inputs: "MultiHeadAttentionInputs",
    ) -> None:
        roots = model.grouped_projection_roots
        if not roots:
            return
        if (
            attention_inputs.query is not attention_inputs.key
            or attention_inputs.key is not attention_inputs.value
            or attention_inputs.static_key is not None
            or attention_inputs.static_value is not None
            or attention_inputs.attention_mask is not None
        ):
            raise ValueError(
                "Adaptive grouping context sharing is restricted for cross/static or explicitly masked attention."
            )
        mask = attention_inputs.key_padding_mask
        if (
            mask is not None
            and (mask if mask.dtype == torch.bool else mask.isneginf()).any()
            and not cls.supports_grouped_padding(model)
        ):
            raise ValueError(
                "Adaptive grouping requires all-valid inputs; key_padding_mask excludes positions."
            )
        layout = attention_inputs.runtime_layout
        if layout is None:
            raise RuntimeError("Attention grouping requires resolved runtime layout.")
        for root, config in roots:
            _validate_adaptive_sequence_input(
                config,
                root=root,
                sequence_length=layout.target_sequence_length,
                input_order="SEQUENCE_FIRST",
            )

    @staticmethod
    def supports_grouped_padding(model: "MultiHeadAttentionAbstract") -> bool:
        return False
