from typing import TYPE_CHECKING, Protocol, cast

import torch

from emperor._validation import AdaptiveGroupingTraversal, ConfigurationVisit

if TYPE_CHECKING:
    from emperor.attention._base import MultiHeadAttentionAbstract
    from emperor.attention._config import MultiHeadAttentionConfig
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
        cfg = cast("MultiHeadAttentionConfig", config)
        return {name: "branch" for name in cfg.projection_roots()}

    @classmethod
    def grouping_configuration_roots(
        cls, model: "MultiHeadAttentionAbstract"
    ) -> tuple[tuple[str, object], ...]:
        return tuple(
            (f"{type(model.cfg).__name__}.{name}", child)
            for name, child in model.cfg.projection_roots().items()
        )

    @staticmethod
    def resolve_coupled_projection(cfg: "MultiHeadAttentionConfig") -> str | None:
        """Locate a descendant whose routing can mix token or sample rows."""
        from emperor.attention._config import (
            MixerAttentionConfig,
            MultiHeadAttentionConfig,
        )
        from emperor.compression import CompressionAxisOptions, CompressionConfig
        from emperor.experts import (
            SoftMixtureOfExpertsConfig,
            SparseTopKMixtureOfExpertsConfig,
        )
        from emperor.sampler import SamplerConfig

        roots = cfg.projection_roots()
        if cfg.source_memory_flag:
            roots["source_memory_config"] = cfg.source_memory_config
        for name, child in roots.items():
            for visit in ConfigurationVisit.walk(child, f"{type(cfg).__name__}.{name}"):
                config = visit.config
                if isinstance(
                    config,
                    (
                        MultiHeadAttentionConfig,
                        MixerAttentionConfig,
                        SoftMixtureOfExpertsConfig,
                    ),
                ) or (
                    isinstance(config, CompressionConfig)
                    and config.axis is not CompressionAxisOptions.FEATURE
                ):
                    raise ValueError(
                        f"{visit.path} cannot mix sequences on flattened attention projection rows."
                    )
                if isinstance(config, SamplerConfig) and config.couples_rows:
                    return visit.path
                if (
                    isinstance(config, SparseTopKMixtureOfExpertsConfig)
                    and config.capacity_factor
                ):
                    return visit.path
        return None

    @staticmethod
    def validate_projection_isolation(
        model: "MultiHeadAttentionAbstract",
        inputs: "MultiHeadAttentionInputs | None" = None,
    ) -> None:
        path = model.coupled_projection_path
        if path is None:
            return
        if model.causal_attention_mask_flag or (
            inputs is not None
            and (
                inputs.attention_mask is not None or inputs.key_padding_mask is not None
            )
        ):
            raise ValueError(
                f"Row-coupled routing at {path} is unsafe for masked or causal attention."
            )

    @classmethod
    def validate_grouping_configuration(
        cls, model: "MultiHeadAttentionAbstract"
    ) -> None:
        for root, config in cls.grouping_configuration_roots(model):
            for visit in AdaptiveGroupingTraversal(config, root=root).visits():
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
        AdaptiveGroupingTraversal(
            model.cfg, root=type(model.cfg).__name__
        ).validate_row_preservation()

    @classmethod
    def resolve_grouped_projection_roots(
        cls, model: "MultiHeadAttentionAbstract"
    ) -> tuple[tuple[str, object], ...]:
        return tuple(
            (root, config)
            for root, config in cls.grouping_configuration_roots(model)
            if next(AdaptiveGroupingTraversal(config, root=root).configs(), None)
            is not None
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
            AdaptiveGroupingTraversal(config, root=root).validate_sequence_input(
                sequence_length=layout.target_sequence_length,
                input_order="SEQUENCE_FIRST",
            )

    @staticmethod
    def supports_grouped_padding(model: "MultiHeadAttentionAbstract") -> bool:
        return False
