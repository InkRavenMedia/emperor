from typing import TYPE_CHECKING, Protocol, cast

import torch
from torch import Tensor

from emperor._validation import ConfigurationVisit
from emperor.attention._config import SparseTopKAttentionConfig
from emperor.attention._runtime import SparseAttentionRouting
from emperor.attention._validation import MultiHeadAttentionValidator
from emperor.experts import SparseTopKMixtureOfExpertsConfig
from emperor.halting import HaltingConfig
from emperor.sampler import CentroidRouterConfig, RouterConfig, SamplerConfig

if TYPE_CHECKING:
    from emperor.attention._base import MultiHeadAttentionAbstract
    from emperor.attention._config import MultiHeadAttentionConfig
    from emperor.attention._runtime import (
        AttentionRuntimeLayout,
        MultiHeadAttentionInputs,
    )
    from emperor.attention._variants.mixture.projection import (
        SparseTopKAttentionProjector,
    )

    class _SparseExpertValidator(Protocol):
        def validate_config(
            self,
            config: SparseTopKMixtureOfExpertsConfig,
            *,
            input_dim: int,
            output_dim: int,
        ) -> None: ...

    class _SparseExpertOwner(Protocol):
        VALIDATOR: _SparseExpertValidator


class MixtureOfAttentionHeadsValidator(MultiHeadAttentionValidator):
    @staticmethod
    def validate_relative_position_query_shape(
        query: Tensor,
        expected_leading_shape: tuple[int, int, int],
    ) -> None:
        if query.dim() != 5:
            raise RuntimeError(
                "mixture relative-position query must be rank 5 with layout "
                "[batch, selected_expert, head, target, head_width], got "
                f"rank {query.dim()}."
            )
        if tuple(query.shape[:3]) != expected_leading_shape:
            raise RuntimeError(
                "mixture relative-position query must have leading dimensions "
                "(batch_size, top_k, num_heads) "
                f"{expected_leading_shape}, got {tuple(query.shape[:3])}."
            )

    @staticmethod
    def validate_expert_projection_branch_count(
        branch_count: int,
        expected_branch_count: int,
    ) -> None:
        if branch_count != expected_branch_count:
            raise RuntimeError(
                "Mixture attention-ready key/value projections must have a leading "
                "dimension equal to batch_size * top_k * num_heads "
                f"({expected_branch_count}), got {branch_count}."
            )

    @classmethod
    def validate_mixture_mask_shapes(
        cls,
        key_padding_mask: Tensor | None,
        attention_mask: Tensor | None,
        *,
        expected_key_padding_shape: tuple[int, int],
        expected_attention_sequence_shape: tuple[int, int],
        standard_branch_count: int,
        expert_branch_count: int,
    ) -> None:
        cls.validate_key_padding_mask_shape(
            key_padding_mask,
            expected_key_padding_shape,
        )
        if attention_mask is None:
            return
        cls.validate_mixture_attention_mask_rank(attention_mask)
        cls.validate_attention_mask_sequence_shape(
            attention_mask,
            expected_attention_sequence_shape,
        )
        cls.validate_mixture_attention_mask_leading_dimension(
            attention_mask,
            standard_branch_count,
            expert_branch_count,
        )

    @staticmethod
    def validate_mixture_attention_mask_rank(attention_mask: Tensor) -> None:
        if attention_mask.dim() in (2, 3):
            return
        raise RuntimeError(
            "attention_mask must be 2-D or 3-D for mixture of attention heads, "
            f"got {attention_mask.dim()}-D."
        )

    @staticmethod
    def validate_mixture_attention_mask_leading_dimension(
        attention_mask: Tensor,
        standard_branch_count: int,
        expert_branch_count: int,
    ) -> None:
        if attention_mask.dim() != 3:
            return
        leading_dimension = attention_mask.size(0)
        if leading_dimension in (1, standard_branch_count, expert_branch_count):
            return
        raise RuntimeError(
            "3-D attention_mask leading dimension must be 1, "
            "batch_size * num_heads, or batch_size * top_k * num_heads "
            f"(1, {standard_branch_count}, or {expert_branch_count}), got "
            f"{leading_dimension}."
        )

    @classmethod
    def grouping_child_boundaries(cls, config: object) -> dict[str, str]:
        return {
            **super().grouping_child_boundaries(config),
            "experts_config": "restored_template",
        }

    @classmethod
    def validate_mixture_runtime_mask_shapes(
        cls,
        key_padding_mask: Tensor | None,
        attention_mask: Tensor | None,
        runtime_layout: "AttentionRuntimeLayout",
        num_heads: int,
        experts: int,
    ) -> None:
        batch_size = runtime_layout.batch_size
        standard_branch_count = runtime_layout.branch_count(num_heads)
        expert_branch_count = standard_branch_count * experts
        cls.validate_mixture_mask_shapes(
            key_padding_mask,
            attention_mask,
            expected_key_padding_shape=(
                batch_size,
                runtime_layout.source_sequence_length,
            ),
            expected_attention_sequence_shape=(
                runtime_layout.target_sequence_length,
                runtime_layout.source_sequence_length,
            ),
            standard_branch_count=standard_branch_count,
            expert_branch_count=expert_branch_count,
        )

    @staticmethod
    def validate_expert_static_inputs(
        attention_inputs: "MultiHeadAttentionInputs",
    ) -> None:
        if (
            attention_inputs.static_key is not None
            or attention_inputs.static_value is not None
        ):
            raise ValueError(
                "static key/value projections are not supported when "
                "use_kv_expert_models_flag is True."
            )


class SparseTopKAttentionValidator(MixtureOfAttentionHeadsValidator):
    OPTIONAL_FIELDS = MultiHeadAttentionValidator.OPTIONAL_FIELDS | {
        "use_kv_expert_models_flag",
    }

    @classmethod
    def validate(cls, model: "MultiHeadAttentionAbstract") -> None:
        super().validate(model)
        cls.validate_experts_configuration(model)
        cls.validate_expert_key_value_sequence_lengths(model)

    @classmethod
    def validate_nested_configurations(cls, cfg: "MultiHeadAttentionConfig") -> None:
        config = cast(SparseTopKAttentionConfig, cfg)
        flag = config.use_kv_expert_models_flag
        cls.validate_optional_flag("use_kv_expert_models_flag", flag)
        if flag and config.projection_model_config is not None:
            raise ValueError(
                "Expert key/value projections require projection_model_config to be omitted."
            )
        if (
            not flag
            and config.projection_model_config is None
            and (config.key_model_config is None or config.value_model_config is None)
        ):
            raise ValueError(
                "Shared key/value projections require projection_model_config."
            )
        super().validate_nested_configurations(cfg)

    @classmethod
    def grouping_configuration_roots(
        cls, model: "MultiHeadAttentionAbstract"
    ) -> tuple[tuple[str, object], ...]:
        config = cast(SparseTopKAttentionConfig, model.cfg)
        roots = (
            ()
            if config.kv_has_expert_axis
            else super().grouping_configuration_roots(model)
        )
        return (
            *roots,
            ("SparseTopKAttentionConfig.experts_config", config.experts_config),
        )

    @classmethod
    def validate_experts_configuration(
        cls, model: "MultiHeadAttentionAbstract"
    ) -> None:
        config = cast(SparseTopKAttentionConfig, model.cfg)
        experts = config.experts_config
        if not isinstance(experts, SparseTopKMixtureOfExpertsConfig):
            raise TypeError(
                "Sparse attention requires SparseTopKMixtureOfExpertsConfig."
            )
        if model.causal_attention_mask_flag and experts.capacity_factor != 0:
            raise ValueError(
                "Causal sparse attention requires capacity_factor=0 because "
                "global assignment limits can change earlier tokens."
            )
        if experts.top_k == experts.num_experts:
            raise ValueError(
                "Sparse attention requires top_k less than num_experts because "
                "dense routing is not supported."
            )
        if not isinstance(experts.sampler_config, SamplerConfig):
            raise TypeError(
                "experts_config.sampler_config must be a SamplerConfig, received "
                f"{type(experts.sampler_config).__name__}."
            )
        sampler = experts.resolve_sampler_config()
        if isinstance(sampler.router_config, CentroidRouterConfig):
            raise ValueError("Sparse attention requires nonnegative gates.")
        if model.causal_attention_mask_flag and sampler.couples_rows:
            raise ValueError("Causal attention requires independent token routing.")
        cls.validate_sampler(experts, sampler)
        sampler.validate_for_router_input_dim(model.embedding_dim)
        cls.validate_expert_projections(model, experts)
        cls.validate_routing_descendants(
            experts, causal=model.causal_attention_mask_flag
        )

    @staticmethod
    def has_auxiliary_loss(config: object) -> bool:
        if isinstance(config, HaltingConfig):
            return bool(config.ponder_cost_weight)
        return isinstance(config, SamplerConfig) and any(
            (
                config.coefficient_of_variation_loss_weight,
                config.switch_loss_weight,
                config.zero_centred_loss_weight,
                config.mutual_information_loss_weight,
            )
        )

    @classmethod
    def needs_active_queries(cls, config: object) -> bool:
        return cls.has_auxiliary_loss(config) or (
            isinstance(config, SamplerConfig) and config.balancing_config is not None
        )

    @classmethod
    def validate_routing_descendants(
        cls, experts: SparseTopKMixtureOfExpertsConfig, *, causal: bool
    ) -> None:
        for visit in ConfigurationVisit.walk(experts, "experts_config"):
            config = visit.config
            cls.validate_pointwise_projection(config, visit.path)
            if causal and cls.couples_projection_rows(config):
                raise ValueError(
                    f"Causal attention requires independent token routing at {visit.path}."
                )
            if (
                isinstance(config, SamplerConfig)
                and config.mutual_information_loss_weight
            ):
                raise ValueError(
                    f"{visit.path}.mutual_information_loss_weight must be zero for sparse attention."
                )
            if isinstance(config, RouterConfig):
                cls.validate_scoring_losses(config, visit.path)

    @classmethod
    def validate_scoring_losses(cls, router: RouterConfig, path: str) -> None:
        # The sampler's scoring interface returns logits, without a child loss.
        for child in ConfigurationVisit.walk(
            router.model_config, f"{path}.model_config"
        ):
            if cls.has_auxiliary_loss(child.config):
                raise ValueError(
                    f"Sparse routing scorers cannot carry auxiliary losses at {child.path}."
                )

    @classmethod
    def validate_expert_projections(
        cls,
        model: "MultiHeadAttentionAbstract",
        experts: SparseTopKMixtureOfExpertsConfig,
    ) -> None:
        owner = cast("_SparseExpertOwner", experts.registry_owner())
        query_width = model.query_key_projection_dim or model.embedding_dim
        value_width = model.value_projection_dim or model.embedding_dim
        for projection, input_dim, output_dim in (
            (
                SparseTopKAttentionConfig.projection_experts_config(experts),
                model.embedding_dim,
                query_width,
            ),
            (
                SparseTopKAttentionConfig.reduction_experts_config(experts),
                value_width,
                model.embedding_dim,
            ),
        ):
            owner.VALIDATOR.validate_config(
                projection, input_dim=input_dim, output_dim=output_dim
            )
            cls.validate_projection_stack(
                experts.expert_model_config, input_dim, output_dim
            )

    @staticmethod
    def validate_sampler(
        experts_config: SparseTopKMixtureOfExpertsConfig,
        sampler_config: SamplerConfig,
    ) -> None:
        if sampler_config.top_k != experts_config.top_k:
            raise ValueError(
                "experts_config.top_k must match "
                "experts_config.sampler_config.top_k, got "
                f"{experts_config.top_k} and {sampler_config.top_k}."
            )
        if sampler_config.num_experts != experts_config.num_experts:
            raise ValueError(
                "experts_config.num_experts must match "
                "experts_config.sampler_config.num_experts, got "
                f"{experts_config.num_experts} and {sampler_config.num_experts}."
            )
        router_config = sampler_config.router_config
        if not isinstance(router_config, RouterConfig):
            raise TypeError(
                "experts_config.sampler_config.router_config must be a "
                f"RouterConfig, received {type(router_config).__name__}."
            )
        if router_config.num_experts != experts_config.num_experts:
            raise ValueError(
                "experts_config.num_experts must match experts_config.sampler_config."
                "router_config.num_experts, got "
                f"{experts_config.num_experts} and {router_config.num_experts}."
            )

    @staticmethod
    def validate_expert_key_value_sequence_lengths(
        model: "MultiHeadAttentionAbstract",
    ) -> None:
        if not cast(SparseTopKAttentionConfig, model.cfg).kv_has_expert_axis:
            return
        if model.target_sequence_length != model.source_sequence_length:
            raise ValueError(
                "target_sequence_length and source_sequence_length must be equal "
                "when use_kv_expert_models_flag is True, got "
                f"target_sequence_length={model.target_sequence_length} and "
                f"source_sequence_length={model.source_sequence_length}."
            )

    @classmethod
    def validate_forward_inputs(
        cls,
        model: "MultiHeadAttentionAbstract",
        attention_inputs: "MultiHeadAttentionInputs",
    ) -> None:
        super().validate_forward_inputs(model, attention_inputs)
        cls.validate_expert_key_value_inputs(
            model,
            attention_inputs.query,
            attention_inputs.key,
            attention_inputs.value,
        )
        cls.validate_key_value_projection_shapes(
            attention_inputs.key,
            attention_inputs.value,
        )

    @classmethod
    def validate_projection_inputs(
        cls,
        model: "MultiHeadAttentionAbstract",
        attention_inputs: "MultiHeadAttentionInputs",
        *,
        token_mask: "Tensor | None",
    ) -> None:
        super().validate_projection_inputs(
            model, attention_inputs, token_mask=token_mask
        )
        projector = cast("SparseTopKAttentionProjector", model.projector)
        if not projector.couples_rows:
            return
        padding = attention_inputs.key_padding_mask
        if padding is not None and cls.uses_query_padding(attention_inputs):
            excluded = padding if padding.dtype == torch.bool else padding.isneginf()
            if excluded.any():
                raise ValueError(
                    "Padded self-attention requires independent token routing and capacity_factor=0."
                )
        cls.validate_masked_capacity(
            token_mask, coupled=not projector.experts_config.capacity_factor
        )

    @staticmethod
    def uses_query_padding(inputs: "MultiHeadAttentionInputs") -> bool:
        return (
            inputs.query is inputs.key is inputs.value
            and inputs.static_key is None
            and inputs.static_value is None
        )

    @staticmethod
    def validate_masked_capacity(mask: Tensor | None, *, coupled: bool = False) -> None:
        if mask is None:
            return
        excluded = mask.isneginf()
        if (excluded.any(dim=(-2, -1)) & ~excluded.all(dim=(-2, -1))).any():
            if coupled:
                raise ValueError(
                    "Hard attention exclusions require independent token routing."
                )
            raise ValueError("Hard attention exclusions require capacity_factor=0.")

    @staticmethod
    def validate_expert_key_value_inputs(
        model: "MultiHeadAttentionAbstract",
        query: Tensor,
        key: Tensor,
        value: Tensor,
    ) -> None:
        if not cast(SparseTopKAttentionConfig, model.cfg).kv_has_expert_axis:
            return
        if not (query is key and key is value):
            raise ValueError(
                "query, key, and value must be the same tensor when "
                "use_kv_expert_models_flag is True."
            )

    @classmethod
    def validate_static_key_value_inputs(
        cls,
        model: "MultiHeadAttentionAbstract",
        attention_inputs: "MultiHeadAttentionInputs",
    ) -> None:
        if cast(SparseTopKAttentionConfig, model.cfg).kv_has_expert_axis:
            cls.validate_expert_static_inputs(attention_inputs)
            return
        super().validate_static_key_value_inputs(
            model,
            attention_inputs,
        )

    @staticmethod
    def validate_route_indices(indices: Tensor | None) -> None:
        if indices is None:
            raise RuntimeError("Sparse attention requires indexed expert routes.")

    @staticmethod
    def validate_query_assignments(routing: object) -> None:
        if not isinstance(routing, SparseAttentionRouting):
            raise RuntimeError(
                "Sparse attention output requires the query assignments."
            )
