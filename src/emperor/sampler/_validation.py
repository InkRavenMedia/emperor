import copy
import math
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

from torch import Tensor

from emperor._validation import ValidatorBase

if TYPE_CHECKING:
    from emperor.sampler._config import CentroidRouterConfig
    from emperor.sampler._router import RouterModel
    from emperor.sampler._routers.centroid import CentroidRouter
    from emperor.sampler._sampler import SamplerModel


class SamplerDimensionValidationMixin:
    @staticmethod
    def _validate_positive_integer(name: str, value: int) -> None:
        if value <= 0:
            raise ValueError(f"{name} must be a positive integer, received {value!r}.")


class SamplerModelValidator(SamplerDimensionValidationMixin, ValidatorBase):
    OPTIONAL_FIELDS = {"router_config", "balancing_config", "selection_config"}

    @classmethod
    def validate(cls, model: "SamplerModel") -> None:
        cls.validate_required_fields(model.sampler_config)
        cls.validate_field_types(model.sampler_config)
        cls._validate_sampler_dimensions(model)
        cls._validate_router_config(model)

    @classmethod
    def validate_config(
        cls,
        sampler_config,
        *,
        router_input_dim: int | None = None,
    ) -> None:
        validation_target = SimpleNamespace(
            sampler_config=sampler_config,
            num_experts=sampler_config.num_experts,
            router_config=sampler_config.router_config,
        )
        cls.validate(validation_target)

        from emperor.sampler._selection.full import SamplerFull
        from emperor.sampler._selection.sparse import SamplerSparse
        from emperor.sampler._selection.top_k import SamplerTopk

        if sampler_config.top_k == 1:
            selection_owner = SamplerSparse
        elif sampler_config.top_k == sampler_config.num_experts:
            selection_owner = SamplerFull
        else:
            selection_owner = SamplerTopk
        selection_owner.VALIDATOR.validate_config(sampler_config)

        if sampler_config.router_config is None:
            return
        resolved_router_config = copy.deepcopy(sampler_config.router_config)
        if router_input_dim is not None:
            resolved_router_config.input_dim = router_input_dim
        router_owner = resolved_router_config._registry_owner()
        router_owner.VALIDATOR.validate_config(resolved_router_config)

    @classmethod
    def _validate_sampler_dimensions(cls, model: "SamplerModel") -> None:
        cls._validate_positive_integer("top_k", model.sampler_config.top_k)
        cls._validate_positive_integer("num_experts", model.num_experts)
        if model.sampler_config.top_k > model.num_experts:
            raise ValueError(
                "top_k cannot exceed num_experts for SamplerModel, "
                f"received top_k={model.sampler_config.top_k}, "
                f"num_experts={model.num_experts}."
            )

    @staticmethod
    def _validate_router_config(model: "SamplerModel") -> None:
        router_config = model.router_config
        if router_config is None:
            return
        from emperor.sampler._config import RouterConfig

        if not isinstance(router_config, RouterConfig):
            raise TypeError(
                "router_config must be a RouterConfig for SamplerModel, "
                f"got {type(router_config).__name__}."
            )
        if router_config.num_experts != model.sampler_config.num_experts:
            raise ValueError(
                "router_config.num_experts must match sampler_config.num_experts, "
                f"received router_config.num_experts={router_config.num_experts} and "
                f"sampler_config.num_experts={model.sampler_config.num_experts}."
            )
        if router_config.noisy_topk_flag != model.sampler_config.noisy_topk_flag:
            raise ValueError(
                "router_config.noisy_topk_flag must match "
                "sampler_config.noisy_topk_flag, received "
                f"router_config.noisy_topk_flag={router_config.noisy_topk_flag!r} "
                "and "
                f"sampler_config.noisy_topk_flag={model.sampler_config.noisy_topk_flag!r}."
            )
        if (
            router_config.output_dim is not None
            and router_config.output_dim != model.sampler_config.required_logit_width()
        ):
            raise ValueError(
                "router_config.output_dim must match the sampler's required logit width."
            )

    @staticmethod
    def validate_forward_inputs(input_matrix) -> None:
        if not isinstance(input_matrix, Tensor):
            raise TypeError(
                "input_matrix must be a Tensor, "
                f"received {type(input_matrix).__name__}."
            )
        if input_matrix.dim() != 2:
            raise ValueError(
                "SamplerModel expects a 2D input tensor (batch_size, features), "
                f"received a {input_matrix.dim()}D tensor with shape "
                f"{tuple(input_matrix.shape)}."
            )

    @staticmethod
    def validate_router_override(router_config: object) -> None:
        if router_config is None:
            raise ValueError(
                "SamplerConfig.router_config must be set before overriding."
            )

    @staticmethod
    def validate_routing_mask(rows: Tensor, mask: object) -> None:
        if not isinstance(mask, Tensor) or mask.shape != (rows.shape[0], 1):
            raise ValueError("Routing skip_mask must be [rows, 1].")

    @staticmethod
    def validate_projection_loss(loss: Tensor | None) -> None:
        if loss is not None and (loss.requires_grad or bool(loss.detach().ne(0).any())):
            raise ValueError("Routing projections must not add an auxiliary loss.")


class RouterModelValidator(SamplerDimensionValidationMixin, ValidatorBase):
    OPTIONAL_FIELDS = {"input_dim", "output_dim"}

    @classmethod
    def validate(cls, model: "RouterModel | CentroidRouter | SimpleNamespace") -> None:
        cls.validate_required_fields(model.cfg)
        cls.validate_field_types(model.cfg)
        cls._validate_input_dimension(model.input_dim)
        cls._validate_positive_integer("input_dim", model.input_dim)
        cls._validate_positive_integer("num_experts", cast(int, model.num_experts))
        if model.cfg.output_dim is not None:
            cls._validate_positive_integer("output_dim", model.cfg.output_dim)
        cls._validate_model_config(model.cfg.model_config)

    @classmethod
    def validate_config(cls, router_config) -> None:
        cls.validate(
            SimpleNamespace(
                cfg=router_config,
                input_dim=router_config.input_dim,
                num_experts=router_config.num_experts,
            )
        )
        cls._validate_builtin_model_config(router_config)

    @staticmethod
    def _validate_builtin_model_config(router_config) -> None:
        from emperor.layers import LayerStackConfig, MirroredLayerStackConfig

        model_config = router_config.model_config
        if type(model_config) not in (LayerStackConfig, MirroredLayerStackConfig):
            return
        resolved_config = copy.deepcopy(model_config)
        dimension_overrides = router_config.model_dimension_overrides()
        resolved_config.input_dim = dimension_overrides.input_dim
        resolved_config.output_dim = dimension_overrides.output_dim
        resolved_config._registry_owner().VALIDATOR.validate_config(resolved_config)

    @staticmethod
    def _validate_input_dimension(value: object) -> None:
        if value is None:
            raise ValueError("input_dim is required for RouterConfig, received None")
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError(
                f"input_dim must be int for RouterConfig, got {type(value).__name__}"
            )

    @staticmethod
    def _validate_model_config(model_config: object) -> None:
        from emperor.config import ConfigBase

        if not isinstance(model_config, ConfigBase):
            raise TypeError(
                "model_config must be a ConfigBase for RouterConfig, "
                f"got {type(model_config).__name__}."
            )

    @staticmethod
    def validate_forward_inputs(
        model: "RouterModel | CentroidRouter", input_batch: object
    ) -> None:
        if not isinstance(input_batch, Tensor):
            raise TypeError(
                "RouterModel input_batch must be a Tensor, "
                f"received {type(input_batch).__name__}."
            )
        if input_batch.dim() != 2:
            raise ValueError(
                "RouterModel expects a 2D input tensor (batch_size, input_dim), "
                f"received a {input_batch.dim()}D tensor with shape "
                f"{tuple(input_batch.shape)}."
            )
        if input_batch.shape[1] != model.input_dim:
            raise ValueError(
                "RouterModel input feature dimension must match input_dim, "
                f"received input_dim={model.input_dim} and input shape "
                f"{tuple(input_batch.shape)}."
            )


class BranchRouterValidator(RouterModelValidator):
    @staticmethod
    def validate_branch_destination_count(num_experts: int | None) -> None:
        if num_experts is None or num_experts < 2:
            raise ValueError("BRANCH requires at least two destinations.")

    @staticmethod
    def validate_branch_scores(
        scores: Tensor, input_batch: Tensor, router_output_dim: int
    ) -> None:
        if scores.shape != (input_batch.size(0), router_output_dim):
            raise ValueError(
                "BRANCH projection must return one score per internal node."
            )


class CentroidRouterValidator(RouterModelValidator):
    OPTIONAL_FIELDS = RouterModelValidator.OPTIONAL_FIELDS | {"model_config"}

    @classmethod
    def validate(cls, model: "RouterModel | CentroidRouter | SimpleNamespace") -> None:
        super().validate(model)
        cfg = cast("CentroidRouterConfig", model.cfg)
        if not 0 <= cfg.retention <= 1 or not math.isfinite(cfg.gain) or cfg.gain < 0:
            raise ValueError(
                "Centroid retention must be in [0,1] and gain finite and non-negative."
            )
        if cfg.output_dim is not None or cfg.noisy_topk_flag:
            raise ValueError("Centroids require one cosine per candidate.")

    @staticmethod
    def _validate_model_config(model_config: object) -> None:
        if model_config is not None:
            raise ValueError("Centroid routing has no projection model.")


class SamplerMonitorValidator:
    @staticmethod
    def validate_positive_integer(option_name: str, option_value: object) -> None:
        if not isinstance(option_value, int):
            raise TypeError(
                f"{option_name} must be an integer, "
                f"received {type(option_value).__name__}."
            )
        if isinstance(option_value, bool) or option_value <= 0:
            raise ValueError(
                f"{option_name} must be a positive integer, received {option_value!r}."
            )
