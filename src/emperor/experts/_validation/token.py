from typing import TYPE_CHECKING, TypeVar

import torch
from torch import Tensor

from emperor._validation import AdaptiveGroupingTraversal
from emperor.experts._config import TokenMixtureOfExpertsConfig
from emperor.experts._options import RoutingInitializationMode
from emperor.experts._validation.mixture import MixtureOfExpertsValidator

if TYPE_CHECKING:
    from emperor.experts._model import MixtureOfExpertsModel
    from emperor.experts._token import TokenMixtureOfExperts


_TokenConfig = TypeVar("_TokenConfig", bound=TokenMixtureOfExpertsConfig)


class TokenMixtureOfExpertsValidator(MixtureOfExpertsValidator[_TokenConfig]):
    CONFIG_TYPE = TokenMixtureOfExpertsConfig
    OPTIONAL_FIELDS = {"sampler_config"}

    @classmethod
    def _validate_configuration(cls, cfg: _TokenConfig) -> None:
        super()._validate_configuration(cfg)
        if cfg.routing_initialization_mode == RoutingInitializationMode.LAYER:
            cls.validate_sampler(cfg, input_dim=cfg.input_dim)
        cls.validate_expert_adaptive_grouping(cfg)

    @staticmethod
    def validate_sampler(
        cfg: TokenMixtureOfExpertsConfig, *, input_dim: int | None
    ) -> None:
        from emperor.sampler import CentroidRouterConfig, RouterConfig, SamplerConfig

        sampler = cfg.sampler_config
        ownership = cfg.routing_initialization_mode
        if not isinstance(sampler, SamplerConfig):
            if ownership == RoutingInitializationMode.SHARED:
                raise TypeError(
                    "Shared token routing requires sampler_config to be a SamplerConfig."
                )
            raise TypeError(
                "Configuration Error: 'sampler_config' must be of type "
                "SamplerConfig when 'routing_initialization_mode' is LAYER, "
                f"received type {type(sampler).__name__}"
            )
        if isinstance(sampler.router_config, CentroidRouterConfig):
            raise ValueError("Token experts require nonnegative routing gates.")
        if not isinstance(sampler.router_config, RouterConfig):
            if ownership == RoutingInitializationMode.SHARED:
                raise TypeError(
                    "Shared sampler_config.router_config must be a RouterConfig."
                )
            raise TypeError(
                "Configuration Error: 'sampler_config.router_config' must be of "
                "type RouterConfig when 'routing_initialization_mode' is LAYER, "
                f"received type {type(sampler.router_config).__name__}"
            )
        sampler = cfg.resolve_sampler_config()
        if cfg.routing_width != sampler.top_k:
            if ownership == RoutingInitializationMode.SHARED:
                raise ValueError(
                    "Shared sampler_config.top_k must match the expert routing width."
                )
            raise ValueError(
                "Configuration Error: mixture top_k must match "
                "sampler_config.top_k, received "
                f"top_k={cfg.routing_width} and sampler_config.top_k={sampler.top_k}"
            )
        if cfg.num_experts != sampler.num_experts:
            if ownership == RoutingInitializationMode.SHARED:
                raise ValueError(
                    "Shared sampler_config.num_experts must match the expert count."
                )
            raise ValueError(
                "Configuration Error: mixture num_experts must match "
                "sampler_config.num_experts, received "
                f"num_experts={cfg.num_experts} and "
                f"sampler_config.num_experts={sampler.num_experts}"
            )
        sampler.validate_for_router_input_dim(input_dim)

    @staticmethod
    def validate_grouped_row_preservation(
        config: TokenMixtureOfExpertsConfig, *, path: str
    ) -> None:
        if (
            config.compute_expert_mixture_flag is False
            and config.routing_width is not None
            and config.routing_width != 1
        ):
            raise ValueError(
                f"{path} cannot precede grouping with multiple unreduced expert rows; "
                "enable expert mixture reduction or use top_k=1."
            )

    @staticmethod
    def validate_expert_adaptive_grouping(cfg: TokenMixtureOfExpertsConfig) -> None:
        for path, augmentation in AdaptiveGroupingTraversal(
            cfg.expert_model_config, root="MixtureOfExpertsConfig.expert_model_config"
        ).configs():
            validator = augmentation.registry_owner().VALIDATOR
            validator.validate_grouping_expert_input(augmentation, path=path)

    @staticmethod
    def validate_grouping_skip_mask(
        model: "TokenMixtureOfExperts | MixtureOfExpertsModel", skip_mask: Tensor | None
    ) -> None:
        if skip_mask is None or not (skip_mask == 0).any():
            return
        if AdaptiveGroupingTraversal(model.cfg, root="MixtureOfExpertsConfig").paths():
            raise ValueError(
                "Adaptive grouping requires all-active skip_mask rows; inactive rows are not removed by dispatch."
            )

    @classmethod
    def validate_forward_inputs(
        cls,
        model: "TokenMixtureOfExperts",
        input_batch: Tensor,
        probabilities: Tensor | None,
        indices: Tensor | None,
        skip_mask: Tensor | None = None,
    ) -> None:
        cls.validate_input_batch(model, input_batch)
        if probabilities is not None:
            cls.validate_probabilities(
                model, input_batch, probabilities, flattened=False
            )
        cls.validate_indices(model, input_batch, indices, flattened=False)
        cls.validate_external_routing_inputs(model, probabilities, indices)
        cls.validate_skip_mask(input_batch, skip_mask, input_batch.shape[0])
        cls.validate_grouping_skip_mask(model, skip_mask)

    @classmethod
    def validate_reduce_forward_inputs(
        cls,
        model: "TokenMixtureOfExperts",
        input_batch: Tensor,
        probabilities: Tensor | None,
        indices: Tensor | None,
        skip_mask: Tensor | None = None,
    ) -> None:
        cls.validate_input_batch(model, input_batch)
        if model.routing_initialization_mode == RoutingInitializationMode.LAYER:
            raise ValueError("Preassigned expert rows require external routing.")
        cls.validate_external_routing_inputs(model, probabilities, indices)
        assert probabilities is not None
        cls.validate_probabilities(model, input_batch, probabilities, flattened=True)
        cls.validate_indices(model, input_batch, indices, flattened=True)
        if probabilities.numel() != input_batch.shape[0]:
            raise ValueError(
                "Input Error: 'probabilities' must contain one routing weight per "
                "flattened reduce input sample, received probabilities shape "
                f"{tuple(probabilities.shape)} and input_batch shape "
                f"{tuple(input_batch.shape)}."
            )
        if indices is not None and indices.numel() != input_batch.shape[0]:
            raise ValueError(
                "Input Error: 'indices' must contain one expert id per flattened "
                "reduce input sample, received indices shape "
                f"{tuple(indices.shape)} and input_batch shape "
                f"{tuple(input_batch.shape)}."
            )
        cls.validate_skip_mask(input_batch, skip_mask, probabilities.shape[0])
        cls.validate_grouping_skip_mask(model, skip_mask)

    @classmethod
    def validate_external_routing_inputs(
        cls,
        model: "TokenMixtureOfExperts",
        probabilities: Tensor | None,
        indices: Tensor | None,
    ) -> None:
        if model.routing_initialization_mode == RoutingInitializationMode.LAYER:
            cls.validate_external_probabilities_are_not_given(probabilities, indices)
            return
        if probabilities is None:
            raise ValueError(
                "Missing input: 'probabilities' must be supplied when external "
                "routing is used by MixtureOfExperts."
            )
        cls.validate_external_indices(indices)

    @staticmethod
    def validate_external_indices(indices: Tensor | None) -> None:
        raise NotImplementedError(
            "A token mixture must define its external index contract."
        )

    @classmethod
    def validate_indices(
        cls,
        model: "TokenMixtureOfExperts",
        input_batch: Tensor,
        indices: Tensor | None,
        *,
        flattened: bool = False,
    ) -> None:
        pass

    @staticmethod
    def validate_skip_mask(
        input_batch: Tensor,
        skip_mask: object,
        expected_batch_size: int,
    ) -> None:
        if skip_mask is None:
            return
        if not isinstance(skip_mask, Tensor):
            raise TypeError(
                "Input Error: 'skip_mask' must be a Tensor or None for "
                f"MixtureOfExperts, received {type(skip_mask).__name__}."
            )
        if skip_mask.dim() != 2:
            raise ValueError(
                "Input Error: 'skip_mask' must have shape (batch_size, 1) for "
                "MixtureOfExperts, received a "
                f"{skip_mask.dim()}D tensor with shape {tuple(skip_mask.shape)}."
            )
        if skip_mask.shape[1] != 1:
            raise ValueError(
                "Input Error: 'skip_mask' feature dimension must be 1 for "
                "MixtureOfExperts, received shape "
                f"{tuple(skip_mask.shape)}."
            )
        if skip_mask.shape[0] != expected_batch_size:
            raise ValueError(
                "Input Error: 'skip_mask' batch dimension must match the expected "
                "routing batch size for MixtureOfExperts, received skip_mask shape "
                f"{tuple(skip_mask.shape)} and expected batch size "
                f"{expected_batch_size}."
            )
        if skip_mask.device != input_batch.device:
            raise ValueError(
                "Input Error: 'skip_mask' must be on the same device as "
                "input_batch for MixtureOfExperts, received "
                f"skip_mask device {skip_mask.device} and input_batch device "
                f"{input_batch.device}."
            )

    @staticmethod
    def validate_input_batch(
        model: "TokenMixtureOfExperts", input_batch: object
    ) -> None:
        if not isinstance(input_batch, Tensor):
            raise TypeError(
                "Input Error: 'input_batch' must be a Tensor for MixtureOfExperts, "
                f"received {type(input_batch).__name__}."
            )
        if input_batch.dim() != 2:
            raise ValueError(
                "Input Error: MixtureOfExperts expects a 2D input tensor "
                "(batch_size, input_dim), received a "
                f"{input_batch.dim()}D tensor with shape {tuple(input_batch.shape)}."
            )
        if input_batch.shape[-1] != model.input_dim:
            raise ValueError(
                "Input Error: input feature dimension must match 'input_dim' for "
                "MixtureOfExperts, received "
                f"input_dim={model.input_dim} and input shape "
                f"{tuple(input_batch.shape)}."
            )
        if input_batch.shape[0] == 0:
            raise ValueError(
                "Input Error: MixtureOfExperts requires at least one input sample, "
                f"received input shape {tuple(input_batch.shape)}."
            )

    @classmethod
    def validate_probabilities(
        cls,
        model: "TokenMixtureOfExperts",
        input_batch: Tensor,
        probabilities: Tensor,
        *,
        flattened: bool = False,
    ) -> None:
        cls.validate_tensor_is_vector_or_matrix("probabilities", probabilities)
        if not flattened:
            cls.validate_batch_dimension("probabilities", probabilities, input_batch)
        cls.validate_routing_width("probabilities", probabilities, model.top_k)
        cls.validate_probabilities_floating(probabilities)
        cls.validate_probabilities_dtype(input_batch, probabilities)
        cls.validate_probabilities_device(input_batch, probabilities)
        cls.validate_probabilities_finite(probabilities)
        cls.validate_probabilities_range(probabilities)

    @staticmethod
    def validate_probabilities_floating(probabilities: Tensor) -> None:
        if not torch.is_floating_point(probabilities):
            raise TypeError(
                "Input Error: 'probabilities' must have a floating-point dtype "
                f"for MixtureOfExperts, received dtype {probabilities.dtype}."
            )

    @staticmethod
    def validate_probabilities_dtype(
        input_batch: Tensor,
        probabilities: Tensor,
    ) -> None:
        if probabilities.dtype != input_batch.dtype:
            raise ValueError(
                "Input Error: 'probabilities' dtype must match input_batch dtype "
                f"for MixtureOfExperts, received probabilities dtype "
                f"{probabilities.dtype} and input_batch dtype {input_batch.dtype}."
            )

    @staticmethod
    def validate_probabilities_device(
        input_batch: Tensor,
        probabilities: Tensor,
    ) -> None:
        if probabilities.device != input_batch.device:
            raise ValueError(
                "Input Error: 'probabilities' device must match input_batch device "
                f"for MixtureOfExperts, received probabilities device "
                f"{probabilities.device} and input_batch device {input_batch.device}."
            )

    @staticmethod
    def validate_probabilities_finite(probabilities: Tensor) -> None:
        if not torch.isfinite(probabilities).all().item():
            raise ValueError(
                "Input Error: 'probabilities' values must all be finite for "
                "MixtureOfExperts."
            )

    @staticmethod
    def validate_probabilities_range(probabilities: Tensor) -> None:
        values_are_out_of_range = torch.logical_or(
            probabilities < 0.0,
            probabilities > 1.0,
        ).any()
        if values_are_out_of_range.item():
            raise ValueError(
                "Input Error: 'probabilities' values must be in the closed interval "
                "[0, 1] for MixtureOfExperts."
            )

    @staticmethod
    def validate_tensor_is_vector_or_matrix(name: str, tensor: object) -> None:
        if not isinstance(tensor, Tensor):
            raise TypeError(
                f"Input Error: '{name}' must be a Tensor for MixtureOfExperts, "
                f"received {type(tensor).__name__}."
            )
        if tensor.dim() not in (1, 2):
            raise ValueError(
                f"Input Error: '{name}' must be a 1D or 2D tensor for "
                f"MixtureOfExperts, received a {tensor.dim()}D tensor with shape "
                f"{tuple(tensor.shape)}."
            )

    @staticmethod
    def validate_batch_dimension(
        name: str, tensor: Tensor, input_batch: Tensor
    ) -> None:
        if tensor.shape[0] != input_batch.shape[0]:
            raise ValueError(
                f"Input Error: '{name}' batch dimension must match input_batch, "
                f"received {name} shape {tuple(tensor.shape)} and input_batch shape "
                f"{tuple(input_batch.shape)}."
            )

    @staticmethod
    def validate_routing_width(name: str, tensor: Tensor, top_k: int) -> None:
        if top_k == 1:
            valid_shape = tensor.dim() == 1 or tensor.shape[-1] == 1
        else:
            valid_shape = tensor.dim() == 2 and tensor.shape[-1] == top_k
        if not valid_shape:
            raise ValueError(
                f"Input Error: '{name}' routing dimension must match top_k, "
                f"received top_k={top_k} and {name} shape {tuple(tensor.shape)}."
            )

    @staticmethod
    def validate_causal_prefix_support(causal_prefix_flag: bool) -> None:
        if causal_prefix_flag:
            raise ValueError("Causal prefix routing requires Soft MoE.")
