from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor

from emperor._validation import ConfigurationVisit
from emperor.layers._composition.recurrent.validation.projection import (
    RecurrentProjectionValidator,
)
from emperor.layers._composition.recurrent.validation.reasoning import (
    ReasoningValidator,
)
from emperor.layers._composition.recurrent.variants.evolving_graph.config import (
    EvolvingGraphRecurrentConfig,
)
from emperor.layers._composition.recurrent.variants.evolving_graph.state import (
    EvolvingGraphLayerState,
)

if TYPE_CHECKING:
    from emperor.layers._composition.recurrent.config import RecurrentLayerConfig
    from emperor.layers._state import LayerState


class EvolvingGraphValidator(ReasoningValidator):
    CONFIG = EvolvingGraphRecurrentConfig
    ROLE_FIELDS = ("referral_config", "message_config", "edge_model_config")
    OPTIONAL_FIELDS = {*ReasoningValidator.OPTIONAL_FIELDS, *ROLE_FIELDS}
    PROJECTION_VALIDATOR = RecurrentProjectionValidator

    @classmethod
    def _validate_reasoning(cls, cfg: RecurrentLayerConfig) -> None:
        config = cast(EvolvingGraphRecurrentConfig, cfg)
        for key in ("edge_slots", "edge_dim", "max_nodes", "max_referral_elements"):
            cls.ITERATION_VALIDATOR.validate_positive_integer(key, getattr(config, key))
        cls.validate_finite("address_epsilon", config.address_epsilon)
        if (
            not torch.finfo(torch.float32).tiny
            <= cast(float, config.address_epsilon)
            < 1
        ):
            raise ValueError(
                "address_epsilon must be positive, representable in float32 and below one."
            )
        dim = cast(int, config.edge_dim)
        width = cast(int, config.output_dim)
        slots = cast(int, config.edge_slots)
        largest = max(dim, width) * max(slots * dim, slots * 3, width)
        if largest > cast(int, config.max_referral_elements):
            raise ValueError(
                "Graph projection dimensions exceed max_referral_elements."
            )
        for key in cls.ROLE_FIELDS:
            template = getattr(config, key)
            if template is not None:
                try:
                    cls.PROJECTION_VALIDATOR.validate_template(template, dim, dim)
                except (TypeError, ValueError) as error:
                    raise type(error)(f"{key}: {error}") from error
        for visit in ConfigurationVisit.walk(config, "evolving_graph"):
            if getattr(visit.config, "causal_attention_mask_flag", False):
                raise ValueError(
                    f"{visit.path} uses causal attention. Graph referrals require full context."
                )
            if getattr(visit.config, "sequence_expansion_config", None) is not None:
                raise ValueError("Sequence expansion changes the graph's node set.")

    @classmethod
    def validate_state(cls, state: object, expected_feature_dim: int) -> None:
        super().validate_state(state, expected_feature_dim)
        state = cast("LayerState", state)
        if state.hidden.ndim != 3:
            raise ValueError(
                "Evolving graph requires a rank-three input with a nodes axis."
            )
        if hasattr(state, "target_attention_mask") or getattr(
            state, "causal_prefix_flag", False
        ):
            raise ValueError(
                "Evolving graph requires full context and cannot process a causal decoder."
            )

    @staticmethod
    def validate_budget(config: EvolvingGraphRecurrentConfig, nodes: Tensor) -> None:
        batch, count, width = nodes.shape
        if count > cast(int, config.max_nodes):
            raise ValueError("Input node count exceeds max_nodes.")
        slots = cast(int, config.edge_slots)
        largest = (
            batch
            * count
            * max(
                count * slots**2,
                slots**2 * cast(int, config.edge_dim),
                3 * slots,
                width,
            )
        )
        if largest > cast(int, config.max_referral_elements):
            raise ValueError("Dense graph update exceeds max_referral_elements.")

    @staticmethod
    def validate_layout(nodes: Tensor, padding: Tensor | None, causal: bool) -> None:
        if causal:
            raise ValueError("Graph referrals cannot preserve causal visibility.")
        if padding is not None and padding.device != nodes.device:
            raise ValueError("Graph padding and nodes must share a device.")

    @staticmethod
    def validate_allowed(allowed: object, nodes: Tensor) -> None:
        batch, count, _ = nodes.shape
        if (
            not isinstance(allowed, Tensor)
            or allowed.shape != (batch, count, count)
            or allowed.dtype != torch.bool
            or allowed.device != nodes.device
        ):
            raise ValueError(
                "allowed_destinations must be boolean [batch, nodes, nodes] on the input device."
            )

    @staticmethod
    def validate_topology(
        config: EvolvingGraphRecurrentConfig,
        state: EvolvingGraphLayerState,
        active: Tensor,
        allowed: Tensor,
    ) -> None:
        if (active & ~allowed.any(-1)).any():
            raise ValueError(
                "allowed_destinations must permit a destination for each valid source."
            )
        batch, count = active.shape
        axes = (batch, count, cast(int, config.edge_slots))
        for name, width in (
            ("initial_addresses", count),
            ("initial_edge_features", cast(int, config.edge_dim)),
        ):
            tensor = getattr(state, name)
            if tensor is not None and (
                not isinstance(tensor, Tensor)
                or tensor.shape != (*axes, width)
                or tensor.device != active.device
                or not tensor.is_floating_point()
                or not torch.isfinite(tensor).all()
            ):
                raise ValueError(
                    f"{name} must be a finite floating tensor of shape {(*axes, width)} on the input device."
                )
        addresses = state.initial_addresses
        if addresses is None:
            return
        if (addresses < 0).any():
            raise ValueError("initial_addresses must be nonnegative.")
        if addresses.masked_select(~allowed.unsqueeze(2)).count_nonzero():
            raise ValueError(
                "initial_addresses assign mass to padded or forbidden destinations."
            )
        target = active.unsqueeze(-1).expand(axes).to(addresses.dtype)
        if not torch.allclose(addresses.sum(-1), target, atol=1e-5, rtol=0):
            raise ValueError(
                "initial_addresses must sum to one per valid edge and zero for padding."
            )

    @staticmethod
    def validate_transition(
        nodes: Tensor, output: Tensor, addresses: Tensor, edges: Tensor
    ) -> None:
        if nodes.shape != output.shape:
            raise ValueError(
                "The graph processor must preserve the node layout and feature width."
            )
        if not torch.isfinite(addresses).all() or not torch.isfinite(edges).all():
            raise FloatingPointError("Non-finite graph features or addresses.")
