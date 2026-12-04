from collections.abc import Callable
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from emperor.neuron._options import TerminalConnectionShapeOptions
from emperor.neuron._terminal.connection_topology import TargetCoordinateBuilder
from emperor.neuron._terminal.routing import RoutingTreeDelegate
from emperor.neuron._terminal.validation import Validator
from emperor.nn import Module
from emperor.sampler import SamplerModel

if TYPE_CHECKING:
    from emperor.neuron._config import TerminalConfig


RouteObserver = Callable[[Tensor, Tensor, Tensor], None]


def sample_coordinate_routes(
    sampler: SamplerModel | RoutingTreeDelegate,
    input: Tensor,
    candidates: Tensor,
    observe_routes: RouteObserver | None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Report each decision in the sampler's own order, including escape coordinates.

    The observer receives dense logits [batch, candidates], the candidate table
    [candidates, 3], and the actual selected coordinates [batch, top_k, 3].
    """
    if observe_routes is None:
        selection = sampler.sample_probabilities_and_indices(input)
    else:
        sample_with_logits = getattr(sampler, "sample_with_routing_logits", None)
        if sample_with_logits is None:
            raise ValueError(
                "Physical routing observations require a sampler with dense routing logits."
            )
        selection, logits = sample_with_logits(input)

    probabilities, indices, _, auxiliary_loss = selection
    if indices is None:
        indices = torch.arange(candidates.shape[0], device=input.device).expand(
            input.shape[0], -1
        )
    elif indices.ndim == 1:
        indices = indices.unsqueeze(-1)
    if probabilities.ndim == 1:
        probabilities = probabilities.unsqueeze(-1)
    candidates = candidates.to(indices.device)
    selected_coordinates = candidates[indices]
    if observe_routes is not None:
        observe_routes(logits, candidates, selected_coordinates)
    return probabilities, selected_coordinates, auxiliary_loss


class Terminal(Module):
    VALIDATOR = Validator

    def __init__(
        self,
        cfg: "TerminalConfig",
        overrides: "TerminalConfig | None" = None,
    ):
        super().__init__()
        self.cfg: TerminalConfig = self._override_config(cfg, overrides)
        self.VALIDATOR.validate_config_fields(self.cfg)
        self.input_dim: int = self.cfg.input_dim
        self.x_axis_position: int = self.cfg.x_axis_position
        self.y_axis_position: int = self.cfg.y_axis_position
        self.z_axis_position: int = self.cfg.z_axis_position
        self.xy_axis_range: int = self.cfg.xy_axis_range.value
        self.z_axis_range: int = self.cfg.z_axis_range.value
        self.connection_shape: TerminalConnectionShapeOptions = (
            self.cfg.connection_shape
        )
        self.sampler_config = self.cfg.sampler_config
        self.routing_tree_config = self.cfg.routing_tree_config
        self.__initialize_neuron_connections()
        self.VALIDATOR.validate(self)
        self.sampler = self.__build_sampler()

    def __initialize_neuron_connections(self) -> None:
        builder = TargetCoordinateBuilder(self.cfg)
        self.total_neuron_connections = builder.get_total_neuron_connections()
        candidate_coordinates = builder.build()
        self.register_buffer(
            "neuron_connections",
            candidate_coordinates,
            persistent=False,
        )

    def __build_sampler(self):
        if self.routing_tree_config is not None:
            return RoutingTreeDelegate(
                cfg=self.cfg,
                neuron_connections=self.neuron_connections,
            )
        if self.sampler_config.router_config is None:
            return self.sampler_config.build()
        return self.sampler_config.build_with_router_input_dim(self.input_dim)

    def forward(
        self, input: Tensor, *, observe_routes: RouteObserver | None = None
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        self.VALIDATOR.validate_forward_input(self, input)
        probabilities, selected_neurons, auxiliary_loss = sample_coordinate_routes(
            self.sampler, input, self.neuron_connections, observe_routes
        )
        return (input, probabilities, selected_neurons, auxiliary_loss)
