import torch
import torch.nn.functional as F
from torch import Tensor

from emperor.layers import LayerState
from emperor.sampler._balancing.base import RoutingBatch, RoutingPolicy
from emperor.sampler._config import BranchRouterConfig
from emperor.sampler._router import RouterModel


class ArrivalAnchors(RoutingPolicy):
    mean_scores: Tensor
    steps: Tensor

    def __init__(self, nodes: int) -> None:
        super().__init__()
        self.register_buffer("mean_scores", torch.zeros(nodes))
        self.register_buffer("steps", torch.zeros(nodes, dtype=torch.long))

    def update(self, observation: Tensor) -> None:
        totals, arrivals = observation.sum(0).unbind()
        occupied = arrivals > 0
        self.steps.add_(occupied)
        mean = totals / arrivals.masked_fill(~occupied, 1)
        rate = self.steps.clamp_min(1).to(mean.dtype).reciprocal().clamp_min(0.01)
        self.mean_scores.lerp_(mean, rate * occupied)


class BranchRouter(RouterModel):
    def __init__(
        self, cfg: BranchRouterConfig, overrides: BranchRouterConfig | None = None
    ) -> None:
        super().__init__(cfg, overrides)
        self.anchors = ArrivalAnchors(self.router_output_dim)

    def forward(
        self, input_batch: Tensor, *, input_mask: Tensor | None = None
    ) -> LayerState:
        if self.training and torch.is_grad_enabled():
            RoutingBatch.recomputing()
        state = super().forward(input_batch, input_mask=input_mask)
        scores = state.hidden.to(self.anchors.mean_scores.dtype)
        if scores.shape != (input_batch.size(0), self.router_output_dim):
            raise ValueError(
                "BRANCH projection must return one score per internal node."
            )
        paths = scores.new_zeros((scores.size(0), 1))
        observations: list[Tensor] = []
        start = 0
        while start < self.router_output_dim:
            end = start + paths.size(1)
            level = scores[:, start:end]
            anchor = self.anchors.mean_scores[start:end]
            if self.training:
                arrivals = paths.detach().exp()
                if input_mask is not None:
                    arrivals = arrivals.masked_fill(input_mask == 0, 0)
                mass = arrivals.sum(0)
                total = (level * arrivals).sum(0)
                anchor = total / mass.masked_fill(mass == 0, 1)
                observations.append(torch.stack((total.detach(), mass)))
            centered = level - anchor
            children = torch.stack(
                (F.logsigmoid(-centered), F.logsigmoid(centered)), dim=2
            )
            paths = (paths.unsqueeze(2) + children).flatten(1)
            start = end
        if observations:
            RoutingBatch.record(
                self.anchors, torch.cat(observations, dim=1).unsqueeze(0)
            )
        # Padded leaves are never destinations. Condition on the real leaves.
        paths = paths[:, : self.num_experts]
        return LayerState(
            hidden=paths.log_softmax(dim=1).to(state.hidden.dtype), loss=state.loss
        )
