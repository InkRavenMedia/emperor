import math

import torch
import torch.nn.functional as F
from torch import Tensor

from emperor.layers import LayerState
from emperor.nn import Module
from emperor.sampler._balancing.base import RoutingBatch, RoutingPolicy
from emperor.sampler._config import CentroidRouterConfig
from emperor.sampler._validation import RouterModelValidator


class CentroidRouterValidator(RouterModelValidator):
    OPTIONAL_FIELDS = RouterModelValidator.OPTIONAL_FIELDS | {"model_config"}

    @classmethod
    def validate(cls, model: "CentroidRouter") -> None:
        super().validate(model)
        cfg = model.cfg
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


class CentroidState(RoutingPolicy):
    centroids: Tensor
    bias: Tensor

    def __init__(self, cfg: CentroidRouterConfig) -> None:
        super().__init__()
        self.gain = cfg.gain
        self.retention = cfg.retention
        self.register_buffer("centroids", torch.zeros(cfg.num_experts, cfg.input_dim))
        self.register_buffer("bias", torch.zeros(cfg.num_experts))

    def observe(self, rows: Tensor, ids: Tensor, mask: Tensor | None) -> None:
        if not self.training or not torch.is_grad_enabled():
            return
        if mask is not None:
            active = mask[:, 0] != 0
            rows, ids = rows[active], ids[active]
        if not rows.size(0):
            return
        rows = rows.detach().to(self.centroids.dtype)
        totals = rows.new_zeros((self.bias.numel(), rows.size(1) + 1))
        assigned = torch.cat((rows, rows.new_ones(rows.size(0), 1)), dim=1)
        totals.index_add_(
            0, ids.reshape(-1), assigned.repeat_interleave(ids.size(1), dim=0)
        )
        RoutingBatch.record(self, totals.unsqueeze(0))

    def update(self, observation: Tensor) -> None:
        totals = observation.sum(0)
        counts = totals[:, -1]
        means = totals[:, :-1] / counts.clamp_min(1)[:, None]
        rate = (1 - self.retention) * (counts > 0).to(means.dtype)
        self.centroids.lerp_(means, rate[:, None])
        self.bias.add_((counts.mean() - counts).sign(), alpha=self.gain)


class CentroidRouter(Module):
    VALIDATOR = CentroidRouterValidator

    def __init__(
        self, cfg: CentroidRouterConfig, overrides: CentroidRouterConfig | None = None
    ) -> None:
        super().__init__()
        self.cfg = self._override_config(cfg, overrides)
        self.input_dim = self.cfg.input_dim
        self.num_experts = self.cfg.num_experts
        self.VALIDATOR.validate(self)
        self.state = CentroidState(self.cfg)

    def forward(self, input_batch: Tensor) -> LayerState:
        self.VALIDATOR.validate_forward_inputs(self, input_batch)
        if self.training and torch.is_grad_enabled():
            RoutingBatch.recomputing()
        with torch.autocast(device_type=input_batch.device.type, enabled=False):
            rows = F.normalize(input_batch.to(self.state.centroids.dtype), dim=1)
            directions = F.normalize(self.state.centroids, dim=1)
            return LayerState(hidden=rows @ directions.T)

    def select(
        self, rows: Tensor, k: int, mask: Tensor | None
    ) -> tuple[Tensor, Tensor | None, Tensor]:
        scores = self(rows).hidden
        if k == self.num_experts and k > 1:
            ids = torch.arange(k, device=rows.device).expand(rows.size(0), -1)
            self.state.observe(rows, ids, mask)
            return scores.to(rows.dtype), None, scores
        ranked = scores.detach() + self.state.bias
        ids = ranked.argsort(dim=1, descending=True, stable=True)[:, :k]
        self.state.observe(rows, ids, mask)
        return scores.gather(1, ids).to(rows.dtype), ids, scores
