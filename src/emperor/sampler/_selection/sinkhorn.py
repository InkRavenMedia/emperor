import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class SinkhornSelectionConfig:
    probability: float = 0.001
    temperature: float = 0.5
    softmax: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.probability, bool) or not 0 <= self.probability <= 1:
            raise ValueError("probability must be in [0,1].")
        if (
            isinstance(self.temperature, bool)
            or not math.isfinite(self.temperature)
            or self.temperature <= 0
        ):
            raise ValueError("temperature must be finite and positive.")
        if type(self.softmax) is not bool:
            raise TypeError("softmax must be a bool.")

    def build(self, width: int) -> "SinkhornSelection":
        return SinkhornSelection(self)


class SinkhornSelection(nn.Module):
    def __init__(self, cfg: SinkhornSelectionConfig) -> None:
        super().__init__()
        self.cfg = cfg

    def forward(
        self, logits: Tensor, k: int, mask: Tensor | None, normalize: bool
    ) -> tuple[Tensor, Tensor | None]:
        active = logits if mask is None else logits[mask[:, 0] != 0]
        transport = (
            self.training
            and active.size(0) > 0
            and self.cfg.probability > 0
            and (
                self.cfg.probability == 1
                or bool(torch.rand((), device=logits.device) < self.cfg.probability)
            )
        )
        scores = logits
        if transport:
            plan = self.__log_plan(active.detach())
            if mask is None:
                scores = plan
            else:
                scores = plan.new_zeros(logits.shape)
                scores[mask[:, 0] != 0] = plan
        if k == logits.size(1) and k > 1:
            return scores.softmax(dim=1).to(logits.dtype), None
        indices = scores.argsort(dim=1, descending=True, stable=True)[:, :k]
        values = scores.gather(1, indices).softmax(dim=1)
        return values.to(logits.dtype), indices

    def __log_plan(self, logits: Tensor) -> Tensor:
        rows, experts = logits.shape
        scores = logits.double() if logits.dtype == torch.float64 else logits.float()
        if self.cfg.softmax:
            scores = scores.softmax(dim=1)
        log_plan = scores / self.cfg.temperature
        quota = rows / experts
        for _ in range(100):
            log_plan = (
                log_plan - log_plan.logsumexp(dim=0, keepdim=True) + math.log(quota)
            )
            log_plan = log_plan - log_plan.logsumexp(dim=1, keepdim=True)
            plan = log_plan.exp()
            column_error = torch.linalg.vector_norm(plan.sum(dim=0) - quota)
            row_error = torch.linalg.vector_norm(plan.sum(dim=1) - 1)
            if torch.maximum(column_error, row_error) < 1e-4:
                break
        return log_plan
