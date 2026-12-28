"""Learn soft targets through one differentiable update of a virtual readout."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

from emperor.supervision._base import Comparison, Scores, Supervision
from emperor.supervision._validation.objectives import ReadoutValidator

if TYPE_CHECKING:
    from emperor.supervision._config import AuxiliaryTaskDiscoverySupervisionConfig


class AuxiliaryTaskDiscoverySupervision(Supervision):
    VALIDATOR = ReadoutValidator

    def __init__(self, cfg: AuxiliaryTaskDiscoverySupervisionConfig) -> None:
        super().__init__(cfg)
        self.VALIDATOR.validate_prediction_width(cfg.input_dim)
        self.VALIDATOR.validate_classes(cfg.num_classes)
        assert (
            cfg.input_dim is not None
            and cfg.num_classes is not None
            and cfg.meta_step is not None
        )
        self.generator = nn.Linear(cfg.input_dim, cfg.num_classes)
        self.meta_step = cfg.meta_step

    def forward(self, comparison: Comparison) -> Scores:
        self.VALIDATOR.validate_readout(
            comparison, labels_required=True, reference_required=False
        )
        self.VALIDATOR.validate_class_token(
            comparison, self.generator.in_features, self.generator.out_features
        )
        labels, logits = comparison.labels, comparison.logits
        assert labels is not None and logits is not None
        eligible = labels >= 0
        rows = eligible.nonzero().flatten()
        split = rows.numel() // 2
        if split == 0:
            return Scores.empty(logits)
        support, query = rows[:split], rows[split:]
        features = comparison.student[:, 0].detach()
        support_logits = logits[support].float()
        targets = self.generator(features[support]).float().softmax(dim=-1)

        # Only the support fit trains the live network. Only held-out query
        # performance determines whether the generator's targets were useful.
        fit = -(targets.detach() * support_logits.log_softmax(dim=-1)).sum(dim=-1)
        query_logits = self.__virtual_readout(
            features[support],
            support_logits.detach(),
            targets,
            features[query],
            logits.detach()[query],
        )
        outer = self.criterion(query_logits, labels[query])
        return Scores.selected(torch.cat((fit, outer)), eligible)

    def __virtual_readout(
        self,
        support: Tensor,
        base: Tensor,
        targets: Tensor,
        query: Tensor,
        logits: Tensor,
    ) -> Tensor:
        # At a zero linear residual W, the support CE gradient wrt W is
        # (softmax(base) - targets).T @ support / n. This closed form keeps
        # the outer derivative through targets and needs no optimizer state.
        with torch.autocast(device_type=support.device.type, enabled=False):
            residual = base.softmax(dim=-1) - targets
            gradient = residual.T @ support.float() / support.shape[0]
            return logits.float() - self.meta_step * (query.float() @ gradient.T)
