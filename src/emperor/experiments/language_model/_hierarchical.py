import copy
import math
from typing import TYPE_CHECKING, cast

import torch
from torch import nn
from torchmetrics import Metric, SumMetric

from emperor.embedding.hierarchical.decoder import HierarchicalByteDecoderOutput
from emperor.transformer.hierarchical import HierarchicalLanguageModelBatch

from ._config import HierarchicalObjectiveConfig
from ._records import HierarchicalLanguageModelStepOutput
from ._validation import HierarchicalObjectiveValidator

if TYPE_CHECKING:
    from ._experiment import LanguageModelExperiment


class _AccumulatedRatio(Metric):
    full_state_update = False

    def __init__(self):
        super().__init__()
        self.add_state(
            "numerator",
            default=torch.tensor(0.0, dtype=torch.float64),
            dist_reduce_fx="sum",
        )
        self.add_state(
            "denominator",
            default=torch.tensor(0, dtype=torch.long),
            dist_reduce_fx="sum",
        )

    def update(self, numerator, denominator):
        self.numerator += numerator.detach().double()
        self.denominator += denominator

    def compute(self):
        ratio = self.numerator / self.denominator.clamp_min(1)
        return torch.where(
            self.denominator > 0, ratio, ratio.new_full((), float("nan"))
        )


class HierarchicalLanguageModelHandler(nn.Module):
    VALIDATOR = HierarchicalObjectiveValidator

    def __init__(
        self,
        cfg: HierarchicalObjectiveConfig | None = None,
        overrides: HierarchicalObjectiveConfig | None = None,
    ) -> None:
        super().__init__()
        self.cfg = copy.deepcopy(cfg or HierarchicalObjectiveConfig())
        if overrides is not None:
            self.cfg.update(overrides)
        self.VALIDATOR.validate_objective(self.cfg)
        self.metrics = nn.ModuleDict(
            {
                f"{stage}_stage": nn.ModuleDict(
                    {
                        name: _AccumulatedRatio()
                        for name in (
                            "loss",
                            "symbol_cross_entropy",
                            "auxiliary_loss",
                            "bits_per_byte",
                            "sequence_bits_per_byte",
                        )
                    }
                )
                for stage in ("train", "validation", "test")
            }
        )
        for metrics in self.metrics.values():
            metrics["symbol_nll"] = SumMetric()
            metrics["control_nll"] = SumMetric()

    def step(
        self, model: "LanguageModelExperiment", batch: HierarchicalLanguageModelBatch
    ) -> HierarchicalLanguageModelStepOutput:
        batch = batch.to(model.device)
        output = model(batch)
        self.VALIDATOR.validate_packed_output(output, batch)
        output = cast(HierarchicalByteDecoderOutput, output)
        expected_offsets = torch.cat(
            (
                batch.byte_lengths.new_zeros(1),
                torch.where(batch.attention_mask, batch.byte_lengths + 1, 0)
                .flatten()
                .cumsum(0),
            )
        )
        self.VALIDATOR.validate_token_offsets(output.token_offsets, expected_offsets)
        lengths = batch.byte_lengths.flatten()
        valid = batch.attention_mask.flatten()
        prefixes = batch.byte_prefix_ids.reshape(
            lengths.numel(), batch.byte_prefix_ids.shape[-1]
        )
        byte_positions = torch.arange(prefixes.shape[-1], device=prefixes.device)
        byte_mask = valid[:, None] & (byte_positions < lengths[:, None])
        packed_positions = expected_offsets[:-1, None] + byte_positions
        byte_indices = packed_positions[byte_mask]
        self.VALIDATOR.validate_byte_prefixes(
            batch.labels, byte_indices, prefixes, byte_mask
        )
        control_indices = expected_offsets[1:][valid] - 1
        controls = batch.labels[control_indices]
        self.VALIDATOR.validate_token_endings(controls, lengths, valid)
        self.VALIDATOR.validate_byte_count(batch)
        if batch.labels.numel():
            position_nll = nn.functional.cross_entropy(
                output.logits, batch.labels, reduction="none"
            )
            nll = position_nll.sum()
            byte_nll = position_nll[byte_indices].sum()
            control_nll = position_nll[control_indices].sum()
            cross_entropy = (
                nll if self.cfg.reduction == "sum" else nll / batch.labels.numel()
            )
        else:
            nll = next(model.parameters()).sum() * 0
            cross_entropy = nll
            byte_nll = control_nll = nll
        auxiliary_loss = model.auxiliary_loss.resolve(
            output.loss, reference=output.logits
        )
        return HierarchicalLanguageModelStepOutput(
            total_loss=cross_entropy + self.cfg.auxiliary_weight * auxiliary_loss,
            cross_entropy=cross_entropy,
            logits=output.logits,
            labels=batch.labels,
            auxiliary_loss=auxiliary_loss,
            nll_sum=nll,
            byte_count=batch.byte_count,
            byte_nll_sum=byte_nll,
            control_nll_sum=control_nll,
        )

    def log(self, log_fn, stage, output):
        count = output.labels.numel()
        metrics = self.metrics[f"{stage}_stage"]
        metrics["loss"].update(output.total_loss, 1)
        metrics["symbol_cross_entropy"].update(output.nll_sum, count)
        metrics["auxiliary_loss"].update(output.auxiliary_loss * count, count)
        metrics["bits_per_byte"].update(
            output.byte_nll_sum / math.log(2), output.byte_count
        )
        metrics["sequence_bits_per_byte"].update(
            output.nll_sum / math.log(2), output.byte_count
        )
        metrics["symbol_nll"].update(output.nll_sum.detach())
        metrics["control_nll"].update(output.control_nll_sum.detach())
        log_fn(
            {f"{stage}/{name}": metric for name, metric in metrics.items()},
            on_step=False,
            on_epoch=True,
            prog_bar=stage != "test",
            batch_size=1,
        )
