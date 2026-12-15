from dataclasses import dataclass

from torch import Tensor, nn

from emperor.layers import LayerState
from emperor.neuron._feedback.config import NeuronFeedbackConfig
from emperor.neuron._feedback.projections import FeedbackProjections
from emperor.neuron._feedback.rows import FeedbackRows
from emperor.nn import ForwardSchedule


@dataclass(frozen=True, slots=True)
class FeedbackOutput:
    reconstruction: Tensor
    memory: Tensor | None
    synthetic: Tensor | None
    auxiliary: Tensor | None


class NeuronFeedback(nn.Module):
    def __init__(self, cfg: NeuronFeedbackConfig, width: int):
        super().__init__()
        cfg.validate(width)
        self.width = width
        self.cfg = cfg
        self.projections = FeedbackProjections(cfg.projections, width)

    def forward(
        self,
        h: Tensor,
        valid: Tensor,
        memory_input: Tensor | None = None,
        memory_valid: Tensor | None = None,
    ) -> FeedbackOutput:
        self.cfg.VALIDATOR.validate_inputs(
            h, valid, self.width, memory_input, memory_valid
        )
        heads = self.projections
        rows = FeedbackRows(valid)
        if not rows.positions.numel():
            empty = h.masked_fill(~valid[..., None], 0)
            return FeedbackOutput(
                empty, None, empty if heads.synthetic is not None else None, None
            )
        with ForwardSchedule.once_per_recurrent_run():
            features = heads.features(h, rows)
            reconstruction = heads.reconstruction(features.hidden, rows)
            synthetic = (
                heads.synthetic(features.hidden, rows)
                if heads.synthetic is not None
                else None
            )
            memory = heads.compare_memory(memory_input, memory_valid)
        return FeedbackOutput(
            reconstruction.hidden,
            memory.hidden if memory is not None else None,
            synthetic.hidden if synthetic is not None else None,
            LayerState.sum_losses(
                features.loss,
                reconstruction.loss,
                memory.loss if memory is not None else None,
                synthetic.loss if synthetic is not None else None,
            ),
        )
