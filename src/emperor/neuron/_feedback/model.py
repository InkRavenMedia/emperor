from dataclasses import dataclass

from torch import Tensor, nn

from emperor.layers import LayerState
from emperor.neuron._feedback.config import NeuronFeedbackConfig
from emperor.neuron._feedback.projections import FeedbackProjections
from emperor.neuron._feedback.rows import FeedbackRows
from emperor.nn import ForwardSchedule


@dataclass(frozen=True, slots=True)
class FeedbackOutput:
    reconstruction: Tensor | None
    memory: Tensor | None
    synthetic: Tensor | None
    auxiliary: Tensor | None
    empty_response: bool = False


class NeuronFeedback(nn.Module):
    def __init__(self, cfg: NeuronFeedbackConfig, width: int) -> None:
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
        with ForwardSchedule.once_per_recurrent_run():
            reconstruction, synthetic, feature_loss = heads.project_response(h, rows)
            memory = heads.compare_memory(memory_input, memory_valid, valid)
        return FeedbackOutput(
            reconstruction=reconstruction.hidden
            if reconstruction is not None
            else None,
            memory=memory.hidden if memory is not None else None,
            synthetic=synthetic.hidden if synthetic is not None else None,
            auxiliary=LayerState.sum_losses(
                feature_loss,
                reconstruction.loss if reconstruction is not None else None,
                memory.loss if memory is not None else None,
                synthetic.loss if synthetic is not None else None,
            ),
            empty_response=(reconstruction is not None or synthetic is not None)
            and not rows.positions.numel(),
        )
