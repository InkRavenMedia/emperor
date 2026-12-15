from dataclasses import replace

from torch import Tensor, nn

from emperor._validation import RecurrentSlotLayout
from emperor.layers import LayerState
from emperor.linears import LinearLayerConfig

from .config import IndependentFeedbackConfig, SharedFeedbackConfig
from .rows import FeedbackRows


class FeedbackProjection(nn.Module):
    def __init__(self, config: LinearLayerConfig, width: int):
        super().__init__()
        augmentation = getattr(config, "adaptive_augmentation_config", None)
        grouping = getattr(augmentation, "grouping_config", None)
        self.sequence_length = None
        self.sequence_first = False
        if augmentation is not None and grouping is not None:
            self.sequence_length = grouping.sequence_length
            self.sequence_first = grouping.input_order.name == "SEQUENCE_FIRST"
            config = replace(
                config,
                adaptive_augmentation_config=replace(
                    augmentation, grouping_config=grouping.for_recurrent_slots()
                ),
            )
        self.layer = config.build(LinearLayerConfig(input_dim=width, output_dim=width))

    def forward(self, hidden: Tensor, rows: FeedbackRows) -> LayerState:
        inputs = hidden.flatten(0, 1)
        output = inputs.new_zeros(inputs.shape)
        if self.sequence_length is not None:
            loss = self.__project_sequences(inputs, rows, output)
        else:
            loss = self.__project_rows(inputs, rows.positions, output)
        return LayerState(output.reshape_as(hidden), loss)

    def __project_rows(
        self, inputs: Tensor, positions: Tensor, output: Tensor
    ) -> Tensor | None:
        selected = inputs.index_select(0, positions)
        state = LayerState.run_tensor_module(self.layer, selected)
        output.index_copy_(0, positions, state.hidden)
        return state.loss

    def __project_sequences(
        self, inputs: Tensor, rows: FeedbackRows, output: Tensor
    ) -> Tensor | None:
        if self.sequence_length != rows.valid.size(1):
            raise ValueError("Feedback sequence_length must match the routed sequence.")
        loss = None
        for length, positions in rows.by_length:
            if self.sequence_first:
                positions = positions.T
            with RecurrentSlotLayout.bind(length, batch_first=not self.sequence_first):
                current = self.__project_rows(inputs, positions.flatten(), output)
            loss = LayerState.sum_losses(loss, current)
        return loss


class FeedbackProjections(nn.Module):
    def __init__(
        self, config: IndependentFeedbackConfig | SharedFeedbackConfig, width: int
    ):
        super().__init__()
        heads = config.readouts()
        self.trunk = (
            FeedbackProjection(config.trunk, width)
            if config.trunk is not None
            else None
        )
        self.reconstruction = FeedbackProjection(heads.reconstruction, width)
        self.memory = (
            FeedbackProjection(heads.memory, width)
            if heads.memory is not None
            else None
        )
        self.synthetic = (
            FeedbackProjection(heads.synthetic, width)
            if heads.synthetic is not None
            else None
        )

    def features(self, hidden: Tensor, rows: FeedbackRows) -> LayerState:
        if self.trunk is None:
            return LayerState(hidden)
        return self.trunk(hidden, rows)

    def compare_memory(
        self, memory_input: Tensor | None, memory_valid: Tensor | None
    ) -> LayerState | None:
        if self.memory is None or memory_input is None or memory_valid is None:
            return None
        rows = FeedbackRows(memory_valid)
        if not rows.positions.numel():
            return None
        memory = self.features(memory_input.detach(), rows)
        result = self.memory(memory.hidden, rows)
        return LayerState(
            result.hidden, LayerState.sum_losses(memory.loss, result.loss)
        )
