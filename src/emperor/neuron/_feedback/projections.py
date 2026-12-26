from dataclasses import replace

import torch
from torch import Tensor, nn

from emperor._validation import RecurrentSlotLayout
from emperor.layers import LayerState
from emperor.linears import LinearLayerConfig

from .config import IndependentFeedbackConfig, SharedFeedbackConfig
from .rows import FeedbackRows


class FeedbackProjection(nn.Module):
    def __init__(self, config: LinearLayerConfig, width: int) -> None:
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
        if self.sequence_length is not None:
            output = inputs.new_zeros(inputs.shape)
            loss = self.__project_sequences(inputs, rows, output)
        else:
            dense = (
                inputs.layout == torch.strided
                and 0 < rows.positions.numel() == rows.valid.numel() == inputs.size(0)
                and rows.positions.device == inputs.device
            )
            buffer = None if dense else inputs.new_zeros(inputs.shape)
            output, loss = self.__project_rows(inputs, rows.positions, buffer)
        return LayerState(output.reshape_as(hidden), loss)

    def __project_rows(
        self, inputs: Tensor, positions: Tensor, output: Tensor | None
    ) -> tuple[Tensor, Tensor | None]:
        # Keep the input gather even on dense rows so repeated uses of a
        # shared trunk retain their backward order.
        selected = inputs.index_select(0, positions)
        state = LayerState.run_tensor_module(self.layer, selected)
        result = state.hidden
        if (
            output is None
            and torch.is_tensor(result)
            and result.layout == torch.strided
            and result.shape == inputs.shape
            and result.dtype == inputs.dtype
            and result.device == inputs.device
        ):
            # An ordered gather owns the output and preserves the contiguous
            # gradient the child receives even from a strided upstream seed.
            return result.index_select(0, positions), state.loss
        if output is None:
            # Let the same scatter validate an incompatible dense result.
            output = inputs.new_zeros(inputs.shape)
        output.index_copy_(0, positions, result)
        return output, state.loss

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
                _, current = self.__project_rows(inputs, positions.flatten(), output)
            loss = LayerState.sum_losses(loss, current)
        return loss


class FeedbackProjections(nn.Module):
    def __init__(
        self, config: IndependentFeedbackConfig | SharedFeedbackConfig, width: int
    ) -> None:
        super().__init__()
        heads = config.readouts()
        self.trunk = self.__build_projection(config.trunk, width)
        self.reconstruction = self.__build_projection(heads.reconstruction, width)
        self.memory = self.__build_projection(heads.memory, width)
        self.synthetic = self.__build_projection(heads.synthetic, width)

    @staticmethod
    def __build_projection(
        config: LinearLayerConfig | None, width: int
    ) -> FeedbackProjection | None:
        return FeedbackProjection(config, width) if config is not None else None

    def project_response(
        self, hidden: Tensor, rows: FeedbackRows
    ) -> tuple[LayerState | None, LayerState | None, Tensor | None]:
        if self.reconstruction is None and self.synthetic is None:
            return None, None, None
        if not rows.positions.numel():
            empty = LayerState(hidden.masked_fill(~rows.valid[..., None], 0))
            return (
                empty if self.reconstruction is not None else None,
                empty if self.synthetic is not None else None,
                None,
            )
        features = self.__features(hidden, rows)
        reconstruction = (
            self.reconstruction(features.hidden, rows)
            if self.reconstruction is not None
            else None
        )
        synthetic = (
            self.synthetic(features.hidden, rows)
            if self.synthetic is not None
            else None
        )
        return reconstruction, synthetic, features.loss

    def __features(self, hidden: Tensor, rows: FeedbackRows) -> LayerState:
        if self.trunk is None:
            return LayerState(hidden)
        return self.trunk(hidden, rows)

    def compare_memory(
        self, memory_input: Tensor | None, memory_valid: Tensor | None, valid: Tensor
    ) -> LayerState | None:
        if self.memory is None or memory_input is None or memory_valid is None:
            return None
        rows = FeedbackRows(memory_valid & valid)
        if not rows.positions.numel():
            return None
        memory = self.__features(memory_input.detach(), rows)
        result = self.memory(memory.hidden, rows)
        return LayerState(
            result.hidden, LayerState.sum_losses(memory.loss, result.loss)
        )
