from __future__ import annotations

import math
from dataclasses import replace
from typing import cast

import torch
from torch import Tensor, nn
from torch.nn.functional import pad

from emperor._validation import ConfigurationVisit, RecurrentSequenceLayout
from emperor.layers._composition.recurrent.runtime.projection import RecurrentProjection
from emperor.layers._composition.recurrent.validation.denoised_blocks import (
    DenoisedBlocksValidator,
)
from emperor.layers._composition.recurrent.variants.denoised_blocks.codec import (
    ThoughtBlockCodec,
)
from emperor.layers._composition.recurrent.variants.denoised_blocks.config import (
    DenoisedBlocksRecurrentConfig,
)
from emperor.layers._composition.recurrent.variants.denoised_blocks.state import (
    DenoisedBlocksLayerState,
    DenoisedBlocksState,
)
from emperor.layers._composition.recurrent.variants.reasoning import ReasoningStep
from emperor.layers._composition.recurrent.variants.standard import (
    StandardRecurrentState,
)
from emperor.layers._state import LayerState


class DenoisedBlocksStep(ReasoningStep):
    """Solve one joint reverse flow, then publish its immutable block and answer."""

    VALIDATOR = DenoisedBlocksValidator

    def __init__(self, cfg: DenoisedBlocksRecurrentConfig) -> None:
        super().__init__(cfg)
        width = cast(int, cfg.output_dim)
        channels = cfg.latent_dim or width
        self.slots = cfg.block_slots
        self.channels = channels
        self.intervals = cfg.intervals_per_block
        # A row processor can require a matrix even though the latent slots
        # have already exchanged information. Preserve native sequence blocks.
        self.pointwise = getattr(
            self.block_model, "requires_sequence_input", None
        ) is False and not any(
            hasattr(visit.config, "batch_first_flag")
            or hasattr(visit.config, "slots_per_expert")
            for visit in ConfigurationVisit.walk(cfg.block_config, "block_config")
        )
        self.scale = 1 / math.sqrt(channels)
        self.codec = ThoughtBlockCodec(
            width,
            channels,
            cfg.codec_encoder_config,
            cfg.codec_decoder_config,
            variational=cfg.variational_codec_flag,
        )
        self.time_projection = RecurrentProjection(
            cfg.time_projection_config, 1, channels
        )
        self.velocity_projection = RecurrentProjection(
            cfg.velocity_config, width, channels
        )
        self.slot_positions = nn.Parameter(
            torch.randn(self.slots, channels) * self.scale
        )
        self.block_positions = nn.Parameter(
            torch.randn(cast(int, cfg.max_steps), channels) * self.scale
        )

    def initialize_recurrent_state(
        self,
        state: LayerState,
        include_caller_loss: bool = True,
    ) -> DenoisedBlocksState:
        config = cast(DenoisedBlocksRecurrentConfig, self.cfg)
        validator = cast(type[DenoisedBlocksValidator], self.VALIDATOR)
        first = state.hidden.movedim(self._batch_axis(state.hidden), 0)
        if first.ndim == 2:
            first = first.unsqueeze(1)
        validator.validate_capacity(config, first.size(0), first.size(1))
        layout = RecurrentSequenceLayout(replace(state, hidden=first))
        padding = layout.token_padding_mask()
        if padding is None:
            padding = torch.zeros(
                first.shape[:2], dtype=torch.bool, device=first.device
            )
        noise = None
        context = state
        if isinstance(state, DenoisedBlocksLayerState):
            noise = state.initial_noise
            context = replace(state, initial_noise=None, committed_blocks=None)
        validator.validate_problem(
            state.hidden,
            padding,
            layout.requires_prefixes(False),
            noise,
            (first.size(0), cast(int, config.max_steps), self.slots, self.channels),
        )
        masked = padding.unsqueeze(-1)
        prompt = self.codec.encode(first.masked_fill(masked, 0)).to(first.dtype)
        return DenoisedBlocksState(
            fixed_input=state.hidden,
            hidden=state.hidden,
            context_state=context,
            transition_index=0,
            loss=state.loss if include_caller_loss else None,
            prompt=prompt.masked_fill(masked, 0),
            padding=padding,
            noise=noise,
        )

    def _attend(
        self, query: Tensor, bank: Tensor, padding: Tensor | None = None
    ) -> Tensor:
        precision = torch.promote_types(query.dtype, torch.float32)
        values = bank.to(precision)
        scores = (query.to(precision) @ values.transpose(-2, -1)) * self.scale
        if padding is not None:
            scores = scores.masked_fill(padding[:, None, :], -torch.inf)
        return (scores.softmax(-1) @ values).to(query.dtype)

    def _process_slots(self, state: LayerState) -> LayerState:
        if not self.pointwise:
            return self._run_block(state)
        rows = state.hidden.flatten(0, 1)
        output = self._run_block(LayerState(rows))
        return replace(
            state, hidden=output.hidden.reshape_as(state.hidden), loss=output.loss
        )

    def evaluate_velocity(
        self,
        state: DenoisedBlocksState,
        block: Tensor,
        noise_fraction: float,
    ) -> tuple[Tensor, Tensor | None]:
        # Only prior commitments and the current block enter the attention bank.
        # All slots observe the same pre-update snapshot, including one another.
        time = self.time_projection(block.new_full((1, 1), noise_fraction))
        query = (
            block
            + self.slot_positions.to(block)
            + self.block_positions[state.transition_index].to(block)
            + time.to(block)
        )
        bank = torch.cat((state.prompt, *state.committed, query), dim=1)
        mask = pad(state.padding, (0, bank.size(1) - state.prompt.size(1)), value=False)
        combined = query + self._attend(query, bank, mask)
        decoded = self.codec.decode(combined)
        axis = self._batch_axis(decoded)
        inputs = LayerState(decoded.movedim(0, axis))
        local = replace(state, hidden=inputs.hidden, context_state=inputs)
        output = self.pipeline.process_recurrent_transition(
            inputs, run_model=self._process_slots, recurrent_state=local
        )
        velocity = self.velocity_projection(output.hidden.movedim(axis, 0))
        return velocity.to(block.dtype), output.loss

    def _answer(
        self, state: DenoisedBlocksState, committed: tuple[Tensor, ...]
    ) -> Tensor:
        history = torch.cat(committed, dim=1)
        codes = self._attend(state.prompt, history)
        original = state.fixed_input
        features = self.codec.decode(codes).to(original.dtype)
        features = features.masked_fill(state.padding.unsqueeze(-1), 0)
        if original.ndim == 2:
            return (original + features[:, 0]).masked_fill(state.padding, 0)
        axis = self._batch_axis(original)
        return (original + features.movedim(0, axis)).masked_fill(
            state.padding.movedim(0, axis).unsqueeze(-1), 0
        )

    def forward(
        self,
        recurrent_state: StandardRecurrentState,
        tracks_gradients: bool,
        observe_transition: bool = True,
    ) -> DenoisedBlocksState:
        state = cast(DenoisedBlocksState, recurrent_state)
        if state.noise is None:
            shape = self.slot_positions.to(state.prompt).expand(
                state.prompt.size(0), -1, -1
            )
            block = torch.randn_like(shape)
        else:
            block = state.noise[:, state.transition_index]
        loss = state.loss
        with self._observe_model(observe_transition):
            for interval in range(self.intervals, 0, -1):
                velocity, cost = self.evaluate_velocity(
                    state, block, interval / self.intervals
                )
                block = block - velocity / self.intervals
                cast(type[DenoisedBlocksValidator], self.VALIDATOR).validate_field(
                    block
                )
                if cost is not None:
                    loss = LayerState.sum_losses(
                        loss, LayerState.reduce_auxiliary_loss(cost)
                    )
            block = block.masked_fill(state.padding.all(1)[:, None, None], 0)
            committed = (*state.committed, block)
            answer = self._answer(state, committed)
        public = replace(
            state.context_state, hidden=answer, loss=loss, halting_state=None
        )
        updated = super().update_state(
            state, public, tracks_gradients, observe_transition
        )
        return replace(cast(DenoisedBlocksState, updated), committed=committed)

    def finalize(self, recurrent_state: StandardRecurrentState) -> LayerState:
        output = super().finalize(recurrent_state)
        if isinstance(output, DenoisedBlocksLayerState):
            state = cast(DenoisedBlocksState, recurrent_state)
            output.committed_blocks = torch.stack(state.committed, dim=1)
        return output
