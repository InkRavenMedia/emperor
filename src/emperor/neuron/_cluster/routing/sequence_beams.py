from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import torch
from torch import Tensor
from torch.amp.autocast_mode import is_autocast_available

from emperor.layers import LayerState
from emperor.neuron._cluster.routing.beam import BeamSelection
from emperor.neuron._cluster.routing.sequence_halting import SequenceHalting

if TYPE_CHECKING:
    from emperor.neuron._cluster.routing.sequence_tokens import SequenceTokens
    from emperor.neuron._cluster.routing.sequence_visits import (
        SequenceBranches,
        SequenceVisits,
    )
    from emperor.transformer import TransformerEncoderLayerState


@dataclass
class SequenceBeams:
    tokens: SequenceTokens
    raw: SequenceTokens
    coordinates: Tensor
    probabilities: Tensor
    active: Tensor
    escaped: Tensor

    @classmethod
    def route(
        cls,
        visits: SequenceVisits,
        state: TransformerEncoderLayerState,
    ) -> TransformerEncoderLayerState:
        batch = state.hidden.size(0)
        if batch == 0:
            return state
        width = visits.owner.beam_width
        tokens, probabilities, coordinates, loss = visits.enter(state)
        beams = cls.__initial(tokens, probabilities, coordinates)
        history: list[SequenceTokens] = [tokens] if visits.history_enabled else []
        halting = SequenceHalting(visits.owner.halting_model)

        hop = 0
        while True:
            branches = visits.process(beams.tokens, coordinates, beams.active, history)
            loss = LayerState.sum_losses(loss, branches.loss)
            if hop == 0:
                selection = BeamSelection.from_entry(probabilities, width)
            else:
                selection = BeamSelection.from_paths(
                    beams.probabilities, probabilities, beams.active, batch, width
                )
            beams = beams.__advance(
                branches, coordinates, selection, halting, hop == visits.owner.max_steps
            )
            # Release speculative outputs before merging or visiting again.
            del branches
            if hop == visits.owner.max_steps or not beams.active.any():
                break
            if visits.history_enabled:
                history = [
                    item.value_rows(selection.parent_rows) for item in history
                ] + [beams.raw]
            hop += 1
            routes = visits.depart(
                beams.tokens, beams.coordinates, beams.active, beams.escaped, loss
            )
            loss = routes.loss
            if routes.probabilities is None or routes.coordinates is None:
                break
            probabilities, coordinates = routes.probabilities, routes.coordinates
            beams.active = routes.called_mask

        tokens, ponder = halting.finish(
            beams.tokens, beams.raw, beams.escaped, beams.probabilities
        )
        loss = visits.context.add_routing_loss(LayerState.sum_losses(loss, ponder))
        return replace(beams.__merge(tokens, batch, width).state(), loss=loss)

    @classmethod
    def __initial(
        cls, tokens: SequenceTokens, probabilities: Tensor, coordinates: Tensor
    ) -> SequenceBeams:
        batch = tokens.hidden.size(0)
        active = torch.ones(batch, device=tokens.hidden.device, dtype=torch.bool)
        return cls(
            tokens,
            tokens,
            coordinates.new_zeros((batch, 3)),
            probabilities.new_ones(batch),
            active,
            torch.zeros_like(active),
        )

    def __advance(
        self,
        branches: SequenceBranches,
        coordinates: Tensor,
        selection: BeamSelection,
        halting: SequenceHalting,
        final_step: bool,
    ) -> SequenceBeams:
        parents = selection.parent_rows
        retained = selection.usable_mask
        expanded = selection.expansion_mask
        selected_valid = expanded & branches.valid[parents, selection.branch_indices]
        raw = self.__gather_tokens(branches, selection, coordinates.size(1))
        halting.gather_rows(parents, retained)
        tokens = halting.update(raw, selected_valid, final_step=final_step)
        escaped = retained & torch.where(
            expanded, ~selected_valid, self.escaped[parents]
        )
        active = selected_valid & ~halting.halt_mask(tokens)
        positions = torch.where(
            expanded.unsqueeze(1),
            coordinates[parents, selection.branch_indices],
            self.coordinates[parents],
        )
        return SequenceBeams(
            tokens, raw, positions, selection.path_probabilities, active, escaped
        )

    def __gather_tokens(
        self, branches: SequenceBranches, selection: BeamSelection, branch_count: int
    ) -> SequenceTokens:
        parents = selection.parent_rows
        length = branches.output_length(self.tokens)
        tokens = self.tokens.rows(parents).pad_to(length)
        expanded = selection.expansion_mask
        if self.raw is not self.tokens:
            raw = self.raw.value_rows(parents).pad_to(length)
            tokens = tokens.select_output(expanded, raw)
        # Parent gathering owns fresh storage. Each retained expansion writes
        # a distinct slot, even when several paths visit the same receiver.
        hidden, padding = tokens.hidden, tokens.padding
        selected_slots = expanded.nonzero(as_tuple=True)[0]
        branch_to_slot = parents.new_full(
            (self.tokens.hidden.size(0) * branch_count,), -1
        )
        branch_to_slot[
            parents[selected_slots] * branch_count
            + selection.branch_indices[selected_slots]
        ] = selected_slots
        for branch in branches.outputs:
            destinations = branch_to_slot[branch.rows * branch_count + branch.slots]
            keep = (destinations >= 0).nonzero(as_tuple=True)[0]
            slots = destinations.index_select(0, keep)
            output = branch.tokens.value_rows(keep).pad_to(length)
            dtype = torch.promote_types(hidden.dtype, output.hidden.dtype)
            hidden = hidden.to(dtype)
            values = output.hidden.to(dtype)
            # Only the functional write runs the native autocast dtype check.
            device = hidden.device.type
            if (
                dtype in (torch.float16, torch.bfloat16)
                and is_autocast_available(device)
                and torch.is_autocast_enabled(device)
                and torch.get_autocast_dtype(device) != dtype
            ):
                hidden = hidden.index_copy(0, slots, values)
            else:
                hidden.index_copy_(0, slots, values)
            padding.index_copy_(0, slots, output.padding)
        return replace(tokens, hidden=hidden, padding=padding)

    def __merge(self, tokens: SequenceTokens, batch: int, width: int) -> SequenceTokens:
        weights = self.probabilities.reshape(batch, width)
        hidden = tokens.hidden.reshape(batch, width, *tokens.hidden.shape[1:])
        weighted = hidden * weights[..., None, None]
        hidden = weighted.masked_fill_((weights == 0)[..., None, None], 0).sum(dim=1)
        padding = tokens.padding.reshape(batch, width, tokens.padding.size(1))
        padding = (padding | (weights == 0).unsqueeze(-1)).all(dim=1)
        first_slots = torch.arange(batch, device=hidden.device) * width
        return tokens.with_row_masks(first_slots, hidden=hidden, padding=padding)
