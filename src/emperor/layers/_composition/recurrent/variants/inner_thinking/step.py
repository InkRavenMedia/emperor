from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, ClassVar

from emperor._validation import (
    DistributedForward,
    RecurrentSequenceLayout,
    RecurrentSlotLayout,
)
from emperor.layers._composition.recurrent.validation import (
    InnerThinkingRecurrentValidator,
)
from emperor.layers._composition.recurrent.variants.inner_thinking.state import (
    InnerThinkingTokenSelection,
)
from emperor.layers._composition.recurrent.variants.standard.step import (
    StandardRecurrentStep,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from torch import Tensor, nn

    from emperor.layers._composition.recurrent.config import (
        InnerThinkingRecurrentConfig,
    )
    from emperor.layers._composition.recurrent.variants.standard.state import (
        StandardRecurrentState,
    )
    from emperor.layers._state import LayerState
    from emperor.sampler import TokenSamplingResult


class InnerThinkingRecurrentStep(StandardRecurrentStep):
    VALIDATOR: ClassVar[type[InnerThinkingRecurrentValidator]] = (
        InnerThinkingRecurrentValidator
    )

    def __init__(
        self,
        cfg: InnerThinkingRecurrentConfig,
        get_module: Callable[[str], nn.Module],
        get_parameter: Callable[[str], nn.Parameter],
    ) -> None:
        super().__init__(cfg)
        self.__get_module = get_module
        self.__get_parameter = get_parameter
        self.thinking_step_scale = (
            1.0 if cfg.thinking_step_scale is None else float(cfg.thinking_step_scale)
        )

    def compute_output(
        self,
        recurrent_state: StandardRecurrentState,
        target_state: StandardRecurrentState | None = None,
    ) -> LayerState:
        transition_input = self._maybe_reinject_original_input(recurrent_state)
        transition_state = recurrent_state.layer_state_for_transition(transition_input)
        return self.pipeline.process_recurrent_transition(
            transition_state,
            run_model=partial(
                self.__run_thinking_block, recurrent_state=recurrent_state
            ),
            recurrent_state=recurrent_state,
            target_state=target_state,
        )

    def __run_thinking_block(
        self, state: LayerState, recurrent_state: StandardRecurrentState
    ) -> LayerState:
        block_input = state.hidden
        self.VALIDATOR.validate_block_layout(self.block_model, block_input)
        causal = self.__requires_prefix_selection(state, block_input)
        if self.requires_sequence_input and recurrent_state.transition_index > 0:
            DistributedForward.check_modules(
                self.__prefix_modules(recurrent_state.transition_index)
            )
        if recurrent_state.transition_index == 0:
            output_state = self.__run_initial_thinking_transition(state)
        elif causal:
            layout = RecurrentSequenceLayout(state)
            output_state = layout.run_prefixes(
                partial(self.__select_prefix, recurrent_state)
            )
        else:
            output_state = self.__run_selected_thinking_transition(
                state, recurrent_state
            )
        self.VALIDATOR.validate_transition_output(
            output_state, block_input, self.cfg.output_dim
        )
        return output_state

    def __prefix_modules(self, transition_index: int) -> Iterator[nn.Module]:
        yield from self.__get_module(f"samplers.{transition_index - 1}").modules()
        yield from self.block_model.modules()
        if self.compressor is not None:
            yield from self.compressor.modules()

    def __requires_prefix_selection(
        self, state: LayerState, block_input: Tensor
    ) -> bool:
        if not self.requires_sequence_input:
            return False
        batch_first, implicit_causal = RecurrentSequenceLayout.block_layout(
            self.block_model, block_input
        )
        self.VALIDATOR.validate_prefix_layout(block_input, batch_first)
        return RecurrentSequenceLayout(state).requires_prefixes(implicit_causal)

    def __run_initial_thinking_transition(self, state: LayerState) -> LayerState:
        output_state = self._run_block(state)
        step_weight = self.__thinking_step_weight(0, output_state)
        weighted_hidden = output_state.hidden * step_weight
        return replace(output_state, hidden=weighted_hidden)

    def __thinking_step_weight(
        self, transition_index: int, output_state: LayerState
    ) -> Tensor:
        return self.__get_parameter("thinking_step_weights")[transition_index].to(
            output_state.hidden
        )

    def __select_prefix(
        self, recurrent_state: StandardRecurrentState, prefix: LayerState
    ) -> LayerState:
        prefix_length = prefix.hidden.size(-2)
        prior = replace(
            recurrent_state, hidden=recurrent_state.hidden[..., :prefix_length, :]
        )
        return self.__run_selected_thinking_transition(
            prefix, prior, complete_prefix=True
        )

    def __run_selected_thinking_transition(
        self,
        state: LayerState,
        recurrent_state: StandardRecurrentState,
        *,
        complete_prefix: bool = False,
    ) -> LayerState:
        transition_index = recurrent_state.transition_index
        token_sample = self.__sample_thinking_tokens(state, transition_index)
        selection = InnerThinkingTokenSelection(
            token_sample.indices, token_sample.valid, token_sample.sequence_length
        )
        selected_context, output_state = self.__run_block_on_selected_tokens(
            state, selection, complete_prefix=complete_prefix
        )
        selected_token_weights = token_sample.weights.unsqueeze(-1)
        step_weight = self.__thinking_step_weight(transition_index, output_state)
        selected_update = self.__compute_selected_token_update(
            selected_context, output_state, selected_token_weights, step_weight
        )
        updated_hidden = selection.scatter_update(
            recurrent_state.hidden, selected_update
        )
        generated_state = self.__weight_generated_tokens(output_state, step_weight)
        return state.merge_recurrent_tokens(generated_state, updated_hidden)

    def __sample_thinking_tokens(
        self, state: LayerState, transition_index: int
    ) -> TokenSamplingResult:
        sampler = self.__get_module(f"samplers.{transition_index - 1}")
        if self.requires_sequence_input:
            padding = RecurrentSequenceLayout(state).token_padding_mask()
            return sampler(state.hidden, padding, allow_empty=True)
        padding_mask = getattr(state, "target_key_padding_mask", None)
        if padding_mask is None:
            padding_mask = getattr(state, "key_padding_mask", None)
        return sampler(state.hidden, padding_mask)

    def __run_block_on_selected_tokens(
        self,
        state: LayerState,
        selection: InnerThinkingTokenSelection,
        *,
        complete_prefix: bool,
    ) -> tuple[LayerState, LayerState]:
        attention_heads = self.__attention_heads(state)
        sampled_state = selection.select_state(state, attention_heads=attention_heads)
        if self.requires_sequence_input:
            selection.apply_compression_masks(state, sampled_state)
        selected_state = state.select_recurrent_tokens(sampled_state)
        selected_context = replace(selected_state)
        positions = selection.indices
        original = RecurrentSlotLayout.current_positions()
        if original is not None:
            positions = original.gather(-1, positions)
        layout = (
            RecurrentSlotLayout.bind(
                positions.size(-1), batch_first=True, position_ids=positions
            )
            if self.requires_sequence_input
            else nullcontext()
        )
        with layout:
            output_state = self._run_block(
                selected_state, complete_prefix=complete_prefix
            )
        return selected_context, output_state

    def __attention_heads(self, state: LayerState) -> int:
        if not any(
            getattr(state, name, None) is not None
            for name in (
                "attention_mask",
                "target_attention_mask",
                "cross_attention_mask",
            )
        ):
            return 1
        head_counts = {
            module.num_heads
            for module in RecurrentSequenceLayout.layout_modules(self.block_model)
            if hasattr(module, "num_heads")
        }
        self.VALIDATOR.validate_attention_heads(head_counts)
        return next(iter(head_counts), 1)

    def __compute_selected_token_update(
        self,
        selected_context: LayerState,
        output_state: LayerState,
        selected_token_weights: Tensor,
        step_weight: Tensor,
    ) -> Tensor:
        aligned_hidden = selected_context.align_recurrent_hidden(
            output_state.hidden, source_state=output_state
        )
        return (
            aligned_hidden
            * selected_token_weights
            * step_weight
            * self.thinking_step_scale
        )

    def __weight_generated_tokens(
        self, output_state: LayerState, step_weight: Tensor
    ) -> LayerState:
        generated_hidden = output_state.hidden * step_weight * self.thinking_step_scale
        return replace(output_state, hidden=generated_hidden)
