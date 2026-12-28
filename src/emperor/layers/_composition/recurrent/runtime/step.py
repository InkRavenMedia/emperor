from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from typing import TYPE_CHECKING, ClassVar, Generic, TypeVar, cast

from emperor._validation import ConfigurationVisit, RecurrentSlotLayout
from emperor.compression import CompressionConfig
from emperor.layers._composition.recurrent.runtime.runtime_state import (
    RecurrentRuntimeStateGuard,
)
from emperor.layers._composition.recurrent.state import RecurrentState
from emperor.layers._composition.recurrent.validation import (
    HierarchicalReasoningModelRecurrentValidator,
    RecurrentLayerValidator,
    TinyRecursiveModelRecurrentValidator,
)
from emperor.layers._pipeline import LayerProcessingPipeline
from emperor.nn import Module

if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from typing import Protocol

    from torch import Tensor

    from emperor.config import ConfigBase
    from emperor.halting import HaltingStateBase
    from emperor.layers._composition.recurrent.config import RecurrentCompositionConfig
    from emperor.layers._composition.recurrent.runtime.iteration_schedule import (
        RecurrentIterationSchedule,
    )
    from emperor.layers._state import LayerState

    class _BlockDimensions(Protocol):
        input_dim: int | None
        output_dim: int | None


RecurrentStateT = TypeVar("RecurrentStateT", bound=RecurrentState)


class RecurrentStep(Module, Generic[RecurrentStateT], ABC):
    supervision_site = "RECURRENT"
    isolate_caller_state: ClassVar[bool] = False
    VALIDATOR: ClassVar[
        type[RecurrentLayerValidator]
        | type[TinyRecursiveModelRecurrentValidator]
        | type[HierarchicalReasoningModelRecurrentValidator]
    ]

    def __init__(self, cfg: RecurrentCompositionConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.__batch_first, self.__layout_path = self.__resolve_transition_layout(cfg)
        self.pipeline = LayerProcessingPipeline(self.cfg)
        self.stopping_config = cfg.stopping_config
        compression = cfg.resolve_compression_config()
        self.compressor = (
            compression.build(CompressionConfig(input_dim=cfg.output_dim))
            if compression is not None
            else None
        )
        self.requires_sequence_input = self.compressor is not None
        self.diagnostic_observer: Callable[[Tensor, Tensor], None] | None = None
        self.__diagnostic_suppression_depth = 0

    @classmethod
    def __resolve_transition_layout(
        cls, config: RecurrentCompositionConfig
    ) -> tuple[bool | None, str | None]:
        axes: dict[bool, str] = {}
        for field_name, block in config.transition_config_items():
            path = f"{type(config).__name__}.{field_name}"
            declares_layout = False
            for visit in ConfigurationVisit.walk(
                block, path, stop_at=CompressionConfig
            ):
                if not hasattr(visit.config, "batch_first_flag"):
                    continue
                declares_layout = True
                axis = getattr(visit.config, "batch_first_flag", None)
                if isinstance(axis, bool):
                    axes.setdefault(axis, visit.path)
            if config.compression_config is not None and not declares_layout:
                axes.setdefault(True, path)
        cls.VALIDATOR.validate_transition_layout(axes)
        return next(iter(axes.items()), (None, None))

    def has_conditional_transitions(self, schedule: RecurrentIterationSchedule) -> bool:
        can_halt = self.pipeline.halting.model is not None or (
            self.stopping_config is not None and not self.training
        )
        return can_halt and schedule.maximum_tracked_updates > 1

    def validate_input_layout(self, state: LayerState) -> None:
        self.VALIDATOR.validate_enclosing_layout(
            state.hidden, self.__batch_first, self.__layout_path
        )

    def _batch_axis(self, hidden: Tensor) -> int:
        batch_first = self.__batch_first
        if batch_first is None:
            batch_first = RecurrentSlotLayout.current_batch_first()
        return 1 if hidden.ndim == 3 and batch_first is False else 0

    def halted_positions(self, state: RecurrentStateT) -> Tensor | None:
        """Report positions already halted on entry in batch-major order."""
        if state.halting_state is None:
            return None
        mask = state.halting_state.halt_mask
        if (
            mask is not None
            and mask.ndim == 2
            and self._batch_axis(state.output_hidden) == 1
        ):
            return mask.transpose(0, 1)
        return mask

    def _build_transition_model(
        self, block_config: ConfigBase | None, *, role: str = "block_config"
    ) -> Module:
        # A partial type(config)(input_dim=..., output_dim=...) would also
        # supply its non-None defaults as overrides, or omit required fields.
        # Keep template-only bindings and isolate nested settings between roles.
        assert block_config is not None
        resolved = deepcopy(block_config)
        dimensions = cast("_BlockDimensions", resolved)
        dimensions.input_dim = dimensions.output_dim = self.cfg.output_dim
        try:
            if self.compressor is not None:
                resolved = self.compressor.configure_block(resolved)
            model = resolved.build()
            self.VALIDATOR.validate_built_block(model)
        except (TypeError, ValueError) as error:
            raise type(error)(f"{type(self.cfg).__name__}.{role}: {error}") from error
        if getattr(model, "requires_sequence_input", False):
            self.requires_sequence_input = True
        return model

    def _call_transition_block(
        self,
        block: Module,
        state: LayerState,
        *,
        complete_prefix: bool = False,
        role: str = "block_config",
    ) -> LayerState:
        # Blocks may update their input state in place. Keep the original
        # context for validation even in that case.
        source = replace(state)
        try:
            with RecurrentRuntimeStateGuard.preserve_transition_context(source):
                output = (
                    block(state)
                    if self.compressor is None
                    else self.compressor(block, state, complete_prefix=complete_prefix)
                )
            self.VALIDATOR.validate_transition_output(
                output, source.hidden, cast(int, self.cfg.output_dim)
            )
            source.validate_recurrent_context(output)
        except (TypeError, ValueError) as error:
            raise type(error)(f"{type(self.cfg).__name__}.{role}: {error}") from error
        return output

    @abstractmethod
    def forward(
        self,
        recurrent_state: RecurrentStateT,
        tracks_gradients: bool,
        observe_transition: bool = True,
    ) -> RecurrentStateT:
        with self._observe_model(observe_transition):
            output_state = self.compute_output(recurrent_state)
        return self.update_state(
            recurrent_state, output_state, tracks_gradients, observe_transition
        )

    @abstractmethod
    def initialize_recurrent_state(
        self, state: LayerState, include_caller_loss: bool = True
    ) -> RecurrentStateT:
        pass

    @abstractmethod
    def compute_output(
        self,
        recurrent_state: RecurrentStateT,
        target_state: RecurrentStateT | None = None,
    ) -> LayerState:
        pass

    @abstractmethod
    def update_state(
        self,
        recurrent_state: RecurrentStateT,
        output_state: LayerState,
        tracks_gradients: bool,
        observe_transition: bool = True,
    ) -> RecurrentStateT:
        pass

    def fork(self, recurrent_state: RecurrentStateT) -> RecurrentStateT:
        forked_residual_state = self.pipeline.fork_recurrent_residual_state(
            recurrent_state.residual_state
        )
        return recurrent_state.with_forked_residual_state(forked_residual_state)

    def finalize(self, recurrent_state: RecurrentStateT) -> LayerState:
        hidden, loss = self.pipeline.halting.finalize_accumulation(
            recurrent_state.halting_state,
            recurrent_state.output_hidden,
            recurrent_state.branch_loss,
        )
        if (
            self.stopping_config is not None
            and recurrent_state.halting_state is not None
        ):
            hidden = recurrent_state.halting_state.output_hidden
        return replace(recurrent_state.context_state, hidden=hidden, loss=loss)

    def _apply_halting(
        self,
        recurrent_state: RecurrentStateT,
        output_state: LayerState,
        previous_hidden: Tensor,
        update_enabled: bool,
        observe_transition: bool,
    ) -> tuple[HaltingStateBase | None, Tensor]:
        halting_state, output_hidden = self.__maybe_update_halting(
            recurrent_state.halting_state,
            output_state,
            update_enabled,
            recurrent_state.transition_limit == recurrent_state.transition_index + 1,
        )
        if update_enabled and self.stopping_config is not None and not self.training:
            halting_state, output_hidden = self.stopping_config.check_answer(
                halting_state,
                previous_hidden,
                output_state,
                recurrent_state.transition_limit
                == recurrent_state.transition_index + 1,
            )
        if observe_transition:
            aligned_previous_hidden = output_state.align_recurrent_hidden(
                previous_hidden, source_state=recurrent_state.context_state
            )
            if self.diagnostic_observer is not None:
                self.diagnostic_observer(aligned_previous_hidden, output_hidden)
        return halting_state, output_hidden

    def __maybe_update_halting(
        self,
        halting_state: HaltingStateBase | None,
        output: LayerState,
        update_enabled: bool,
        final_step: bool,
    ) -> tuple[HaltingStateBase | None, Tensor]:
        hidden = output.hidden
        model = self.pipeline.halting.model
        if model is None or not update_enabled:
            return halting_state, hidden
        batch_first = self.__batch_first
        if batch_first is None:
            batch_first = RecurrentSlotLayout.current_batch_first()
        halting_state, output_hidden = self.pipeline.halting.update_answer(
            halting_state, output, final_step, batch_first=batch_first is not False
        )
        self.VALIDATOR.validate_halting_output(output_hidden, hidden)
        return halting_state, output_hidden

    def set_diagnostic_observer(
        self, observer: Callable[[Tensor, Tensor], None] | None
    ) -> None:
        self.diagnostic_observer = observer

    @property
    def diagnostic_observation_enabled(self) -> bool:
        return self.__diagnostic_suppression_depth == 0

    @contextmanager
    def _observe_model(self, enabled: bool) -> Generator[None, None, None]:
        if enabled:
            yield
            return
        self.__diagnostic_suppression_depth += 1
        try:
            yield
        finally:
            self.__diagnostic_suppression_depth -= 1
