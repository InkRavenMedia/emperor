from __future__ import annotations

from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, cast

from torch import Tensor

from emperor._validation import DistributedForward
from emperor.compression import Compression, CompressionAxisOptions
from emperor.layers._composition.recurrent.config import RecurrentCompositionConfig
from emperor.layers._composition.recurrent.runtime.runtime_state import (
    RecurrentRuntimeStateGuard,
)
from emperor.layers._config import LayerConfig
from emperor.layers._layer.validation import LayerValidator
from emperor.layers._pipeline import LayerProcessingPipeline
from emperor.layers._state import (
    LayerState,
    _MaskedInputLayerState,
)
from emperor.layers._support import LayerModuleBase

if TYPE_CHECKING:
    from collections.abc import Callable

    from emperor.halting import HaltingInterface, HaltingStateBase
    from emperor.layers._composition.gate import GateCompositionAbstract
    from emperor.layers._composition.gate.config import GateCompositionConfig
    from emperor.memory import MemoryInterface
    from emperor.nn import Module


class _CompressedLayerModel(LayerModuleBase):
    """Call-local adapter for nested compressors. Only the leaf runs the model."""

    def __init__(
        self,
        compressor: Compression,
        block: Callable[[LayerState], LayerState],
        owner: Module,
    ) -> None:
        super().__init__()
        self.compressor = compressor
        self.block = block
        self.owner = owner

    def forward(self, state: LayerState) -> LayerState:
        return self.compressor(self.block, state)


class Layer(LayerModuleBase):
    supervision_site = "LAYER"
    VALIDATOR = LayerValidator

    def __init__(
        self,
        cfg: LayerConfig,
        overrides: LayerConfig | None = None,
    ):
        super().__init__()
        if overrides is not None:
            self.VALIDATOR.GATE_VALIDATOR.validate_layer_overrides(cfg, overrides)
        resolved = self._override_config(cfg, overrides)
        self.cfg: LayerConfig = resolved.resolved_for_gate(resolved.gate_config)
        self.VALIDATOR.validate(self)
        self.input_dim: int = self.cfg.input_dim
        self.output_dim: int = self.cfg.output_dim
        self.layer_model_config = self.cfg.layer_model_config
        self.compressor = self._build_compressor(
            self.cfg.compression_config, self.input_dim
        )

        self.pipeline = LayerProcessingPipeline(self.cfg)
        self.model = self.__build_model()

    def __build_model(self) -> Module:
        config = self.layer_model_config
        input_dim, output_dim = self.input_dim, self.output_dim
        if self.compressor is not None:
            assert config is not None
            config = self.compressor.configure_block(config)
            if self.compressor.axis is CompressionAxisOptions.FEATURE:
                input_dim = output_dim = self.compressor.max_slots
        model = self._build_from_config(
            config,
            input_dim=input_dim,
            output_dim=output_dim,
        )
        self.VALIDATOR.validate_layer_model(model)
        return cast("Module", model)

    @staticmethod
    def run_model_from_hidden(
        model: Module,
        hidden: Tensor,
        *,
        input_mask: Tensor | None = None,
    ) -> LayerState:
        if input_mask is None:
            return model(LayerState(hidden=hidden))

        input_state = _MaskedInputLayerState.from_input(hidden, input_mask)
        return model(input_state)

    @classmethod
    def run_model_on_sequence_rows(cls, model: Module, hidden: Tensor) -> LayerState:
        cls.VALIDATOR.validate_sequence_input(hidden)
        sequence_shape = hidden.shape[:-1]
        input_rows = hidden.reshape(-1, hidden.size(-1))
        row_state = cls.run_model_from_hidden(model, input_rows)
        cls.VALIDATOR.validate_sequence_row_output(row_state, input_rows)
        output_shape = (*sequence_shape, row_state.hidden.size(-1))
        return LayerState(
            hidden=row_state.hidden.reshape(output_shape),
            loss=row_state.loss,
        )

    def forward(
        self,
        state: LayerState,
        *,
        compressors: tuple[Compression, ...] = (),
    ) -> LayerState:
        if compressors:
            block = self._handle_model_processing
            chain = (
                (*compressors, self.compressor)
                if self.compressor is not None
                else compressors
            )
            for compressor in reversed(chain[1:]):
                block = _CompressedLayerModel(compressor, block, self.model)
            return self.pipeline.process_normal_layer(
                state, run_model=partial(self._run_compressed_block, chain[0], block)
            )
        if self.pipeline.halting.model is not None and state.halting_state is not None:
            DistributedForward.check_conditional(self)
        if self.pipeline.halting.should_skip(state):
            return state
        if isinstance(self.layer_model_config, RecurrentCompositionConfig):
            pending = replace(state)
            if (
                self.pipeline.residual.connection is not None
                and state.residual_state is not None
            ):
                pending.residual_state = state.residual_state.fork()
            with RecurrentRuntimeStateGuard().rollback_handoff_on_failure(self):
                result = self.__process(pending)
                state.commit_recurrent_output(result)
                state.halting_state = result.halting_state
                state.residual_state = result.residual_state
            return state
        return self.__process(state)

    def __process(self, state: LayerState) -> LayerState:
        state = self._handle_layer_input(state)
        state = self._handle_layer_processing(state)
        return self._handle_layer_output(state)

    def _handle_layer_input(self, state: LayerState) -> LayerState:
        return state

    def _handle_layer_processing(self, state: LayerState) -> LayerState:
        run_model = self._handle_model_processing
        if self.compressor is not None:
            run_model = partial(self._run_compressed_block, self.compressor, run_model)
        return self.pipeline.process_normal_layer(
            state, run_model=run_model, halting_already_checked=True
        )

    def compressed_block_module(
        self, block: Callable[[LayerState], LayerState]
    ) -> Module:
        return self.model if block == self._handle_model_processing else self

    def _handle_model_processing(
        self,
        state: LayerState,
    ) -> LayerState:
        model_input = self.__prepare_model_input(state)
        if isinstance(self.layer_model_config, RecurrentCompositionConfig):
            state.hidden = model_input
            with state.scoped_residual_state(None):
                return self.model(state)
        state.hidden = self.model(model_input)
        auxiliary_loss = LayerState.raw_module_loss(self.model)
        if auxiliary_loss is None:
            return state

        accumulated_loss = state.loss
        reduced_loss = self._reduce_auxiliary_loss(auxiliary_loss)
        state.loss = self._accumulate_auxiliary_loss(accumulated_loss, reduced_loss)
        return state

    def __prepare_model_input(self, state: LayerState) -> Tensor:
        model_input = state.hidden
        if isinstance(state, _MaskedInputLayerState):
            self.VALIDATOR.validate_input_mask(model_input, state.input_mask)
            model_input = model_input.masked_fill(~state.input_mask, 0)
        return model_input

    def _handle_layer_output(self, state: LayerState) -> LayerState:
        return state

    def _bind_shared_gate(self, config: GateCompositionConfig, model: Module) -> None:
        self.pipeline.postprocessing.bind_shared_gate(
            config, cast("GateCompositionAbstract", model)
        )

    def _bind_shared_halting(
        self,
        model: HaltingInterface[HaltingStateBase],
    ) -> None:
        self.pipeline.halting.bind_shared(model)

    def _bind_shared_memory(self, model: MemoryInterface) -> None:
        self.pipeline.memory.bind_shared(model)

    def _mark_as_last_layer(self) -> None:
        self.pipeline.halting.mark_as_terminal_layer()
