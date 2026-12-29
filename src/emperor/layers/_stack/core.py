from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from typing import TYPE_CHECKING, cast, overload

from torch.nn import Module, Sequential

from emperor.compression import Compression
from emperor.layers._config import LayerStackConfig
from emperor.layers._layer import Layer
from emperor.layers._options import LastLayerBiasOptions
from emperor.layers._stack.builder import LayerStackBuilder
from emperor.layers._stack.shared_controllers import LayerStackSharedControllers
from emperor.layers._stack.topology import LayerStackTopology
from emperor.layers._stack.validation import LayerStackValidator
from emperor.layers._support import LayerModuleBase

if TYPE_CHECKING:
    from emperor.layers._config import LayerConfig
    from emperor.layers._state import LayerState
    from emperor.transformer.sequence_expansion import (
        SequenceExpansion,
        SequenceExpansionConfig,
    )


class LayerStack(LayerModuleBase):
    supervision_site = "STACK"
    VALIDATOR = LayerStackValidator

    _supports_rectangular_gate = False

    def __init__(
        self,
        cfg: LayerStackConfig,
        overrides: LayerStackConfig | None = None,
    ) -> None:
        self.VALIDATOR.validate_stack_config_type(cfg)
        super().__init__()
        self.cfg = self._override_config(cfg, overrides)
        self.VALIDATOR.validate(self)
        self.input_dim = cast(int, self.cfg.input_dim)
        processing = self.cfg.processing_config()
        self.hidden_dim = cast(int, processing.hidden_dim)
        self.output_dim = cast(int, self.cfg.output_dim)
        self.num_layers = cast(int, self.cfg.num_layers)
        self.apply_output_postprocessing_flag = cast(
            bool, self.cfg.apply_output_postprocessing_flag
        )
        self.last_layer_bias_option = cast(
            LastLayerBiasOptions, self.cfg.last_layer_bias_option
        )

        self.compressor = self._build_compressor(
            self.cfg.compression_config, self.input_dim
        )
        expansion: SequenceExpansionConfig | None = getattr(
            processing.layer_config, "sequence_expansion_config", None
        )
        self.sequence_expansion: SequenceExpansion | None = None
        if expansion is not None and expansion.policy is not None:
            assert processing.layer_config is not None
            if expansion.policy.before_layer:
                self.sequence_expansion = cast(
                    "SequenceExpansion",
                    replace(expansion, embedding_dim=self.input_dim).build(),
                )
            processing = replace(
                processing,
                layer_config=replace(
                    processing.layer_config, sequence_expansion_config=None
                ),
            )
        self.__initialize_delegates(processing)
        self.layers = self.__build_layer_stack()
        if self.sequence_expansion is not None:
            Compression.bind_expanding_sequence(self)

    @classmethod
    def resolved_layer_configs(cls, cfg: LayerStackConfig) -> Iterator[LayerConfig]:
        processing = cfg.processing_config()
        builder = LayerStackBuilder(
            processing, supports_rectangular_gate=cls._supports_rectangular_gate
        )
        dimensions = builder.topology.resolve()
        for index, (inputs, outputs) in enumerate(dimensions):
            yield builder.resolve_layer_config(
                inputs,
                outputs,
                is_last_layer=index == len(dimensions) - 1,
                gate_selected=index in builder.gated_indices,
            )

    def __initialize_delegates(self, processing: LayerStackConfig) -> None:
        if self.compressor is not None:
            processing = cast(
                LayerStackConfig, self.compressor.configure_block(processing)
            )

        self.layer_dimension_resolver = LayerStackTopology(processing)
        self.shared_controllers = LayerStackSharedControllers(processing)
        self.stack_layer_builder = LayerStackBuilder(
            processing,
            supports_rectangular_gate=self._supports_rectangular_gate,
        )

    def __iter__(self) -> Iterator[Module]:
        return iter(self.layers)

    @overload
    def __getitem__(self, index: int) -> Layer: ...

    @overload
    def __getitem__(self, index: slice) -> Sequential: ...

    def __getitem__(self, index: int | slice) -> Module:
        return self.layers[index]

    def __len__(self) -> int:
        return len(self.layers)

    def __build_layer_stack(self) -> Sequential:
        dimensions = self._layer_dimensions()
        stack_layers = self.stack_layer_builder.build_layer_stack(dimensions)
        self.requires_sequence_input |= any(
            layer.requires_sequence_input for layer in stack_layers
        )
        self.shared_controllers.bind(stack_layers)

        self._initialize_parameters(*stack_layers)
        return Sequential(*stack_layers)

    def _layer_dimensions(self) -> tuple[tuple[int, int], ...]:
        return self.layer_dimension_resolver.resolve()

    def forward(
        self, state: LayerState, *, outer_compressor: Compression | None = None
    ) -> LayerState:
        with state.scoped_residual_state(None):
            if self.sequence_expansion is not None:
                compressors = tuple(
                    c for c in (outer_compressor, self.compressor) if c is not None
                )
                connection = self[0].pipeline.residual.connection
                if connection is not None:
                    state.residual_state = connection.new_state(state.hidden)
                for event, layer in enumerate(self.layers, 1):
                    self.sequence_expansion.grow(state, event)
                    state = (
                        layer(state, compressors=compressors)
                        if compressors
                        else layer(state)
                    )
                return state
            if self.compressor is not None:
                return self._run_compressed_block(self.compressor, self.layers, state)
            return self.layers(state)
