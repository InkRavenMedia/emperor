from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, cast, overload

from torch.nn import Module, Sequential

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


class LayerStack(LayerModuleBase):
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
        self.__initialize_delegates(processing)
        self.layers = self.__build_layer_stack()

    @classmethod
    def resolved_layer_configs(cls, cfg: LayerStackConfig) -> Iterator[LayerConfig]:
        """Resolve the same per-layer overrides for validation without constructing parameters."""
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

    def forward(self, state: LayerState) -> LayerState:
        with state.scoped_residual_state(None):
            if self.compressor is not None:
                return self._run_compressed_block(self.compressor, self.layers, state)
            return self.layers(state)
