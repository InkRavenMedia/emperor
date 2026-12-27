from emperor.layers._composition.gate.config import (
    GatePlacementOptions,
    ParallelGateCompositionConfig,
)
from emperor.layers._config import LayerStackConfig, MirroredLayerStackConfig


class LayerStackTopology:
    def __init__(self, cfg: LayerStackConfig) -> None:
        self.cfg = cfg
        self.input_dim: int = self.cfg.input_dim
        self.hidden_dim: int = self.cfg.hidden_dim
        self.output_dim: int = self.cfg.output_dim
        self.num_layers: int = self.cfg.num_layers

    def resolve(self) -> tuple[tuple[int, int], ...]:
        if isinstance(self.cfg, MirroredLayerStackConfig):
            return self.__resolve_mirrored()
        if self.num_layers == 1:
            return ((self.input_dim, self.output_dim),)

        input_projection = (
            ((self.input_dim, self.hidden_dim),)
            if self.input_dim != self.hidden_dim
            else ()
        )
        hidden_layer_count = self.num_layers - len(input_projection) - 1
        hidden_layers = ((self.hidden_dim, self.hidden_dim),) * hidden_layer_count
        return (
            *input_projection,
            *hidden_layers,
            (self.hidden_dim, self.output_dim),
        )

    def __resolve_mirrored(self) -> tuple[tuple[int, int], ...]:
        interior = ((self.hidden_dim, self.hidden_dim),) * (self.num_layers - 1)
        return (
            (self.input_dim, self.hidden_dim),
            *interior,
            *interior,
            (self.hidden_dim, self.output_dim),
        )

    def gate_placement(
        self, gate: ParallelGateCompositionConfig
    ) -> GatePlacementOptions:
        if gate.placement is not None:
            return gate.placement
        if isinstance(self.cfg, MirroredLayerStackConfig):
            return GatePlacementOptions.EXPANSION
        return GatePlacementOptions.ALL

    def gate_indices(self, gate: ParallelGateCompositionConfig) -> range:
        if self.gate_placement(gate) is GatePlacementOptions.EXPANSION:
            return range(self.num_layers - 1, self.num_layers)
        if isinstance(self.cfg, MirroredLayerStackConfig):
            return range(2 * self.num_layers)
        return range(self.num_layers)
