from dataclasses import fields

from emperor.layers._config import LayerStackConfig, MirroredLayerStackConfig
from emperor.layers._stack import LayerStack


class MirroredLayerStack(LayerStack):
    _supports_rectangular_gate = True

    def __init__(
        self,
        cfg: LayerStackConfig,
        overrides: LayerStackConfig | None = None,
    ) -> None:
        if type(cfg) is LayerStackConfig:
            cfg = MirroredLayerStackConfig(
                **{
                    field.name: getattr(cfg, field.name)
                    for field in fields(LayerStackConfig)
                }
            )
        super().__init__(cfg, overrides)

    @property
    def depth_per_arm(self) -> int:
        return self.num_layers

    @property
    def expansion_layers(self):
        return self.layers[: self.depth_per_arm]

    @property
    def contraction_layers(self):
        return self.layers[self.depth_per_arm :]
