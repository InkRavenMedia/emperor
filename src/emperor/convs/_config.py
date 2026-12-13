from dataclasses import dataclass

from emperor.config import ConfigBase, optional_field


@dataclass
class Conv2dLayerConfig(ConfigBase):
    input_dim: int | None = optional_field("Input channel count (Conv2d in_channels).")
    output_dim: int | None = optional_field(
        "Output channel count (Conv2d out_channels)."
    )
    kernel_size: int | None = optional_field("Conv2d kernel size.")
    stride: int | None = optional_field("Conv2d stride.")
    padding: int | None = optional_field("Conv2d padding.")
    bias_flag: bool | None = optional_field("Add a learnable bias to the output.")

    def kernel_parameters(self) -> tuple[int, int, int]:
        """Validate kernel size, stride and padding before channels are bound."""
        from emperor.convs._layer import Conv2dLayer

        return Conv2dLayer.VALIDATOR.kernel_parameters(self)

    def _registry_owner(self) -> type:
        from emperor.convs._layer import Conv2dLayer

        return Conv2dLayer
