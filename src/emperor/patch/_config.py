from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

from emperor.config import ConfigBase, optional_field
from emperor.patch._geometry import PatchGeometry
from emperor.patch._validation import Conv2dLayerValidator, PatchGeometryValidator

if TYPE_CHECKING:
    from emperor.layers import LayerStackConfig


@dataclass
class PatchConfig(ConfigBase):
    embedding_dim: int | None = optional_field(
        "Output embedding dimension per patch token."
    )
    num_input_channels: int | None = optional_field(
        "Number of channels in the input image."
    )
    patch_size: int | None = optional_field(
        "Effective side length in input pixels, including all convolutional layers."
    )
    dropout_probability: float | None = optional_field(
        "Dropout probability applied to the patch embeddings."
    )
    class_token_flag: bool | None = optional_field(
        "Prepend a learnable class token after projection. Enabled by default. "
        "A None override inherits the template setting."
    )

    @staticmethod
    def window_geometry(
        patch_size: int, stride: int, *, class_token_flag: bool
    ) -> PatchGeometry:
        return PatchGeometry.from_windows(patch_size, stride, 0, class_token_flag)

    def geometry(self) -> PatchGeometry:
        raise NotImplementedError("A concrete patch projection defines the image grid.")


@dataclass
class LinearPatchEmbeddingConfig(PatchConfig):
    stride: int | None = optional_field("Distance between window origins in pixels.")
    padding: int | None = optional_field("Zero padding in pixels on each image edge.")
    embedding_stack_config: "LayerStackConfig | None" = optional_field(
        "Project batch-first rows of flattened patches to embedding_dim. Direct "
        "sequence grouping uses spatial patches per image, excluding the class token."
    )

    def geometry(self) -> PatchGeometry:
        return PatchGeometry.from_windows(
            self.patch_size, self.stride, self.padding, self.class_token_flag
        )

    def _registry_owner(self) -> type:
        from emperor.patch._variants.linear import PatchEmbeddingLinear

        return PatchEmbeddingLinear


@dataclass
class Conv2dLayerConfig(ConfigBase):
    VALIDATOR = Conv2dLayerValidator

    input_dim: int | None = optional_field("Input channel count (Conv2d in_channels).")
    output_dim: int | None = optional_field(
        "Output channel count (Conv2d out_channels)."
    )
    kernel_size: int | None = optional_field("Conv2d kernel size.")
    stride: int | None = optional_field("Conv2d stride.")
    padding: int | None = optional_field("Conv2d padding.")
    bias_flag: bool | None = optional_field("Add a learnable bias to the output.")

    def kernel_parameters(self) -> tuple[int, int, int]:
        self.VALIDATOR.validate_kernel_parameters(self)
        return (
            cast(int, self.kernel_size),
            cast(int, self.stride),
            cast(int, self.padding),
        )

    def _registry_owner(self) -> type:
        from emperor.patch._conv2d import Conv2dLayer

        return Conv2dLayer


@dataclass
class ConvPatchEmbeddingConfig(PatchConfig):
    VALIDATOR = PatchGeometryValidator

    conv_stack_config: "LayerStackConfig | None" = optional_field(
        "LayerStack config used to build the Conv2d patch-extraction stack. "
        "The stack must produce embedding_dim output channels from "
        "num_input_channels input channels."
    )

    def geometry(self) -> PatchGeometry:
        from emperor.layers import (
            LayerConfig,
            LayerStackConfig,
            MirroredLayerStackConfig,
        )

        stack = self.conv_stack_config
        self.VALIDATOR.validate_convolution_stack(stack)
        stack = cast(LayerStackConfig, stack)
        layer = cast(
            Conv2dLayerConfig, cast(LayerConfig, stack.layer_config).layer_model_config
        )
        depth = cast(int, stack.num_layers)
        if isinstance(stack, MirroredLayerStackConfig):
            depth *= 2
        geometry = PatchGeometry.from_windows(
            *layer.kernel_parameters(), self.class_token_flag, depth=depth
        )
        self.VALIDATOR.validate_receptive_field(self.patch_size, geometry)
        return geometry

    def _registry_owner(self) -> type:
        from emperor.patch._variants.convolutional import PatchEmbeddingConv

        return PatchEmbeddingConv
