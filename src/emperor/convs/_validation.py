from typing import TYPE_CHECKING

from torch import Tensor

from emperor._validation import ValidatorBase

if TYPE_CHECKING:
    from emperor.convs._config import Conv2dLayerConfig
    from emperor.convs._layer import Conv2dLayer


class Conv2dLayerValidator(ValidatorBase):
    OPTIONAL_FIELDS = {"override_config"}

    @classmethod
    def validate(cls, model: "Conv2dLayer") -> None:
        cls.validate_required_fields(model.cfg)
        cls.validate_field_types(model.cfg)
        cls.validate_dimensions(input_dim=model.input_dim, output_dim=model.output_dim)
        cls.kernel_parameters(model.cfg)

    @classmethod
    def kernel_parameters(cls, config: "Conv2dLayerConfig") -> tuple[int, int, int]:
        return (
            cls._kernel_value("kernel_size", config.kernel_size, minimum=1),
            cls._kernel_value("stride", config.stride, minimum=1),
            cls._kernel_value("padding", config.padding, minimum=0),
        )

    @staticmethod
    def _kernel_value(name: str, value: object, *, minimum: int) -> int:
        if value is None:
            raise ValueError(f"{name} is required for Conv2dLayerConfig, received None")
        if type(value) is not int:
            raise TypeError(
                f"{name} must be int for Conv2dLayerConfig, got {type(value).__name__}"
            )
        if value < minimum:
            raise ValueError(f"{name} must be >= {minimum}, received {value}")
        return value

    @staticmethod
    def validate_forward_inputs(X: object, expected_input_channels: int) -> None:
        if not isinstance(X, Tensor):
            raise TypeError(
                f"Input Error: forward input must be a Tensor, "
                f"received {type(X).__name__}."
            )
        if X.dim() != 4:
            raise ValueError(
                f"Input Error: Conv2dLayer expects a 4D input tensor "
                f"(batch, channels, height, width), received a "
                f"{X.dim()}D tensor with shape {tuple(X.shape)}."
            )
        actual_input_channels = X.size(1)
        if actual_input_channels != expected_input_channels:
            raise ValueError(
                "Input Error: Conv2dLayer input channel dimension is invalid, "
                f"expected {expected_input_channels}, received "
                f"{actual_input_channels} for input shape {tuple(X.shape)}."
            )
