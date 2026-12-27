from dataclasses import replace
from typing import TYPE_CHECKING

from torch import Tensor

from emperor._validation import AdaptiveGroupingTraversal, ValidatorBase
from emperor.config import ConfigBase, ModelConfig
from emperor.layers import (
    LastLayerBiasOptions,
    LayerConfig,
    LayerStack,
    LayerStackConfig,
    MirroredLayerStackConfig,
)
from emperor.linears import LinearLayerConfig

if TYPE_CHECKING:
    from emperor.augmentations.adaptive_parameters import GroupingConfig
    from emperor.patch._base import PatchBase
    from emperor.patch._config import Conv2dLayerConfig, PatchConfig
    from emperor.patch._conv2d import Conv2dLayer
    from emperor.patch._geometry import PatchGeometry


class PatchValidator(ValidatorBase):
    OPTIONAL_FIELDS = {"class_token_flag"}

    @staticmethod
    def validate_config_type(
        owner: type, value: object, field: str, expected: type["PatchConfig"]
    ) -> None:
        if not isinstance(value, expected):
            raise TypeError(
                f"{field} for {owner.__name__} must be a {expected.__name__}, "
                f"got {type(value).__name__}."
            )

    @classmethod
    def validate(cls, model: "PatchBase[PatchConfig]") -> None:
        from emperor.patch._config import (
            ConvPatchEmbeddingConfig,
            LinearPatchEmbeddingConfig,
        )

        config = model.cfg
        cls.validate_required_fields(config)
        cls.validate_field_types(config)
        assert config.num_input_channels is not None
        assert config.embedding_dim is not None
        assert config.patch_size is not None
        assert config.dropout_probability is not None
        cls.validate_dimensions(
            embedding_dim=config.embedding_dim,
            num_input_channels=config.num_input_channels,
            patch_size=config.patch_size,
        )
        if isinstance(config, LinearPatchEmbeddingConfig):
            assert config.stride is not None
            assert config.padding is not None
            cls.validate_dimensions(stride=config.stride)
            if config.padding < 0:
                raise ValueError(
                    "padding must be greater than or equal to 0, "
                    f"received {config.padding}"
                )
        cls._validate_dropout_probability(config.dropout_probability)
        cls._validate_class_token_flag(config.class_token_flag)
        if isinstance(config, LinearPatchEmbeddingConfig):
            cls._validate_stack(
                config.embedding_stack_config,
                field="embedding_stack_config",
                config=config,
                input_dim=config.num_input_channels * config.patch_size**2,
                output_dim=config.embedding_dim,
            )
        elif isinstance(config, ConvPatchEmbeddingConfig):
            cls._validate_stack(
                config.conv_stack_config,
                field="conv_stack_config",
                config=config,
                input_dim=config.num_input_channels,
                output_dim=config.embedding_dim,
            )

    @classmethod
    def _validate_stack(
        cls,
        stack: object,
        *,
        field: str,
        config: "PatchConfig",
        input_dim: int,
        output_dim: int,
    ) -> None:
        from emperor.patch._config import (
            Conv2dLayerConfig,
            LinearPatchEmbeddingConfig,
            PatchConfig,
        )

        if not isinstance(stack, LayerStackConfig):
            raise TypeError(
                f"{field} must be an instance of LayerStackConfig for "
                f"{type(config).__name__}, got {type(stack).__name__}"
            )
        resolved = replace(stack, input_dim=input_dim, output_dim=output_dim)
        LayerStack.VALIDATOR.validate_config(resolved)
        assert resolved.layer_config is not None
        projection = resolved.layer_config.layer_model_config
        cls._validate_projection_type(projection, field)
        if isinstance(config, LinearPatchEmbeddingConfig) and isinstance(
            projection, (Conv2dLayerConfig, PatchConfig, ModelConfig)
        ):
            raise TypeError(
                f"{field}.layer_config.layer_model_config must accept 2D patch rows, "
                f"got {type(projection).__name__}"
            )
        if isinstance(projection, (LinearLayerConfig, Conv2dLayerConfig)):
            cls._validate_bias(projection.bias_flag, resolved, field)

    @staticmethod
    def _validate_projection_type(projection: object, field: str) -> None:
        path = f"{field}.layer_config.layer_model_config"
        if projection is None:
            raise ValueError(f"{path} is required")
        if not isinstance(projection, ConfigBase):
            raise TypeError(
                f"{path} must be an instance of ConfigBase, got {type(projection).__name__}"
            )

    @staticmethod
    def _validate_bias(value: object, stack: LayerStackConfig, field: str) -> None:
        if (
            stack.num_layers == 1
            and not isinstance(stack, MirroredLayerStackConfig)
            and stack.last_layer_bias_option
            in (LastLayerBiasOptions.ENABLED, LastLayerBiasOptions.DISABLED)
        ):
            return
        path = f"{field}.layer_config.layer_model_config.bias_flag"
        if value is None:
            raise ValueError(f"{path} is required")
        if not isinstance(value, bool):
            raise TypeError(f"{path} must be bool, got {type(value).__name__}")

    @staticmethod
    def validate_patch_groups(
        traversal: AdaptiveGroupingTraversal,
        groups: tuple[tuple[str, "GroupingConfig"], ...],
    ) -> None:
        if groups:
            path, first = groups[0]
            if first.sequence_length is None:
                raise ValueError(
                    f"{path} requires SEQUENCE grouping for per-image patches."
                )
            traversal.validate_sequence_input(
                sequence_length=first.sequence_length, input_order="BATCH_FIRST"
            )

    @staticmethod
    def validate_patch_count(
        groups: tuple[tuple[str, "GroupingConfig"], ...], patch_count: int
    ) -> None:
        for path, grouping in groups:
            length = grouping.effective_sequence_length()
            if length != patch_count:
                raise ValueError(
                    f"{path} sequence_length={length} does not match actual "
                    f"patch count {patch_count} per image."
                )

    @staticmethod
    def _validate_dropout_probability(value: float) -> None:
        if not 0.0 <= value <= 1.0:
            raise ValueError(
                f"dropout_probability must be in [0.0, 1.0], received {value}"
            )

    @staticmethod
    def _validate_class_token_flag(value: object) -> None:
        if value is not None and not isinstance(value, bool):
            raise TypeError(
                "class_token_flag must be bool or None for PatchConfig, got "
                f"{type(value).__name__}"
            )

    @staticmethod
    def validate_forward_inputs(model: "PatchBase[PatchConfig]", X: object) -> None:
        if not isinstance(X, Tensor):
            raise TypeError(
                f"Input Error: forward input must be a Tensor, "
                f"received {type(X).__name__}."
            )
        if X.dim() != 4:
            raise ValueError(
                f"Input Error: PatchBase expects a 4D input tensor "
                f"(batch, channels, height, width), received a "
                f"{X.dim()}D tensor with shape {tuple(X.shape)}."
            )
        if X.shape[1] != model.num_input_channels:
            raise ValueError(
                f"Input Error: input channel dimension must match "
                f"'num_input_channels', received "
                f"num_input_channels={model.num_input_channels} and input shape "
                f"{tuple(X.shape)}."
            )


class Conv2dLayerValidator(ValidatorBase):
    @classmethod
    def validate(cls, model: "Conv2dLayer") -> None:
        config = model.cfg
        cls.validate_required_fields(config)
        cls.validate_field_types(config)
        assert config.input_dim is not None
        assert config.output_dim is not None
        cls.validate_dimensions(
            input_dim=config.input_dim, output_dim=config.output_dim
        )
        cls.validate_kernel_parameters(config)

    @classmethod
    def validate_kernel_parameters(cls, config: "Conv2dLayerConfig") -> None:
        cls.validate_kernel_value("kernel_size", config.kernel_size, minimum=1)
        cls.validate_kernel_value("stride", config.stride, minimum=1)
        cls.validate_kernel_value("padding", config.padding, minimum=0)

    @staticmethod
    def validate_kernel_value(name: str, value: object, *, minimum: int) -> None:
        if value is None:
            raise ValueError(f"{name} is required for Conv2dLayerConfig, received None")
        if type(value) is not int:
            raise TypeError(
                f"{name} must be int for Conv2dLayerConfig, got {type(value).__name__}"
            )
        if value < minimum:
            raise ValueError(f"{name} must be >= {minimum}, received {value}")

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


class PatchGeometryValidator:
    @staticmethod
    def validate_window_parameters(
        kernel_size: int | None,
        stride: int | None,
        padding: int | None,
        class_token_flag: bool | None,
    ) -> None:
        if type(kernel_size) is not int or kernel_size <= 0:
            raise ValueError("patch_size must be a positive integer.")
        if type(stride) is not int or stride <= 0:
            raise ValueError("stride must be a positive integer.")
        if type(padding) is not int or padding < 0:
            raise ValueError("padding must be a nonnegative integer.")
        if class_token_flag is not None and type(class_token_flag) is not bool:
            raise TypeError("class_token_flag must be bool or None.")

    @staticmethod
    def validate_spatial_extent(minimum_extent: int, height: int, width: int) -> None:
        if height < minimum_extent or width < minimum_extent:
            raise ValueError(
                f"Patch projection requires spatial height and width of at least "
                f"{minimum_extent} pixels, received {height}x{width}."
            )

    @staticmethod
    def validate_coverage(
        geometry: "PatchGeometry", height: int, width: int, uncovered: int
    ) -> None:
        if uncovered:
            raise ValueError(
                f"Image patch geometry leaves {uncovered} pixels uncovered for "
                f"reconstruction of {height}x{width} with patch_size={geometry.patch_size}, "
                f"stride={geometry.stride}, padding={geometry.padding}."
            )

    @staticmethod
    def validate_convolution_stack(stack: object) -> None:
        from emperor.patch._config import Conv2dLayerConfig

        if not isinstance(stack, LayerStackConfig):
            raise ValueError("conv_stack_config is required for patch geometry.")
        if not isinstance(stack.layer_config, LayerConfig):
            if stack.layer_config is None:
                raise ValueError("conv_stack_config.layer_config is required.")
            raise TypeError("conv_stack_config.layer_config must be a LayerConfig.")
        layer = stack.layer_config.layer_model_config
        if not isinstance(layer, Conv2dLayerConfig):
            raise TypeError(
                "conv_stack_config.layer_config.layer_model_config must be an "
                "instance of Conv2dLayerConfig for ConvPatchEmbeddingConfig, got "
                f"{type(layer).__name__}"
            )
        depth = stack.num_layers
        if type(depth) is not int or depth <= 0:
            raise ValueError("conv_stack_config.num_layers must be a positive integer.")

    @staticmethod
    def validate_receptive_field(
        patch_size: int | None, geometry: "PatchGeometry"
    ) -> None:
        if patch_size != geometry.patch_size:
            raise ValueError(
                "patch_size must match the effective convolutional receptive field "
                "for ConvPatchEmbeddingConfig, got "
                f"patch_size={patch_size} and "
                f"effective_patch_size={geometry.patch_size}"
            )
