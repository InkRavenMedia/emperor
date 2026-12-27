from typing import TYPE_CHECKING, cast

from emperor.attention._config import DepthwiseMixerConfig
from emperor.attention._token_validation import TokenMixerValidator

if TYPE_CHECKING:
    from emperor.attention._config import TokenMixerConfig
    from emperor.attention._token_mixer import TokenMixer
    from emperor.attention._variants.depthwise.layer import DepthwiseMixer


class DepthwiseMixerValidator(TokenMixerValidator):
    OPTIONAL_FIELDS = TokenMixerValidator.OPTIONAL_FIELDS | {
        "kernel_size",
        "dilation",
        "grid_shape",
        "special_tokens",
        "special_token_pool_flag",
        "padding_mode",
        "bias_flag",
    }

    @classmethod
    def validate_config(cls, config: "TokenMixerConfig") -> None:
        super().validate_config(config)
        cfg = cast(DepthwiseMixerConfig, config)
        cls.validate_kernel(cfg)
        cls.validate_grid_and_prefix(cfg)
        if config.causal_attention_mask_flag and (
            cfg.grid_shape is not None
            or cfg.padding_mode not in (None, "zeros")
            or cfg.special_token_pool_flag
        ):
            raise ValueError(
                "A causal depthwise mixer requires a 1-D sequence, zero padding and no prefix pooling."
            )

    @staticmethod
    def validate_kernel(cfg: DepthwiseMixerConfig) -> None:
        for name, value in (
            ("kernel_size", cfg.kernel_size),
            ("dilation", cfg.dilation),
        ):
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f"{name} must be a positive integer.")
        if (
            cfg.kernel_size is not None
            and not cfg.causal_attention_mask_flag
            and cfg.kernel_size % 2 == 0
        ):
            raise ValueError("A centered kernel_size must be odd.")
        mode = cfg.padding_mode
        if mode is not None and (
            type(mode) is not str
            or mode not in ("zeros", "replicate", "reflect", "circular")
        ):
            raise ValueError(
                "padding_mode must be zeros, replicate, reflect or circular."
            )
        if cfg.bias_flag is not None and type(cfg.bias_flag) is not bool:
            raise TypeError("bias_flag must be a bool.")

    @staticmethod
    def validate_grid_and_prefix(cfg: DepthwiseMixerConfig) -> None:
        grid = cfg.grid_shape
        if grid is not None and (
            type(grid) is not tuple
            or len(grid) != 2
            or any(type(size) is not int or size < 1 for size in grid)
        ):
            raise ValueError("grid_shape requires a tuple of two positive integers.")
        count = cfg.special_tokens
        if count is not None and (type(count) is not int or count < 0):
            raise ValueError("special_tokens must be a nonnegative integer.")
        if (
            cfg.special_token_pool_flag is not None
            and type(cfg.special_token_pool_flag) is not bool
        ):
            raise TypeError("special_token_pool_flag must be a bool.")
        if cfg.special_token_pool_flag and not count:
            raise ValueError("special_token_pool_flag requires special_tokens > 0.")

    @classmethod
    def validate_length(cls, model: "TokenMixer", length: int) -> None:
        super().validate_length(model, length)
        mixer = cast("DepthwiseMixer", model)
        token_count = length - mixer.special_tokens
        if token_count < 1:
            raise ValueError(
                "special_tokens must leave at least one token to convolve."
            )
        extent = token_count
        if mixer.grid_shape is not None:
            height, width = mixer.grid_shape
            if token_count != height * width:
                raise ValueError(
                    "grid_shape must cover every token after the special_tokens prefix."
                )
            extent = min(height, width)
        if mixer.padding_mode == "reflect" and mixer.centered_padding >= extent:
            raise ValueError(
                "reflect padding must be smaller than each spatial dimension."
            )
        if mixer.padding_mode == "circular" and mixer.centered_padding > extent:
            raise ValueError(
                "circular padding may wrap each spatial dimension at most once."
            )
