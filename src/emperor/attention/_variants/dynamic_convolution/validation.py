from typing import TYPE_CHECKING, cast

from emperor.attention._token_validation import LearnedTokenMixerValidator

if TYPE_CHECKING:
    from emperor.attention._config import DynamicConvolutionConfig, TokenMixerConfig


class DynamicConvolutionValidator(LearnedTokenMixerValidator):
    PROJECTION_ROLES: tuple[str, ...] = ("generator", "output")
    OPTIONAL_FIELDS = LearnedTokenMixerValidator.OPTIONAL_FIELDS | {
        "generator_model_config",
        "kernel_size",
        "valid_taps_only_flag",
    }

    @classmethod
    def validate_config(cls, config: "TokenMixerConfig") -> None:
        cfg = cast("DynamicConvolutionConfig", config)
        heads = cfg.num_heads
        if type(heads) is not int or heads < 1:
            raise ValueError("num_heads must be a positive integer.")
        size = cfg.kernel_size
        if size is not None:
            if type(size) is not int or size < 1:
                raise ValueError("kernel_size must be a positive integer.")
            if not config.causal_attention_mask_flag and size % 2 == 0:
                raise ValueError("A centered kernel_size must be odd.")
        if (
            cfg.valid_taps_only_flag is not None
            and type(cfg.valid_taps_only_flag) is not bool
        ):
            raise TypeError("valid_taps_only_flag must be a bool.")
        super().validate_config(config)
        if cast(int, config.embedding_dim) % heads:
            raise ValueError("embedding_dim must be divisible by num_heads.")
