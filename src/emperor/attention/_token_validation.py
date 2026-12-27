from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor

from emperor._validation import AdaptiveGroupingTraversal, ValidatorBase
from emperor.attention._projection_validation import ProjectionTemplateValidator
from emperor.attention._shape_validation import AttentionValidatorBase

if TYPE_CHECKING:
    from emperor.attention._config import TokenMixerConfig
    from emperor.attention._token_mixer import TokenMixer


class TokenMixerValidator(AttentionValidatorBase, ValidatorBase):
    OPTIONAL_FIELDS = {"causal_attention_mask_flag", "target_dtype"}

    @staticmethod
    def validate_overrides(config: object, overrides: object) -> None:
        if overrides is not None and type(config) is not type(overrides):
            raise TypeError(f"Token mixer overrides must be {type(config).__name__}.")

    @classmethod
    def validate_config(cls, config: "TokenMixerConfig") -> None:
        cfg = config
        cls.validate_required_fields(cfg)
        cls.validate_field_types(cfg)
        cls.validate_dimensions(
            embedding_dim=cast(int, config.embedding_dim),
            sequence_length=cast(int, config.sequence_length),
        )
        if (
            cfg.causal_attention_mask_flag is not None
            and type(cfg.causal_attention_mask_flag) is not bool
        ):
            raise TypeError("causal_attention_mask_flag must be a bool.")
        if cfg.target_dtype is not None and (
            not isinstance(cast(object, cfg.target_dtype), torch.dtype)
            or not cfg.target_dtype.is_floating_point
        ):
            raise TypeError("target_dtype must be a floating torch dtype.")

    @classmethod
    def validate_length(cls, model: "TokenMixer", length: int) -> None:
        if length > model.sequence_length:
            raise ValueError(
                f"Token mixer length {length} exceeds sequence_length={model.sequence_length}."
            )

    @classmethod
    def validate_forward_inputs(
        cls,
        model: "TokenMixer",
        q: object,
        k: object,
        v: object,
        padding: object,
        attention_mask: Tensor | None,
        static_k: Tensor | None,
        static_v: Tensor | None,
    ) -> None:
        if q is not k or q is not v:
            raise ValueError(
                "Token mixing requires the same tensor object for q, k and v."
            )
        if static_k is not None or static_v is not None:
            raise ValueError("Token mixing does not support static keys or values.")
        if attention_mask is not None:
            raise ValueError(
                "Token mixing does not support token-pair attention masks."
            )
        if not isinstance(q, Tensor) or not q.is_floating_point():
            raise TypeError("Token mixer input must be a floating tensor.")
        if q.ndim not in (2, 3) or min(q.shape) < 1:
            raise ValueError(
                "Token mixer input must be a nonempty rank two or three tensor."
            )
        if q.size(-1) != model.embedding_dim:
            raise ValueError(
                f"Token mixer input requires embedding_dim={model.embedding_dim}."
            )
        shape = q.shape[:-1]
        if q.ndim == 3 and not model.batch_first_flag:
            shape = shape[::-1]
        cls.validate_length(model, shape[-1])
        if padding is not None:
            if (
                not isinstance(padding, Tensor)
                or padding.shape != shape
                or padding.device != q.device
            ):
                raise ValueError(
                    "key_padding_mask must match token batch, length and device."
                )
            cls.validate_hard_padding(padding)


class LearnedTokenMixerValidator(TokenMixerValidator, ProjectionTemplateValidator):
    PROJECTION_ROLES: tuple[str, ...] = ("input", "output")
    OPTIONAL_FIELDS = TokenMixerValidator.OPTIONAL_FIELDS | {
        "projection_model_config",
        "input_model_config",
        "output_model_config",
    }

    @classmethod
    def validate_config(cls, config: "TokenMixerConfig") -> None:
        from emperor.attention._config import LearnedTokenMixerConfig

        super().validate_config(config)
        cfg = cast(LearnedTokenMixerConfig, config)
        cls.validate_projection_roles(cfg)
        for name, child in cfg.projection_roots().items():
            path = f"{type(cfg).__name__}.{name}"
            cls.validate_independent_rows(child, path)
            if (
                next(AdaptiveGroupingTraversal(child, root=path).configs(), None)
                is not None
            ):
                raise ValueError(f"{path} requires ungrouped token projections.")
