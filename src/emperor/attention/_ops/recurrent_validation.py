from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor

from emperor.attention._token_validation import LearnedTokenMixerValidator

if TYPE_CHECKING:
    from emperor.attention._config import RecurrentMixerConfig
    from emperor.attention._ops.recurrent import RecurrentMixer
    from emperor.attention._token_mixer import TokenMixer


class RecurrentMixerValidator(LearnedTokenMixerValidator):
    PROJECTION_ROLES: tuple[str, ...] = ("query", "key", "value", "gate", "output")
    OPTIONAL_FIELDS = LearnedTokenMixerValidator.OPTIONAL_FIELDS | {
        "query_key_projection_dim",
        "value_projection_dim",
        "query_model_config",
        "key_model_config",
        "value_model_config",
        "gate_model_config",
        "chunk_size",
        "norm_epsilon",
    }

    @classmethod
    def validate(cls, model: "TokenMixer") -> None:
        cfg = cast("RecurrentMixerConfig", model.cfg)
        cls.validate_geometry(cfg)
        super().validate(model)
        if not model.causal_attention_mask_flag:
            raise ValueError(
                "Recurrent mixers require causal_attention_mask_flag=True."
            )
        if cfg.chunk_size is not None and (
            type(cfg.chunk_size) is not int or cfg.chunk_size < 1
        ):
            raise ValueError("chunk_size must be a positive integer.")
        bounds = torch.finfo(torch.float32)
        if cfg.norm_epsilon is not None and (
            type(cfg.norm_epsilon) not in (float, int)
            or not bounds.tiny <= cfg.norm_epsilon <= bounds.max
        ):
            raise ValueError(
                "norm_epsilon must be a finite positive normal number in float32."
            )

    @staticmethod
    def validate_geometry(cfg: "RecurrentMixerConfig") -> None:
        heads = cfg.num_heads
        if type(heads) is not int or heads < 1:
            raise ValueError("num_heads must be a positive integer.")
        for name, width in (
            ("query_key_projection_dim", cfg.query_key_projection_dim),
            ("value_projection_dim", cfg.value_projection_dim),
        ):
            effective = cfg.embedding_dim if width is None else width
            if type(effective) is not int or effective < 1 or effective % heads:
                raise ValueError(
                    f"{name} must be a positive integer divisible by num_heads."
                )

    @staticmethod
    def validate_chunk(
        model: "RecurrentMixer",
        x: Tensor,
        tokens: Tensor,
        state: object,
        reset_mask: object,
    ) -> None:
        if state is not None:
            expected = (
                tokens.size(0),
                model.num_heads,
                model.key_width,
                model.value_width,
            )
            if (
                not isinstance(state, Tensor)
                or state.shape != expected
                or state.device != x.device
                or state.dtype != model.state_dtype(x)
            ):
                raise ValueError(
                    f"state must have shape {expected}, input device and dtype {model.state_dtype(x)}."
                )
        reset_shape = x.shape[:-1] if x.ndim == 2 else tokens.shape[:2]
        if reset_mask is not None and (
            not isinstance(reset_mask, Tensor)
            or reset_mask.dtype != torch.bool
            or reset_mask.shape != reset_shape
            or reset_mask.device != x.device
        ):
            raise ValueError(
                f"reset_mask must be Boolean with shape {tuple(reset_shape)} on the input device."
            )
