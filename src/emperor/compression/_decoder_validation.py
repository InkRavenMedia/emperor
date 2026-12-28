"""Original-position queries and full-width slot checks shared by the decoders."""

from __future__ import annotations

from typing import ClassVar, cast

import torch
from torch import Tensor

from emperor.compression._methods import DecoderConfig, TokenFuserDecoderConfig
from emperor.compression._projection import RowProjection


class DecoderValidator:
    CONFIG: ClassVar[type[DecoderConfig]]

    @classmethod
    def validate_overrides(cls, overrides: object) -> None:
        if overrides is not None and type(overrides) not in (DecoderConfig, cls.CONFIG):
            raise TypeError(f"Decoder overrides require a {cls.CONFIG.__name__}.")

    @staticmethod
    def validate_slot_inputs(
        config: DecoderConfig,
        original: Tensor,
        processed: Tensor,
        positions: Tensor | None,
    ) -> None:
        if (
            original.ndim != 3
            or processed.ndim != 3
            or original.size(0) != processed.size(0)
            or original.size(-1) != config.input_dim
            or processed.size(-1) != config.input_dim
            or not 1 <= processed.size(1) <= cast(int, config.max_slots)
        ):
            raise ValueError(
                "Sequence recovery requires [B,T,D] inputs and [B,S,D] processed slots within max_slots."
            )
        if positions is not None and (
            positions.shape != original.shape[:2]
            or positions.dtype != torch.long
            or positions.device != original.device
        ):
            raise ValueError(
                "Original positions must be [B,T] long indices on the input device."
            )


class TokenFuserValidator(DecoderValidator):
    CONFIG = TokenFuserDecoderConfig

    @classmethod
    def validate(cls, config: TokenFuserDecoderConfig) -> None:
        if type(config.input_dim) is not int or config.input_dim < 1:
            raise ValueError("Token fuser input_dim must be a positive integer.")
        if type(config.max_slots) is not int or config.max_slots < 1:
            raise ValueError("Token fuser max_slots must be a positive integer.")
        if (
            config.mix_slots_flag is not None
            and type(config.mix_slots_flag) is not bool
        ):
            raise TypeError("mix_slots_flag must be a bool.")
        RowProjection.VALIDATOR.validate_template(
            config.scorer_config, config.input_dim, config.max_slots
        )
