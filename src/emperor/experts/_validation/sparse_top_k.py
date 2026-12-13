"""Sparse capacity and distinct per-sample assignment contracts."""

import math
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor

from emperor.experts._config import SparseTopKMixtureOfExpertsConfig
from emperor.experts._options import DroppedTokenOptions
from emperor.experts._validation.token import TokenMixtureOfExpertsValidator

if TYPE_CHECKING:
    from emperor.experts._token import TokenMixtureOfExperts


class SparseTopKMixtureOfExpertsValidator(
    TokenMixtureOfExpertsValidator[SparseTopKMixtureOfExpertsConfig]
):
    CONFIG_TYPE = SparseTopKMixtureOfExpertsConfig
    OPTIONAL_FIELDS = {"sampler_config", "dropped_token_behavior"}

    @classmethod
    def _validate_configuration(cls, cfg: SparseTopKMixtureOfExpertsConfig) -> None:
        super()._validate_configuration(cfg)
        cls.validate_positive_integer("top_k", cfg.top_k)
        if cast(int, cfg.top_k) >= cast(int, cfg.num_experts):
            raise ValueError(
                "Configuration Error: 'top_k' must be less than 'num_experts' for "
                "sparse MixtureOfExperts, received "
                f"top_k={cfg.top_k}, num_experts={cfg.num_experts}."
            )
        cls.validate_capacity(cfg)

    @staticmethod
    def validate_capacity(cfg: SparseTopKMixtureOfExpertsConfig) -> None:
        behavior = cast(object, cfg.dropped_token_behavior)
        capacity_factor = cast(float, cfg.capacity_factor)
        if behavior is not None and not isinstance(behavior, DroppedTokenOptions):
            raise TypeError(
                "Configuration Error: 'dropped_token_behavior' must be of type "
                "DroppedTokenOptions, received type "
                f"{type(cfg.dropped_token_behavior).__name__}"
            )
        if not math.isfinite(capacity_factor):
            raise ValueError(
                "Configuration Error: 'capacity_factor' must be finite, received "
                f"{cfg.capacity_factor}"
            )
        if capacity_factor < 0.0:
            raise ValueError(
                "Configuration Error: 'capacity_factor' must be >= 0.0, received "
                f"{cfg.capacity_factor}"
            )
        if capacity_factor > 0.0 and cfg.input_dim != cfg.output_dim:
            raise ValueError(
                "Configuration Error: 'input_dim' must equal 'output_dim' when "
                "'capacity_factor' > 0.0, because dropped tokens pass through as "
                "identity and must match the expert output shape. Got "
                f"input_dim={cfg.input_dim}, output_dim={cfg.output_dim}"
            )

    @staticmethod
    def validate_external_indices(indices: Tensor | None) -> None:
        if indices is None:
            raise ValueError(
                "Missing input: 'indices' must be supplied when external sparse "
                "routing is used by MixtureOfExperts."
            )

    @classmethod
    def validate_indices(
        cls,
        model: "TokenMixtureOfExperts",
        input_batch: Tensor,
        indices: Tensor | None,
        *,
        flattened: bool = False,
    ) -> None:
        if indices is None:
            return
        cls.validate_tensor_is_vector_or_matrix("indices", indices)
        if not flattened:
            cls.validate_batch_dimension("indices", indices, input_batch)
        cls.validate_routing_width("indices", indices, model.top_k)
        cls.validate_indices_device(input_batch, indices)
        cls.validate_indices_dtype_and_range(model, indices)
        cls.validate_unique_expert_indices(model, indices)

    @staticmethod
    def validate_indices_device(input_batch: Tensor, indices: Tensor) -> None:
        if indices.device != input_batch.device:
            raise ValueError(
                "Input Error: 'indices' device must match input_batch device for "
                "MixtureOfExperts, received indices device "
                f"{indices.device} and input_batch device {input_batch.device}."
            )

    @staticmethod
    def validate_indices_dtype_and_range(
        model: "TokenMixtureOfExperts",
        indices: Tensor,
    ) -> None:
        integer_dtypes = {
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
            torch.uint8,
        }
        if indices.dtype not in integer_dtypes:
            raise TypeError(
                "Input Error: 'indices' must contain integer expert ids for "
                f"MixtureOfExperts, received dtype {indices.dtype}."
            )
        if indices.numel() > 0 and (
            indices.min().item() < 0 or indices.max().item() >= model.num_experts
        ):
            raise ValueError(
                "Input Error: 'indices' values must be in [0, num_experts), "
                f"received num_experts={model.num_experts} and indices range "
                f"[{indices.min().item()}, {indices.max().item()}]."
            )

    @staticmethod
    def validate_unique_expert_indices(
        model: "TokenMixtureOfExperts",
        indices: Tensor,
    ) -> None:
        if model.top_k == 1:
            return
        sorted_indices = indices.sort(dim=-1).values
        duplicate_rows = (
            (sorted_indices[:, 1:] == sorted_indices[:, :-1])
            .any(dim=-1)
            .nonzero()
            .flatten()
        )
        if duplicate_rows.numel() > 0:
            row_numbers = [int(row.item()) for row in duplicate_rows]
            raise ValueError(
                "Input Error: 'indices' must contain distinct expert ids for each "
                "input sample in sparse MixtureOfExperts routing, received duplicate "
                f"expert ids in sample rows {row_numbers}."
            )
