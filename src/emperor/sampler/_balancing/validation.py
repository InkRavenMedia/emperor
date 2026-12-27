from __future__ import annotations

import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor

    from emperor.sampler._balancing.base import RoutingBatch, RoutingPolicy


class BalanceConfigValidator:
    @staticmethod
    def validate_gain(gain: float) -> None:
        if isinstance(gain, bool) or not math.isfinite(gain) or gain < 0:
            raise ValueError("gain must be finite and non-negative.")

    @staticmethod
    def validate_square_root(square_root: object) -> None:
        if type(square_root) is not bool:
            raise TypeError("square_root must be a bool.")

    @staticmethod
    def validate_histogram_bins(bins: int) -> None:
        if type(bins) is not int or bins < 1:
            raise ValueError("bins must be a positive integer.")


class RoutingBatchValidator:
    @staticmethod
    def validate_active_batch(batch: RoutingBatch | None) -> None:
        if batch is None:
            raise RuntimeError(
                "Checkpointed routing requires RoutingBatch.collect() around forward and backward."
            )

    @staticmethod
    def validate_price_replay(pending: list[Tensor] | None) -> None:
        if pending and len(pending) > 1:
            raise RuntimeError(
                "Checkpoint replay of repeated price updates is unsupported."
            )

    @staticmethod
    def validate_replayed_observation(
        batch: RoutingBatch | None, owner: RoutingPolicy
    ) -> None:
        if batch is not None and owner not in batch.observations:
            raise RuntimeError("Stateful routing requires non-reentrant checkpointing.")
