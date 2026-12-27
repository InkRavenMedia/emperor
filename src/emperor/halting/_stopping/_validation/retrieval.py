from __future__ import annotations

from typing import TYPE_CHECKING

from .reference import ExitReferenceValidator, ReferenceRunValidator

if TYPE_CHECKING:
    from torch import Tensor

    from ..retrieval import RetrievalExitConfig, RetrievalIndex, RetrievalRun


class RetrievalIndexValidator(ExitReferenceValidator):
    @staticmethod
    def validate_retrieval_settings(config: RetrievalExitConfig) -> None:
        if type(config.neighbors) is not int or config.neighbors < 1:
            raise ValueError("neighbors must be a positive integer.")
        if (
            type(config.confidence_threshold) not in (int, float)
            or not 0 <= config.confidence_threshold <= 1
        ):
            raise ValueError("confidence_threshold must be in [0,1].")

    @staticmethod
    def validate_reference_embeddings(
        keys: Tensor, ids: tuple[str, ...], neighbors: int
    ) -> None:
        if (
            keys.ndim != 2
            or keys.size(0) != len(ids)
            or not keys.size(1)
            or len(ids) < neighbors
        ):
            raise ValueError("Expected enough aligned reference embeddings.")
        if not keys.is_floating_point() or not keys.isfinite().all():
            raise ValueError("Invalid reference embeddings.")

    @staticmethod
    def validate_index_data(index: RetrievalIndex) -> None:
        if (
            index.keys.ndim != 2
            or index.keys.size(0) != len(index.ids)
            or not index.keys.size(1)
            or len(index.ids) < index.policy.neighbors
            or index.votes.shape != (len(index.ids), index.identity.cap)
        ):
            raise ValueError("Mismatched retrieval index shapes.")
        if (
            any(
                not t.is_floating_point() or t.requires_grad or not t.isfinite().all()
                for t in (index.keys, index.votes)
            )
            or not (
                (index.votes == 0)
                | (
                    (index.votes >= index.policy.confidence_threshold)
                    & (index.votes <= 1)
                )
            ).all()
        ):
            raise ValueError("Invalid retrieval data.")

    @staticmethod
    def validate_index_fingerprint(actual: bytes, expected: bytes) -> None:
        if actual != expected:
            raise ValueError("Retrieval index was modified after construction.")


class RetrievalRunValidator(ReferenceRunValidator):
    @staticmethod
    def validate_query_embeddings(run: RetrievalRun, queries: Tensor) -> None:
        if (
            queries.ndim != 2
            or queries.size(0) != run.size
            or queries.size(1) != run.index.keys.size(1)
            or not queries.is_floating_point()
            or not queries.isfinite().all()
        ):
            raise ValueError("Incompatible query embeddings.")

    @staticmethod
    def validate_finite_distances(distances: Tensor) -> None:
        if not distances.isfinite().all():
            raise ValueError("Nonfinite retrieval distance.")
