from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor, nn


class LocalLearningBatchValidator:
    @staticmethod
    def validate_active_batch(batch: object) -> None:
        if batch is None:
            raise RuntimeError("Per-visit updates require a local training batch.")

    @staticmethod
    def validate_single_pass(route: object) -> None:
        if route is not None:
            raise RuntimeError("Local learning requires a single cluster pass.")

    @staticmethod
    def validate_closed_updates(module: nn.Module) -> None:
        from emperor.neuron._update import VisitOptimizer

        for owner in module.modules():
            if isinstance(owner, VisitOptimizer):
                owner.require_closed()

    @staticmethod
    def validate_collected_feedback(route: object) -> None:
        if route is None:
            raise RuntimeError("Expected local feedback from the training forward.")


class LocalVisitValidator:
    @staticmethod
    def validate_single_response(restored: Tensor | None) -> None:
        if restored is not None:
            raise RuntimeError("The same visit produced two Nucleus responses.")

    @staticmethod
    def validate_readiness_prediction(prediction: Tensor | None) -> None:
        if prediction is None:
            raise RuntimeError("Readiness requires a reconstruction prediction.")

    @staticmethod
    def validate_restored_output(restored: Tensor | None, incoming: Tensor) -> None:
        if restored is None or restored.shape != incoming.shape:
            raise RuntimeError(
                "Local feedback requires an aligned restored Nucleus output."
            )

    @staticmethod
    def validate_feedback_module(feedback: object) -> None:
        if feedback is None:
            raise RuntimeError("A local visit requires a registered feedback module.")
