from __future__ import annotations

from abc import abstractmethod
from typing import Any, cast

from lightning import LightningModule
from torch import Tensor


class ClusterExperiment(LightningModule):
    def __init__(self, config: object) -> None:
        super().__init__()
        from emperor.neuron import LocalLearningBatch

        self._local_learning = LocalLearningBatch.cluster_for(config) is not None
        self.local_feedback_metrics: dict[str, Tensor] = {}

    def on_train_start(self) -> None:
        if self._local_learning and (
            self.trainer.world_size != 1
            or self.trainer.accumulate_grad_batches != 1
            or self.trainer.precision not in ("32-true", 32, "32")
            or not self.automatic_optimization
        ):
            raise ValueError(
                "Local learning requires one FP32 device, automatic optimization "
                "and one batch per optimizer step."
            )

    def training_step(self, batch: Any, batch_idx: int) -> Tensor | None:
        if not self._local_learning:
            return self._training_loss(batch, batch_idx)
        from emperor.neuron import LocalLearningBatch

        self.local_feedback_metrics.clear()
        if isinstance(batch, (list, tuple)):
            if not batch:
                raise ValueError("Local learning requires a nonempty training batch.")
            inputs = cast(list[object] | tuple[object, ...], batch)[0]
        else:
            inputs = getattr(batch, "images", batch)
        if isinstance(inputs, Tensor) and not inputs.size(0):
            raise ValueError("Local learning requires a nonempty training batch.")
        with LocalLearningBatch.capture() as feedback:
            task = self._training_loss(batch, batch_idx)
            local = feedback.loss()
            self.local_feedback_metrics.update(feedback.metrics)
        if self._trainer is not None and self.trainer.loggers:
            self.log_dict(
                {
                    f"train_step/local/{key}": value
                    for key, value in self.local_feedback_metrics.items()
                },
                on_step=True,
                on_epoch=False,
            )
        loss = task if local is None else task + local
        return loss if loss.requires_grad else None

    @abstractmethod
    def _training_loss(self, batch: Any, batch_idx: int) -> Tensor: ...
