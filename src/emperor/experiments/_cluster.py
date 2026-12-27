from __future__ import annotations

from abc import abstractmethod
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor
from torch.nn import Parameter

from emperor.experiments._optimization import ExperimentModule
from emperor.experiments._validation import ClusterExperimentValidator

if TYPE_CHECKING:
    from lightning.pytorch.core.optimizer import LightningOptimizer
    from torch.optim import Optimizer

    from emperor.neuron import LocalLearningBatch


class ClusterExperiment(ExperimentModule):
    VALIDATOR = ClusterExperimentValidator

    def __init__(self, config: object) -> None:
        super().__init__()
        from emperor.neuron import LocalLearningBatch, NeuronUpdateOptions

        cluster = LocalLearningBatch.cluster_for(config)
        self._local_learning = cluster is not None
        self._per_visit = (
            cluster is not None
            and cluster.learning_config is not None
            and cluster.learning_config.update_option is NeuronUpdateOptions.PER_VISIT
        )
        self._pending_updates: LocalLearningBatch | None = None
        self._outer_step_active = False
        self.local_feedback_metrics: dict[str, Tensor] = {}

    def _outer_parameters(self) -> Iterator[Parameter]:
        if not self._per_visit:
            return self.parameters()
        from emperor.neuron import LocalLearningBatch

        return LocalLearningBatch.outer_parameters(self)

    def on_train_start(self) -> None:
        if self._local_learning:
            self.VALIDATOR.validate_local_training_settings(self)

    def training_step(self, batch: Any, batch_idx: int) -> Tensor | None:
        if not self._local_learning or (
            self._per_visit and (not self.training or not torch.is_grad_enabled())
        ):
            return self._training_loss(batch, batch_idx)
        from emperor.neuron import LocalLearningBatch

        self.local_feedback_metrics.clear()
        self.VALIDATOR.validate_local_training_batch(batch)
        if self._pending_updates is not None:
            LocalLearningBatch.require_closed(self)
            self._pending_updates = None
        with LocalLearningBatch.capture() as feedback:
            if self._per_visit:
                self._pending_updates = feedback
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
        if self._per_visit and not loss.requires_grad:
            self.on_after_backward()
        return loss if loss.requires_grad else None

    def on_after_backward(self) -> None:
        if self._pending_updates is None:
            return
        steps = self._pending_updates.supervise()
        if not self._outer_step_active:
            self._pending_updates = None
        count = torch.tensor(steps, device=self.device)
        self.local_feedback_metrics["supervised_steps"] = count
        if self._trainer is not None and self.trainer.loggers:
            self.log(
                "train_step/local/supervised_steps", count, on_step=True, on_epoch=False
            )

    def optimizer_step(
        self,
        epoch: int,
        batch_idx: int,
        optimizer: Optimizer | LightningOptimizer,
        optimizer_closure: Callable[[], Any] | None = None,
    ) -> None:
        if not self._per_visit:
            return super().optimizer_step(
                epoch, batch_idx, optimizer, optimizer_closure
            )
        self._outer_step_active = True
        try:
            super().optimizer_step(epoch, batch_idx, optimizer, optimizer_closure)
            self._pending_updates = None
        except BaseException:
            if self._pending_updates is not None:
                self._pending_updates.abort()
            raise
        finally:
            self._outer_step_active = False

    @abstractmethod
    def _training_loss(self, batch: Any, batch_idx: int) -> Tensor: ...
