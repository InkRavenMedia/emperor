from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor

    from emperor.neuron._config import NeuronClusterConfig

    from .scope import LocalLearningPass


class LocalLearningBatch:
    _active: ContextVar[LocalLearningBatch | None] = ContextVar(
        "local_learning_batch", default=None
    )

    def __init__(self) -> None:
        self._route: LocalLearningPass | None = None
        self.metrics: dict[str, Tensor] = {}

    @staticmethod
    def cluster_for(config: object) -> NeuronClusterConfig | None:
        from emperor.neuron._config import NeuronClusterConfig

        stages = getattr(config, "experiment_config", None)
        stage = getattr(stages, "model_config", None)
        for cluster in (
            getattr(stages, "encoder_config", None),
            getattr(stage, "cluster_config", None),
        ):
            if (
                isinstance(cluster, NeuronClusterConfig)
                and cluster.learning_config is not None
            ):
                return cluster
        return None

    @classmethod
    @contextmanager
    def capture(cls) -> Generator[LocalLearningBatch, None, None]:
        batch = cls()
        token = cls._active.set(batch)
        try:
            yield batch
        finally:
            cls._active.reset(token)
            if batch._route is not None:
                batch._route.clear()
                batch._route = None

    @classmethod
    def collect(cls, route: LocalLearningPass) -> bool:
        batch = cls._active.get()
        if batch is None:
            return False
        if batch._route is not None:
            raise RuntimeError("Local learning requires a single cluster pass.")
        batch._route = route
        return True

    def loss(self) -> Tensor | None:
        if self._route is None:
            raise RuntimeError("Expected local feedback from the training forward.")
        route, self._route = self._route, None
        return route.resolve(self.metrics)
