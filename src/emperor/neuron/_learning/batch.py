from __future__ import annotations

from collections.abc import Generator, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor, nn

    from emperor.neuron._config import NeuronClusterConfig
    from emperor.neuron._neuron.core import Neuron

    from .scope import LocalLearningPass


class LocalLearningBatch:
    _active: ContextVar[LocalLearningBatch | None] = ContextVar(
        "local_learning_batch", default=None
    )

    def __init__(self) -> None:
        self._route: LocalLearningPass | None = None
        self.metrics: dict[str, Tensor] = {}
        self._receivers: set[Neuron] = set()
        self.supervised_rows: Tensor | None = None
        self._token = object()

    @classmethod
    def exit_supervision(cls) -> Tensor | None:
        batch = cls._active.get()
        return batch.supervised_rows if batch is not None else None

    @classmethod
    def is_active(cls) -> bool:
        return cls._active.get() is not None

    @classmethod
    def enlist(cls, neuron: Neuron) -> object:
        batch = cls._active.get()
        if batch is None:
            raise RuntimeError("Per-visit updates require a local training batch.")
        if batch._route is not None:
            raise RuntimeError("Local learning requires a single cluster pass.")
        batch._receivers.add(neuron)
        return batch._token

    @staticmethod
    def outer_parameters(module: nn.Module) -> Iterator[nn.Parameter]:
        from emperor.neuron._update import VisitOptimizer

        private = VisitOptimizer.private_ids(module)
        return (p for p in module.parameters() if id(p) not in private)

    def supervise(self) -> int:
        try:
            steps = 0
            for neuron in self._receivers:
                assert neuron.updates is not None
                steps += neuron.updates.supervise(neuron)
        except BaseException:
            self.abort()
            raise
        return steps

    def abort(self) -> None:
        for neuron in self._receivers:
            assert neuron.updates is not None
            neuron.updates.abort()
        self._receivers.clear()

    @staticmethod
    def require_closed(module: nn.Module) -> None:
        from emperor.neuron._update import VisitOptimizer

        for owner in module.modules():
            if isinstance(owner, VisitOptimizer):
                owner.require_closed()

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
        except BaseException:
            batch.abort()
            raise
        finally:
            cls._active.reset(token)
            batch.supervised_rows = None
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
