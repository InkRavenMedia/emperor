from __future__ import annotations

import math
from typing import TYPE_CHECKING, TypeGuard, cast

import torch
from torch import Tensor, nn
from torch.optim import Optimizer

from emperor.nn import GradientNorm

from .config import NeuronOptimizerOptions, VisitOptimizerConfig

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from typing import Protocol

    from emperor.neuron._neuron.core import Neuron

    class _CheckpointHooks(Protocol):
        def register_load_state_dict_post_hook(
            self, hook: Callable[..., None]
        ) -> object: ...
        def register_state_dict_post_hook(
            self, hook: Callable[..., None]
        ) -> object: ...


class VisitOptimizer(nn.Module):
    _PRIVATE = ("nucleus.", "sequence_compressor.", "feedback.")
    _completed_batch: object | None = None

    def __init__(self, neuron: Neuron, config: VisitOptimizerConfig) -> None:
        super().__init__()
        self.cfg = config
        self.optimizer: Optimizer | None = None
        self.visits = self.local_steps = self.supervised_steps = 0
        self._batch: object | None = None
        self._failed = False
        self._load_errors: list[str] = []
        self._owned: dict[str, nn.Parameter] = {}
        self._placement: tuple[tuple[torch.device, torch.dtype], ...] = ()
        self._restored: dict[str, dict[str, Tensor]] = {}
        self.install_hooks(neuron)

    @classmethod
    def install_hooks(cls, neuron: Neuron) -> None:
        # Static hooks follow the current optimizer across learning reinitialization.
        hooks = cast("_CheckpointHooks", neuron)
        loaders: dict[int, object] = getattr(neuron, "_load_state_dict_post_hooks", {})
        if all(hook is not cls.restore for hook in loaders.values()):
            hooks.register_load_state_dict_post_hook(cls.restore)
        savers: dict[int, object] = getattr(neuron, "_state_dict_hooks", {})
        if all(hook is not cls.filter_checkpoint for hook in savers.values()):
            hooks.register_state_dict_post_hook(cls.filter_checkpoint)

    @classmethod
    def owned(cls, neuron: Neuron) -> dict[str, nn.Parameter]:
        return {
            name: parameter
            for name, parameter in neuron.named_parameters()
            if name.startswith(cls._PRIVATE)
        }

    @classmethod
    def private_ids(cls, module: nn.Module) -> set[int]:
        from emperor.neuron._neuron.core import Neuron

        owners: dict[int, Neuron] = {}
        private_names: set[str] = set()
        modules = cast(
            "Iterator[tuple[str, nn.Module]]",
            module.named_modules(remove_duplicate=False),
        )
        for path, child in modules:
            if not isinstance(child, Neuron) or child.updates is None:
                continue
            prefix = path + "." if path else ""
            for name, parameter in child.named_parameters(remove_duplicate=False):
                if not name.startswith(cls._PRIVATE):
                    continue
                if owners.setdefault(id(parameter), child) is not child:
                    raise ValueError(
                        "A private parameter cannot belong to two Neurons."
                    )
                private_names.add(prefix + name)
        if not owners:
            return set()
        for name, parameter in module.named_parameters(remove_duplicate=False):
            if id(parameter) in owners and name not in private_names:
                raise ValueError("A private parameter cannot also have an outer role.")
        return set(owners)

    def require_closed(self) -> None:
        if self._failed or self._load_errors:
            raise RuntimeError("Partial Neuron update. Restore a clean checkpoint.")
        if self._batch is not None:
            raise RuntimeError(
                "Unfinished Neuron update. Complete supervised backward or "
                "restore a clean checkpoint before continuing."
            )

    def belongs_to(self, batch: object) -> bool:
        # An outer optimizer failure can still invalidate a supervised visit.
        return self._batch is batch or self._completed_batch is batch

    def abort(self) -> None:
        self._failed = True
        self.__clear_gradients()

    def visit(self, neuron: Neuron, objective: Tensor | None) -> Tensor | None:
        from emperor.neuron._learning.batch import LocalLearningBatch

        batch = LocalLearningBatch.enlist(neuron)
        if self._batch is not batch:
            self.require_closed()
            self._completed_batch = None
            self._batch = batch
            self.__bind(neuron)
        self.visits += 1
        if objective is None or not objective.requires_grad:
            return None
        trainable = [p for p in self._owned.values() if p.requires_grad]
        if not trainable:
            return None
        try:
            torch.autograd.backward(objective, inputs=trainable, retain_graph=True)
            norm = self.__step()
            if norm is not None:
                self.local_steps += 1
            return norm
        finally:
            self.__clear_gradients()

    def supervise(self, neuron: Neuron) -> bool:
        if self._failed:
            self.require_closed()
        if self._batch is None:
            return False
        if neuron.updates is not self:
            raise RuntimeError("Cannot supervise another Neuron's parameters.")
        try:
            stepped = self.__step() is not None
            if stepped:
                self.supervised_steps += 1
            self._completed_batch = self._batch
            self._batch = None
            return stepped
        except BaseException:
            self._failed = True
            raise
        finally:
            self.__clear_gradients()

    def __step(self) -> Tensor | None:
        active = [p for p in self._owned.values() if p.grad is not None]
        if not active:
            return None
        if self.optimizer is None:
            self.optimizer = self.cfg.build(tuple(self._owned.values()))
        step = self.local_steps + self.supervised_steps + 1
        self.optimizer.param_groups[0]["lr"] = self.cfg.rate(step)
        limit = self.cfg.gradient_clip_val
        if limit:
            norm = GradientNorm.clip(active, limit)
        else:
            norm = GradientNorm.measure(p.grad for p in active)
        self.optimizer.step()
        return norm.detach()

    def __clear_gradients(self) -> None:
        if self.optimizer is not None:
            self.optimizer.zero_grad(set_to_none=True)
        else:
            for parameter in self._owned.values():
                parameter.grad = None

    def __bind(self, neuron: Neuron) -> None:
        owned = self.owned(neuron)
        placement = tuple((p.device, p.dtype) for p in owned.values())
        if self.optimizer is not None and (
            placement != self._placement
            or any(
                owned.get(name) is not parameter
                for name, parameter in self._owned.items()
            )
        ):
            self._restored = self.__moments()
            self.optimizer = None
        self._placement = placement
        self._owned = owned
        if self._restored:
            for name in self.__retired(self._restored, owned):
                del self._restored[name]
        if self._restored:
            optimizer = self.cfg.build(tuple(owned.values()))
            for name, moments in self._restored.items():
                parameter = owned[name]
                mean = moments["exp_avg"].to(parameter, copy=True)
                variance = moments["exp_avg_sq"].to(parameter, copy=True)
                # The model can change precision after loading but before its
                # first visit. Only the binding dtype determines conversion loss.
                if mean.dtype != moments["exp_avg"].dtype:
                    self.__check_moments(name, mean, variance)
                optimizer.state[parameter] = {
                    "step": moments["step"].cpu().clone(),
                    "exp_avg": mean,
                    "exp_avg_sq": variance,
                }
            self.optimizer = optimizer
            self._restored = {}
        self.__clear_gradients()

    def __moments(self) -> dict[str, dict[str, Tensor]]:
        if self.optimizer is None:
            return self._restored
        return {
            name: cast(dict[str, Tensor], state)
            for name, parameter in self._owned.items()
            if (state := self.optimizer.state.get(parameter))
        }

    @staticmethod
    def __retired(
        moments: dict[str, dict[str, Tensor]], owned: dict[str, nn.Parameter]
    ) -> set[str]:
        return {
            name
            for name, state in moments.items()
            if name not in owned or owned[name].shape != state["exp_avg"].shape
        }

    @staticmethod
    def filter_checkpoint(
        neuron: Neuron,
        destination: dict[str, Tensor],
        prefix: str,
        metadata: dict[str, object],
    ) -> None:
        # A child can be replaced between visits. Filter only the serialized
        # view so a temporary swap cannot consume live or pending moments.
        updates = neuron.updates
        if updates is None:
            return
        moments = updates.__moments()
        if not moments:
            return
        retired = updates.__retired(moments, updates.owned(neuron))
        # Even a finite gradient can overflow Adam's squared accumulator.
        # Never emit a checkpoint that cannot restore its surviving moments.
        for name, state in moments.items():
            if name not in retired:
                updates.__check_moments(name, state["exp_avg"], state["exp_avg_sq"])
        if retired:
            prefix += "updates."
            for name in retired:
                for slot in moments[name]:
                    del destination[f"{prefix}{name}.{slot}"]
            updates.__save_counts(destination, prefix, len(moments) - len(retired))

    def _save_to_state_dict(
        self, destination: dict[str, Tensor], prefix: str, keep_vars: bool
    ) -> None:
        self.require_closed()
        moments = self.__moments()
        self.__save_counts(destination, prefix, len(moments))
        for name, state in moments.items():
            for slot, value in state.items():
                destination[f"{prefix}{name}.{slot}"] = value

    def __save_counts(
        self, destination: dict[str, Tensor], prefix: str, size: int
    ) -> None:
        destination[prefix + "counts"] = torch.tensor(
            [self.visits, self.local_steps, self.supervised_steps, size],
            dtype=torch.long,
        )
        # The Neuron's schedule outlives individual parameters. Distinguish
        # retiring the final Adam slot from a checkpoint missing its moments.
        if (
            size == 0
            and self.local_steps + self.supervised_steps > 0
            and self.cfg.optimizer_option is not NeuronOptimizerOptions.SGD
        ):
            destination[prefix + "moments_retired"] = torch.tensor(True)

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Tensor],
        prefix: str,
        local_metadata: dict[str, object],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        self._load_errors = error_msgs
        self._failed = True
        counts = state_dict.get(prefix + "counts")
        if (
            not self.__materialized(counts)
            or counts.dtype != torch.long
            or counts.shape != (4,)
        ):
            raise RuntimeError(
                f"Missing or invalid Neuron update counters at {prefix}."
            )
        visits, local, supervised, size = (
            int(value) for value in counts.cpu().unbind()
        )
        retired = False
        moments: dict[str, dict[str, Tensor]] = {}
        for key, value in state_dict.items():
            if key == prefix + "counts":
                continue
            if not self.__materialized(value):
                raise RuntimeError(f"Invalid Neuron optimizer checkpoint at {key}.")
            if key == prefix + "moments_retired":
                if value.dtype != torch.bool or value.ndim or not bool(value):
                    raise RuntimeError(f"Invalid Neuron optimizer checkpoint at {key}.")
                retired = True
                continue
            name, _, slot = key[len(prefix) :].rpartition(".")
            moments.setdefault(name, {})[slot] = value.detach()
        adam = self.cfg.optimizer_option is not NeuronOptimizerOptions.SGD
        if (
            min(visits, local, supervised, size) < 0
            or max(local, supervised) > visits
            or len(moments) != size
            or (retired and size != 0)
            or (bool(moments) or retired) != (adam and local + supervised > 0)
        ):
            raise RuntimeError(f"Incompatible Neuron optimizer checkpoint at {prefix}.")
        self.visits, self.local_steps, self.supervised_steps = visits, local, supervised
        self.optimizer = None
        self._owned = {}
        self._restored = moments

    @staticmethod
    def __materialized(value: object) -> TypeGuard[Tensor]:
        return (
            isinstance(value, Tensor)
            and not nn.parameter.is_lazy(value)
            and value.layout is torch.strided
            and not value.is_meta
            and not value.is_nested
        )

    @staticmethod
    def restore(neuron: Neuron, result: object) -> None:
        if neuron.updates is not None:
            neuron.updates.__restore_moments(neuron)

    def __restore_moments(self, neuron: Neuron) -> None:
        owned = self.owned(neuron)
        incoming = self._restored
        self._restored = {}
        for name, state in incoming.items():
            if (
                name not in owned
                or state.keys() != {"step", "exp_avg", "exp_avg_sq"}
                or not self.__valid_step(state["step"])
                or state["exp_avg"].shape != owned[name].shape
                or state["exp_avg_sq"].shape != owned[name].shape
            ):
                raise RuntimeError(
                    f"Incompatible Neuron optimizer checkpoint for {name}."
                )
            self.__check_moments(name, state["exp_avg"], state["exp_avg_sq"])
        # Binding may be deferred until a later visit. Own the validated slots
        # before returning control to the checkpoint's caller.
        self._restored = {
            name: {slot: value.clone() for slot, value in state.items()}
            for name, state in incoming.items()
        }
        for parameter in owned.values():
            parameter.grad = None
        self._completed_batch = None
        self._batch = None
        self._failed = False

    @staticmethod
    def __check_moments(name: str, mean: Tensor, variance: Tensor) -> None:
        if (
            mean.dtype
            not in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
            or variance.dtype != mean.dtype
        ):
            raise RuntimeError(f"Incompatible Neuron optimizer checkpoint for {name}.")
        if not mean.numel():
            return
        # Extrema propagate NaNs and avoid masks the size of every Adam slot.
        lowest_mean, highest_mean = mean.aminmax()
        lowest_variance, highest_variance = variance.aminmax()
        if not (
            math.isfinite(lowest_mean.item())
            and math.isfinite(highest_mean.item())
            and lowest_variance.item() >= 0
            and math.isfinite(highest_variance.item())
        ):
            raise RuntimeError(f"Incompatible Neuron optimizer checkpoint for {name}.")

    def __valid_step(self, step: Tensor) -> bool:
        if step.ndim or step.dtype not in (torch.float32, torch.float64):
            return False
        value = float(step)
        return (
            value.is_integer() and 0 < value <= self.local_steps + self.supervised_steps
        )
