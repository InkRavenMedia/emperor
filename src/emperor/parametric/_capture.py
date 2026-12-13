"""Reversible per-layer observations for the parametric monitor."""

from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial
from typing import Literal, cast

import torch
from torch import Tensor
from torch.nn import Module

from emperor.monitoring import MonitorMethodBindings

ParametricSlot = Literal["weight", "bias"]


@dataclass(frozen=True)
class RouterSample:
    probabilities: Tensor | None
    indices: Tensor | None
    auxiliary_loss: Tensor | None

    @classmethod
    def from_output(cls, output: object) -> RouterSample | None:
        if not isinstance(output, tuple) or len(cast(tuple[object, ...], output)) != 4:
            return None
        probabilities, indices, _, loss = cast(
            tuple[object, object, object, object], output
        )
        return cls(
            probabilities.detach() if torch.is_tensor(probabilities) else None,
            indices.detach() if torch.is_tensor(indices) else None,
            loss.detach() if torch.is_tensor(loss) else None,
        )


@dataclass
class ParametricObservation:
    """Only detached facts from the current forward call."""

    generated_weights: Tensor | None = None
    generated_bias: Tensor | None = None
    skip_mask: Tensor | None = None
    auxiliary_loss: Tensor | None = None
    affine_input: Tensor | None = None
    affine_output: Tensor | None = None
    weight_sample: RouterSample | None = None
    bias_sample: RouterSample | None = None

    def record_generated_parameters(self, output: object) -> None:
        if not isinstance(output, tuple) or len(cast(tuple[object, ...], output)) != 4:
            return
        weights, bias, skip_mask, loss = cast(
            tuple[object, object, object, object], output
        )
        if torch.is_tensor(weights):
            self.generated_weights = weights.detach()
        if torch.is_tensor(bias):
            self.generated_bias = bias.detach()
        if torch.is_tensor(skip_mask):
            self.skip_mask = skip_mask.detach()
        if torch.is_tensor(loss):
            self.auxiliary_loss = loss.detach()

    def record_affine(self, inputs: object, output: object) -> None:
        if torch.is_tensor(inputs):
            self.affine_input = inputs.detach()
        if torch.is_tensor(output):
            self.affine_output = output.detach()

    def set_sample(self, slot: ParametricSlot, sample: RouterSample) -> None:
        if slot == "weight":
            self.weight_sample = sample
        else:
            self.bias_sample = sample

    def sample_for(self, slot: ParametricSlot) -> RouterSample | None:
        return self.weight_sample if slot == "weight" else self.bias_sample


class ParametricLayerCapture:
    """Bind the layer's generation, affine and router calls to its active forward."""

    def __init__(
        self,
        layer: Module,
        should_sample: Callable[[], bool],
        emit: Callable[[ParametricObservation], None],
    ) -> None:
        self.layer = layer
        self._should_sample = should_sample
        self._emit = emit
        self._active: ContextVar[ParametricObservation | None] = ContextVar(
            "parametric_observation", default=None
        )
        self.bindings = MonitorMethodBindings(layer)

    @property
    def active(self) -> ParametricObservation | None:
        return self._active.get()

    def install(self) -> None:
        if self.bindings.names:
            return
        try:
            self.bindings.observe("forward", self.__forward)
            self.bindings.observe("_generate_parameters", self.__generate_parameters)
            self.bindings.observe(
                "_compute_affine_transformation_callback", self.__affine
            )
            self.__observe_sampler("_sample_weight_probabilities_and_indices", "weight")
            self.__observe_sampler("_sample_bias_probabilities_and_indices", "bias")
        except Exception:
            self.bindings.restore()
            raise

    def __observe_sampler(self, name: str, slot: ParametricSlot) -> None:
        if hasattr(self.layer, name):
            self.bindings.observe(name, partial(self.__sample, slot))

    @contextmanager
    def observe(self) -> Generator[ParametricObservation | None, None, None]:
        # A skipped nested call must not contribute facts to the outer call.
        observation = ParametricObservation() if self._should_sample() else None
        token = self._active.set(observation)
        try:
            yield observation
        finally:
            self._active.reset(token)

    def __forward(
        self, original: Callable[..., object], /, *args: object, **kwargs: object
    ) -> object:
        with self.observe() as observation:
            output = original(*args, **kwargs)
            if observation is not None:
                self._emit(observation)
            return output

    def __generate_parameters(
        self, original: Callable[..., object], /, *args: object, **kwargs: object
    ) -> object:
        output = original(*args, **kwargs)
        observation = self.active
        if observation is not None:
            observation.record_generated_parameters(output)
        return output

    def __affine(
        self, original: Callable[..., object], /, *args: object, **kwargs: object
    ) -> object:
        output = original(*args, **kwargs)
        observation = self.active
        if observation is not None:
            inputs = args[2] if len(args) > 2 else kwargs.get("input")
            observation.record_affine(inputs, output)
        return output

    def __sample(
        self,
        slot: ParametricSlot,
        original: Callable[..., object],
        /,
        *args: object,
        **kwargs: object,
    ) -> object:
        output = original(*args, **kwargs)
        observation = self.active
        if observation is not None:
            sample = RouterSample.from_output(output)
            if sample is not None:
                observation.set_sample(slot, sample)
        return output
