from __future__ import annotations

from collections.abc import Callable, MutableMapping
from dataclasses import dataclass
from typing import Protocol, cast

import torch
from torch import nn
from torch.optim import Optimizer


class ConditionalDDPStrategyAdapter:
    """Own Lightning DDP capability detection, validation, and configuration.

    Neuron supports a Lightning ``DDPStrategy`` when it exposes the effective
    PyTorch DDP options as a mutable mapping. Unknown layouts fail closed before
    any option is changed.
    """

    @classmethod
    def configure(cls, strategy: object) -> None:
        """Require unused-parameter discovery for conditional routes."""

        from lightning.pytorch.strategies import DDPStrategy

        if not isinstance(strategy, DDPStrategy):
            return
        ddp_options = cls.__ddp_options(strategy)
        cls.__validate_options(ddp_options)
        ddp_options["find_unused_parameters"] = True

    @staticmethod
    def __ddp_options(strategy: object) -> MutableMapping[str, object]:
        missing = object()
        ddp_options: object = getattr(strategy, "_ddp_kwargs", missing)
        if ddp_options is missing:
            raise RuntimeError(
                "The installed Lightning DDPStrategy does not expose the DDP "
                "configuration required by NeuronCluster conditional routing."
            )
        if not isinstance(ddp_options, MutableMapping):
            raise RuntimeError(
                "The installed Lightning DDPStrategy does not expose the DDP "
                "configuration as a mutable mapping required by NeuronCluster "
                "conditional routing."
            )
        return cast(MutableMapping[str, object], ddp_options)

    @staticmethod
    def __validate_options(ddp_options: MutableMapping[str, object]) -> None:
        if ddp_options.get("static_graph") is True:
            raise RuntimeError(
                "NeuronCluster conditional routing, growth, and pruning require "
                "static_graph=False under DDP because the set of used parameters "
                "can change between batches."
            )
        if ddp_options.get("skip_all_reduce_unused_params") is True:
            raise RuntimeError(
                "NeuronCluster conditional routing requires "
                "skip_all_reduce_unused_params=False under DDP because unused "
                "parameters can differ between batches and ranks."
            )
        if ddp_options.get("find_unused_parameters") is False:
            raise RuntimeError(
                "NeuronCluster conditional routing requires "
                "find_unused_parameters=True under DDP; explicitly disabling it "
                "causes repeated backward passes to fail when routes skip neurons."
            )


class _GradientCollectives(Protocol):
    """Synchronous subset of the untyped torch.distributed collectives."""

    all_gather_object: Callable[[list[object], object], None]

    all_reduce: Callable[[torch.Tensor], None]


_collectives = cast(_GradientCollectives, torch.distributed)


@dataclass(frozen=True)
class PostWrapGradientReducer:
    """Reduce newly registered parameters in the same order on every rank."""

    world_size: int

    @classmethod
    def average(
        cls,
        module: nn.Module,
        optimizer: Optimizer,
        parameter_ids: set[int],
    ) -> None:
        """Average gradients for parameters registered after DDP wrapped the model."""

        if (
            not torch.distributed.is_available()
            or not torch.distributed.is_initialized()
        ):
            return
        world_size = torch.distributed.get_world_size()
        if world_size <= 1:
            return
        reducer = cls(world_size)
        optimizer_parameter_ids = {
            id(parameter)
            for group in optimizer.param_groups
            for parameter in group["params"]
        }
        named_parameters = [
            (name, parameter)
            for name, parameter in module.named_parameters()
            if id(parameter) in parameter_ids
            and id(parameter) in optimizer_parameter_ids
        ]
        reducer.__validate_manifest(named_parameters)
        for _, parameter in named_parameters:
            reducer.average_gradient(parameter)

    def __validate_manifest(
        self, named_parameters: list[tuple[str, nn.Parameter]]
    ) -> None:
        manifest = [
            (
                name,
                tuple(parameter.shape),
                str(parameter.dtype),
                parameter.device.type,
                parameter.requires_grad,
            )
            for name, parameter in named_parameters
        ]
        rank_manifests: list[object] = [None] * self.world_size
        # Every rank participates even if its selected set is empty. Detect divergent
        # roles/layouts before differently shaped parameter collectives can hang.
        _collectives.all_gather_object(rank_manifests, manifest)
        if any(rank_manifest != manifest for rank_manifest in rank_manifests):
            raise RuntimeError(
                "Distributed Neuron post-wrap parameter manifests differ across ranks; "
                "ordered roles, shapes, dtypes and trainability must agree."
            )

    def average_gradient(self, parameter: nn.Parameter) -> None:
        gradient = parameter.grad
        sparse_gradient_rank_count = torch.tensor(
            int(gradient is not None and gradient.is_sparse),
            dtype=torch.int64,
            device=parameter.device,
        )
        _collectives.all_reduce(sparse_gradient_rank_count)
        if int(sparse_gradient_rank_count.item()) > 0:
            raise RuntimeError(
                "Distributed Neuron growth does not support sparse gradients."
            )
        gradient_rank_count = torch.tensor(
            int(gradient is not None),
            dtype=torch.int64,
            device=parameter.device,
        )
        _collectives.all_reduce(gradient_rank_count)
        if int(gradient_rank_count.item()) == 0:
            return
        # Collectives combine storage in physical order. The same logical elements
        # must occupy the same offsets even when local gradients have different strides.
        averaged_gradient = (
            torch.zeros_like(parameter, memory_format=torch.contiguous_format)
            if gradient is None
            else gradient.detach().clone(memory_format=torch.contiguous_format)
        )
        averaged_gradient.div_(self.world_size)
        _collectives.all_reduce(averaged_gradient)
        if gradient is None:
            parameter.grad = averaged_gradient
        else:
            gradient.copy_(averaged_gradient)
