from __future__ import annotations

from collections.abc import Callable, MutableMapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, cast

import torch
from torch import nn
from torch.optim import Optimizer

if TYPE_CHECKING:
    from emperor.neuron._cluster.routing.state import IndexRows


class ConditionalDDPStrategyAdapter:
    @classmethod
    def configure(cls, strategy: object) -> None:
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
    all_gather_object: Callable[[list[object], object], None]

    all_reduce: Callable[[torch.Tensor], None]


_collectives = cast(_GradientCollectives, torch.distributed)


@dataclass(frozen=True)
class PostWrapGradientReducer:
    world_size: int

    @classmethod
    def average(
        cls,
        module: nn.Module,
        optimizer: Optimizer,
        parameter_ids: set[int],
    ) -> None:
        if (
            not torch.distributed.is_available()
            or not torch.distributed.is_initialized()
        ):
            return
        world_size = torch.distributed.get_world_size()
        if world_size <= 1:
            return
        reducer = cls(world_size)
        if not parameter_ids:
            # A different rank may still have parameters added after DDP setup.
            reducer.__validate_manifest([])
            return
        optimizer_parameter_ids = {
            id(parameter)
            for group in optimizer.param_groups
            for parameter in group["params"]
            if id(parameter) in parameter_ids
        }
        named_parameters: list[tuple[str, nn.Parameter]] = []
        gradients: list[torch.Tensor] | None = []
        for name, parameter in module.named_parameters():
            if id(parameter) in optimizer_parameter_ids:
                named_parameters.append((name, parameter))
            gradient = parameter.grad
            if gradient is None or gradients is None:
                continue
            if gradient.layout == torch.strided:
                gradients.append(gradient)
            elif gradient.is_sparse and gradient.is_coalesced():
                gradients.extend((gradient.indices(), gradient.values()))
            else:
                # Coalescing an embedding gradient can copy its values and
                # hide shared storage. Keep every result independent when
                # the original addresses are inaccessible.
                gradients = None
        reducer.__validate_manifest(named_parameters)
        if named_parameters:
            parameters = [parameter for _, parameter in named_parameters]
            reducer.__average_parameters(parameters, gradients)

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
        _collectives.all_gather_object(rank_manifests, manifest)
        if any(rank_manifest != manifest for rank_manifest in rank_manifests):
            raise RuntimeError(
                "Distributed Neuron post-wrap parameter manifests differ across ranks; "
                "ordered roles, shapes, dtypes and trainability must agree."
            )

    def average_gradient(self, parameter: nn.Parameter) -> None:
        gradient = parameter.grad
        gradients = [] if gradient is None or gradient.is_sparse else [gradient]
        self.__average_parameters([parameter], gradients)

    @staticmethod
    def __overlapping_gradients(gradients: list[torch.Tensor]) -> set[int]:
        # Stack backward can give different leaves the same gradient storage,
        # including a leaf owned by DDP or another optimizer. Keep disjoint
        # bucket views in place and conservatively isolate strided overlaps.
        overlapping: set[int] = set()
        previous_end = 0
        previous = None
        gradients.sort(key=torch.Tensor.data_ptr)
        for gradient in gradients:
            start = gradient.data_ptr()
            if gradient.is_contiguous():
                end = start + gradient.nbytes
            else:
                span, shared = PostWrapGradientReducer.__strided_span(gradient)
                end = start + span
                if shared:
                    overlapping.add(id(gradient))
            if start < previous_end:
                overlapping.update((id(previous), id(gradient)))
            if end > previous_end:
                previous_end, previous = end, gradient
        return overlapping

    @staticmethod
    def __strided_span(gradient: torch.Tensor) -> tuple[int, bool]:
        # A non-singleton dimension must start beyond the earlier dimensions'
        # entire span. Expanded and sliding-window views can violate this even
        # when the overall span exceeds the number of logical elements.
        span = 1
        shared = False
        for stride, size in sorted(zip(gradient.stride(), gradient.shape, strict=True)):
            if size > 1:
                shared |= stride < span
                span += (size - 1) * stride
        return span * gradient.element_size(), shared

    def __average_parameters(
        self, parameters: list[nn.Parameter], gradients: list[torch.Tensor] | None
    ) -> None:
        # Ranks agreed on the parameter order. Count sparse, dense and
        # native-range contributions together before reducing any gradients.
        counts = torch.zeros(
            (len(parameters), 3), dtype=torch.int64, device=parameters[0].device
        )
        has_local_gradient = False
        for index, parameter in enumerate(parameters):
            gradient = parameter.grad
            if gradient is None:
                continue
            if gradient.layout != torch.strided:
                counts[index, 0] = 1
            else:
                has_local_gradient = True
                counts[index, 1] = 1
                counts[index, 2] = self.__fits_native_mean(gradient.detach())
        _collectives.all_reduce(counts)
        contributions = cast("IndexRows[list[list[int]]]", counts).tolist()
        if any(sparse for sparse, _, _ in contributions):
            raise RuntimeError(
                "Distributed Neuron growth does not support sparse gradients."
            )
        independent: set[int] = (
            self.__overlapping_gradients(gradients)
            if has_local_gradient and gradients is not None
            else set()
        )
        for parameter, (_, active, ordinary) in zip(
            parameters, contributions, strict=True
        ):
            if active:
                self.__reduce_gradient(
                    parameter,
                    extend_range=ordinary != active,
                    independent=gradients is None or id(parameter.grad) in independent,
                )

    @property
    def __power_of_two(self) -> bool:
        return self.world_size.bit_count() == 1

    def __fits_native_mean(self, values: torch.Tensor) -> torch.Tensor:
        if not values.numel():
            return values.new_ones((), dtype=torch.bool)
        if values.is_complex():
            values = torch.view_as_real(values.resolve_conj())
        limits = torch.finfo(values.dtype)
        if self.__power_of_two:
            # Binary scaling is exact for normal results. Summing first
            # preserves the smallest inputs and needs just a range check.
            low, high = torch.aminmax(values)
            bound = limits.max / self.world_size
            return (low >= -bound) & (high <= bound)

        # Preserve the existing rounding order for non-binary divisors.
        magnitude = values.abs()
        magnitude.masked_fill_(magnitude == 0, 1)
        smallest, largest = torch.aminmax(magnitude)
        return (smallest >= limits.tiny * self.world_size) & (largest <= limits.max / 2)

    def __reduce_gradient(
        self, parameter: nn.Parameter, *, extend_range: bool, independent: bool
    ) -> None:
        gradient = parameter.grad
        values = (
            torch.zeros_like(parameter, memory_format=torch.contiguous_format)
            if gradient is None
            else gradient.detach().clone(memory_format=torch.contiguous_format)
        )
        destination = values if gradient is None or independent else gradient.detach()
        if extend_range:
            components = torch.view_as_real(values) if values.is_complex() else values
            self.__extended_mean(components)
            destination.copy_(values)
        elif self.__power_of_two:
            _collectives.all_reduce(values)
            torch.div(values, self.world_size, out=destination)
        else:
            values.div_(self.world_size)
            _collectives.all_reduce(values)
            destination.copy_(values)
        if gradient is None or independent:
            parameter.grad = destination

    def __extended_mean(self, values: torch.Tensor) -> None:
        if values.dtype != torch.float64:
            # BF16 already spans the FP32 exponent range.
            dtype = torch.float32 if values.dtype == torch.float16 else torch.float64
            total = values.to(dtype)
            _collectives.all_reduce(total)
            values.copy_(total.div_(self.world_size))
            return

        # FP64 has no wider native dtype. Reduce two copies together. The
        # original preserves tiny differences after cancellation. A binary
        # divisor leaves headroom wherever the original sum overflowed.
        divisor = 1 << self.world_size.bit_length()
        totals = torch.stack((values, values / divisor))
        _collectives.all_reduce(totals)
        total, scaled = totals.unbind()
        ordinary = total.div_(self.world_size)
        fallback = scaled.div_(self.world_size / divisor)
        values.copy_(torch.where(ordinary.isfinite(), ordinary, fallback))
