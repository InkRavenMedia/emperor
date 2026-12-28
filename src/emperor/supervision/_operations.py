"""Per-view tensor operations for an otherwise ordinary packed module traversal."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager, nullcontext
from typing import Any, cast
from weakref import WeakValueDictionary

import torch
from torch import Tensor
from torch.nn import functional as F
from torch.overrides import TorchFunctionMode

from emperor.supervision._context import SupervisionContext
from emperor.supervision._teacher import Reference
from emperor.supervision._validation.shape import DirectionalValidator


class ViewOperations(TorchFunctionMode):
    """Keep model control flow shared. Partition only primitives with distinct policies."""

    VALIDATOR = DirectionalValidator
    contractions = {
        "linear",
        "conv1d",
        "conv2d",
        "conv3d",
        "matmul",
        "__matmul__",
        "mm",
        "bmm",
        "einsum",
        "addmm",
        "baddbmm",
    }

    def __init__(
        self,
        scope: SupervisionContext,
        weights: list[dict[int, Tensor]],
        precision: list[bool],
        axis: int,
        inputs: Tensor,
        directional_path: str | None,
    ):
        self.scope = scope
        self.initial_rows = scope.rows
        self.weights = weights
        self.precision = precision
        self.axis = axis
        self.mixed = any(precision)
        self.parameters = {key for bank in weights for key in bank}
        self.directional_path = directional_path
        self.inputs = inputs
        self.predicates: dict[int, tuple[Tensor, Tensor]] = {}
        self.low: WeakValueDictionary[int, Tensor] = WeakValueDictionary()
        self.derived: dict[int, Tensor] = {}
        self.streams: dict[int, Tensor] = {}

    def low_precision(self, tensor: Tensor) -> bool:
        return id(tensor) in self.low

    def __torch_function__(
        self,
        func: Any,
        types: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        options = kwargs or {}
        if self.scope is not SupervisionContext.current() or not self.scope.batch_size:
            return func(*args, **options)
        if (
            self.directional_path is not None
            and args
            and func.__name__
            in (
                "__getitem__",
                "eq",
                "ne",
                "gt",
                "lt",
                "ge",
                "le",
                "any",
                "all",
                "item",
                "__bool__",
                "is_nonzero",
            )
            and (args[0] is self.inputs or id(args[0]) in self.predicates)
        ):
            return self.decision(func, args, options)
        if func is torch.multinomial and args and args[0].ndim == 2:
            groups = self.scope.row_groups(args[0].size(0))
            if groups is not None and groups.numel():
                parts: list[Tensor] = []
                positions: list[Tensor] = []
                for group in reversed(
                    cast(list[int], cast(Any, groups).unique().tolist())
                ):
                    rows = (groups == group).nonzero().flatten()
                    with (
                        self.private_stream(groups.device, group)
                        if group
                        else nullcontext()
                    ):
                        parts.append(func(args[0][rows], *args[1:], **options))
                    positions.append(rows)
                return torch.cat(parts)[torch.cat(positions).argsort()]
        if func in (F.dropout, torch.dropout, torch.randn_like, torch.rand_like):
            return self.random(func, args, options)
        embedding = (
            func is F.embedding
            and (args[3] if len(args) > 3 else options.get("max_norm")) is not None
        )
        weighted = self.parameters and any(
            id(a) in self.parameters for a in (*args, *options.values())
        )
        if self.mixed and args and id(args[0]) in self.low:
            if func.__name__ == "float":
                return args[0].clone()
            if func.__name__ in (
                "view",
                "transpose",
                "reshape",
                "permute",
                "flatten",
                "contiguous",
                "clone",
                "detach",
                "unsqueeze",
                "squeeze",
            ):
                value = func(*args, **options)
                self.low[id(value)] = value
                return value
            if func.__name__ in (
                "gelu",
                "relu",
                "silu",
                "sigmoid",
                "tanh",
                "rms_norm",
                "layer_norm",
                "leaky_relu",
                "elu",
                "mish",
                "softmax",
                "masked_fill",
                "mul",
            ):
                return self.grouped(func, args, options)
        if (
            not weighted
            and not embedding
            and func is not F.batch_norm
            and not (self.mixed and func.__name__ in self.contractions)
        ):
            return func(*args, **options)
        return self.grouped(func, args, options)

    def decision(
        self, func: Any, args: tuple[Any, ...], options: dict[str, Any]
    ) -> Any:
        """Check Python predicates on the original input without replaying the encoder."""
        name = func.__name__
        x = args[0]
        if name in ("__bool__", "item", "is_nonzero") and id(x) in self.predicates:
            assert self.directional_path is not None
            self.VALIDATOR.validate_decision(
                self.predicates[id(x)][1], self.directional_path
            )
        result = func(*args, **options)
        if not isinstance(result, Tensor):
            return result
        if x is self.inputs:
            if (
                name == "__getitem__"
                and not result.ndim
                and isinstance(args[1], tuple)
                and all(isinstance(i, int) for i in cast(tuple[Any, ...], args[1]))
            ):
                values = x.unflatten(self.axis, (-1, self.scope.batch_size)).movedim(
                    self.axis, 0
                )
                decisions = values[(slice(None), *args[1])]
            elif (
                name in ("eq", "ne", "gt", "lt", "ge", "le") and result.shape == x.shape
            ):
                decisions = result.movedim(self.axis, 0).reshape(
                    -1, self.scope.batch_size, *result.movedim(self.axis, 0).shape[1:]
                )
            else:
                return result
        else:
            values = self.predicates[id(x)][1]
            if name in ("all", "any") and not result.ndim:
                decisions = func(values.flatten(1), dim=1)
            elif name in ("eq", "ne", "gt", "lt", "ge", "le") and not result.ndim:
                decisions = func(values, *args[1:], **options)
            else:
                return result
        self.predicates[id(result)] = (result, decisions)
        return result

    def sample(
        self,
        func: Any,
        args: tuple[Any, ...],
        options: dict[str, Any],
        axis: int,
        count: int,
        compressed: bool,
    ) -> Tensor:
        x = args[0].narrow(axis, 0, count)
        template = x
        dimensions = self.scope.slot_dimensions
        if compressed and dimensions is not None:
            length, width = dimensions
            if x.ndim == 3 and x.size(1) == length:
                template = x[:, :width]
                if self.scope.attention_dropout:
                    template = template[:, :, :width]
            elif (
                x.ndim == 2
                and self.scope.layout
                and self.scope.layout.selected is None
                and count % length == 0
            ):
                template = x[: count // length * width]
        if func in (F.dropout, torch.dropout):
            p = args[1] if len(args) > 1 else options.get("p", 0.5)
            sample = F.dropout(torch.ones_like(template), p)
        else:
            sample = func(template, *args[1:], **options)
        if template.shape == x.shape:
            return sample
        if (
            x.ndim == 2
            and dimensions
            and self.scope.layout
            and self.scope.layout.batch_first
        ):
            length, width = dimensions
            return F.pad(
                sample.reshape(-1, width, x.size(1)), (0, 0, 0, length - width)
            ).reshape_as(x)
        return F.pad(
            sample,
            tuple(
                n
                for size, actual in zip(
                    reversed(x.shape), reversed(sample.shape), strict=True
                )
                for n in (0, size - actual)
            ),
        )

    @contextmanager
    def private_stream(
        self, device: torch.device, group: int
    ) -> Generator[None, None, None]:
        rng: Any = torch if device.type == "cpu" else torch.get_device_module(device)
        devices = () if device.type == "cpu" else (device,)
        with Reference.isolate(device, gradients=False):
            if group in self.streams:
                rng.set_rng_state(self.streams[group], *devices)
            yield
            self.streams[group] = rng.get_rng_state(*devices)

    def random(
        self, func: Any, args: tuple[Any, ...], options: dict[str, Any]
    ) -> Tensor:
        x = args[0]
        if func in (F.dropout, torch.dropout):
            p = args[1] if len(args) > 1 else options.get("p", 0.5)
            if not p or not (
                args[2] if len(args) > 2 else options.get("training", True)
            ):
                return x
        axis = self.axis if x.ndim == 3 and x.size(1) == self.scope.rows.numel() else 0
        if (
            x.ndim
            and id(x) not in self.low
            and self.initial_rows.numel()
            == self.scope.view_count * self.scope.batch_size
            and self.scope.rows is self.initial_rows
            and self.scope.layout is None
            and self.scope.assignment_groups is None
            and not self.streams
            and self.scope.slot_dimensions is None
            and x.size(axis) % self.initial_rows.numel() == 0
        ):
            count = x.size(axis) // self.scope.view_count
            draw = self.sample(func, args, options, axis, count, False)
            if func in (F.dropout, torch.dropout):
                shaped = x.unflatten(axis, (self.scope.view_count, count))
                if options.get("inplace"):
                    shaped.mul_(draw.unsqueeze(axis))
                    return x
                return (shaped * draw.unsqueeze(axis)).flatten(axis, axis + 1)
            return torch.cat([draw] * self.scope.view_count, dim=axis)
        groups = self.scope.row_groups(x.size(axis)) if x.ndim else None
        if groups is None:
            return func(*args, **options)
        # Reuse the task draw when views agree. Once a stream diverges
        # (e.g. padded slots or unequal expert loads), advance it privately.
        task = (groups == 0).nonzero().flatten()
        result = torch.empty_like(x)
        shared = [task]
        for group in cast(list[int], cast(Any, groups).unique().tolist()):
            if group == 0:
                continue
            rows = (groups == group).nonzero().flatten()
            bypass = (
                self.scope.slot_dimensions is not None
                and group in self.scope.bypass_views
            )
            if (
                rows.numel() == task.numel()
                and not bypass
                and group not in self.streams
            ):
                shared.append(rows)
                continue
            with self.private_stream(x.device, group):
                draw = self.sample(func, args, options, axis, rows.numel(), not bypass)
                result.index_copy_(axis, rows, draw)
        if task.numel():
            draw = self.sample(func, args, options, axis, task.numel(), True)
            for indices in shared:
                result.index_copy_(axis, indices, draw)
        if func in (F.dropout, torch.dropout):
            if id(x) in self.low:
                self.low[id(result)] = result
                return self.grouped(torch.mul, (x, result), {})
            return x.mul_(result) if options.get("inplace") else x * result
        return result

    def select(
        self, a: Any, axes: dict[int, int], indices: Tensor, index: int, clone: bool
    ) -> Any:
        weights = self.weights[index]
        if id(a) in axes:
            part = a.index_select(axes[id(a)], indices)
            if id(a) in self.low and not self.precision[index]:
                return part.to(torch.get_autocast_dtype(part.device.type))
            return part
        value = weights.get(id(a), a)
        if clone and isinstance(value, Tensor):
            return value.clone()
        return value

    def grouped(self, func: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        values = (*args, *kwargs.values())
        axes: dict[int, int] = {}
        groups = None
        for a in values:
            if not isinstance(a, Tensor) or id(a) in self.parameters or not a.ndim:
                continue
            if (
                func
                in (
                    F.batch_norm,
                    F.embedding,
                    F.linear,
                    F.conv1d,
                    F.conv2d,
                    F.conv3d,
                    F.layer_norm,
                    F.rms_norm,
                )
                and a is not args[0]
            ):
                continue
            axis = (
                self.axis if a.ndim == 3 and a.size(1) == self.scope.rows.numel() else 0
            )
            if a.size(axis) != self.scope.rows.numel() and a.ndim < 2:
                continue
            if func is F.embedding and a.ndim == 1:
                continue
            ids = self.scope.row_groups(a.size(axis))
            if ids is not None and (groups is None or ids.numel() == groups.numel()):
                groups = ids
                axes[id(a)] = axis
        if groups is None or not groups.numel():
            # A weight may be transposed, normalized, indexed, or used to
            # produce a shared position table before meeting the batch.
            result = func(*args, **kwargs)
            if isinstance(result, Tensor) and id(result) not in self.parameters:
                for weights in {id(bank): bank for bank in self.weights}.values():
                    if weights:
                        weights[id(result)] = func(
                            *(weights.get(id(a), a) for a in args),
                            **{k: weights.get(id(a), a) for k, a in kwargs.items()},
                        )
                if (
                    func.__name__ == "expand"
                    and result.ndim >= 3
                    and result.size(0) == self.scope.rows.numel()
                    and args[0].size(0) == 1
                ):
                    ids = self.scope.rows // self.scope.batch_size
                    variants = [
                        bank.get(id(result), result)[0] for bank in self.weights
                    ]
                    return torch.stack(variants).index_select(
                        0, ids.masked_fill(ids >= len(variants), 0)
                    )
                self.derived[id(result)] = result
                self.parameters.add(id(result))
            return result
        axis = next(iter(axes.values()))
        outputs: list[Tensor] = []
        positions: list[Tensor] = []
        # Coalesce all rows with the same precision and parameter bank.
        mutable = func is F.batch_norm or (
            func is F.embedding
            and (args[3] if len(args) > 3 else kwargs.get("max_norm")) is not None
        )
        policies: dict[tuple[int, bool, int], list[int]] = {}
        for group in cast(list[int], cast(Any, groups).unique().tolist()):
            index = group if group < len(self.weights) else 0
            key = (
                id(self.weights[index]) if self.weights[index] else 0,
                self.precision[index],
                group if mutable else 0,
            )
            policies.setdefault(key, []).append(group)
        if func is F.linear and args and not self.mixed and len(policies) > 1:
            # One batched GEMM for equally sized parameter banks, even for
            # time-major or interleaved projected tokens.
            counts = torch.stack(
                [
                    torch.isin(groups, groups.new_tensor(m)).sum()
                    for m in policies.values()
                ]
            )
            if (counts == counts[0]).all():
                order = torch.cat(
                    [
                        (torch.isin(groups, groups.new_tensor(m))).nonzero().flatten()
                        for m in policies.values()
                    ]
                )
                banks = [self.weights[m[0]] for m in policies.values()]
                x = args[0].movedim(axis, 0).index_select(0, order)
                weight = args[1] if len(args) > 1 else kwargs["weight"]
                bias = args[2] if len(args) > 2 else kwargs.get("bias")
                matrices = torch.stack(
                    [
                        bank[id(weight)] if id(weight) in bank else weight
                        for bank in banks
                    ]
                )
                flat = x.reshape(len(banks), -1, x.size(-1))
                if bias is None:
                    result = torch.bmm(flat, matrices.transpose(1, 2))
                else:
                    offsets = torch.stack(
                        [bank[id(bias)] if id(bias) in bank else bias for bank in banks]
                    )
                    result = torch.baddbmm(
                        offsets[:, None, :], flat, matrices.transpose(1, 2)
                    )
                return (
                    result.reshape(*x.shape[:-1], -1)
                    .index_select(0, order.argsort())
                    .movedim(0, axis)
                )
        task_dtype = None
        for members in policies.values():
            group = members[0]
            indices = torch.isin(groups, groups.new_tensor(members)).nonzero().flatten()
            index = group if group < len(self.weights) else 0
            clone = bool(group) and mutable
            precision = (
                torch.autocast(groups.device.type, enabled=False)
                if self.precision[index]
                else nullcontext()
            )
            with precision:
                output = func(
                    *(self.select(a, axes, indices, index, clone) for a in args),
                    **{
                        k: self.select(a, axes, indices, index, clone)
                        for k, a in kwargs.items()
                    },
                )
            if not self.precision[index]:
                task_dtype = output.dtype
            outputs.append(output)
            positions.append(indices)
        joined = torch.cat(outputs, dim=axis)
        result = joined.index_select(axis, torch.cat(positions).argsort())
        if (
            self.mixed
            and task_dtype in (torch.bfloat16, torch.float16)
            and result.dtype != task_dtype
        ):
            self.low[id(result)] = result
        return result
