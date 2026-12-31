from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor, nn

if TYPE_CHECKING:
    from emperor.experts._expansion import SoftExpertLayout


class SoftExpertExpansionValidator:
    @staticmethod
    def validate_module(model: object) -> None:
        if not isinstance(model, nn.Module):
            raise TypeError("Soft expert expansion requires a torch module.")

    @staticmethod
    def validate_layout(layout: SoftExpertLayout) -> None:
        if not layout.groups or not layout.routers:
            raise ValueError("Expansion requires Soft MoE expert groups and routers.")
        for path, group in layout.groups.items():
            if not (
                len(group) == group.num_experts == layout.count == group.cfg.num_experts
            ):
                raise ValueError(f"Inconsistent Soft MoE expert count at {path}.")
        for path, router in layout.routers.items():
            head = layout.projection(router)
            weight = getattr(head, "weight_params", None)
            bias = getattr(head, "bias_params", None)
            if (
                router.num_experts != layout.count
                or router.cfg.num_experts != layout.count
                or router.slots_per_expert != router.cfg.slots_per_expert
                or router.num_slots != layout.count * router.slots_per_expert
                or router.router.router_output_dim != router.num_slots
                or head.output_dim != router.num_slots
                or not isinstance(weight, nn.Parameter)
                or weight.shape != (head.input_dim, router.num_slots)
                or head.bias_flag
                and (
                    not isinstance(bias, nn.Parameter)
                    or bias.shape != (router.num_slots,)
                )
            ):
                raise ValueError(f"Inconsistent Soft MoE slot layout at {path}.")

    @classmethod
    def validate_pair(
        cls, old: SoftExpertLayout, new: SoftExpertLayout, copy_from: int | None
    ) -> None:
        if new.count <= old.count:
            raise ValueError("Soft MoE expansion requires a larger expert count.")
        if copy_from is not None and (
            type(copy_from) is not int or not 0 <= copy_from < old.count
        ):
            raise ValueError("copy_from must index an original Soft MoE expert.")
        if (
            old.groups.keys() != new.groups.keys()
            or old.routers.keys() != new.routers.keys()
            or old.normalized_configuration(old.count)
            != new.normalized_configuration(old.count)
        ):
            raise ValueError("Soft MoE expansion can only change the expert count.")
        for path, router in old.routers.items():
            if router.slots_per_expert != new.routers[path].slots_per_expert:
                raise ValueError(f"Soft MoE slots_per_expert changed at {path}.")
        expected = old.module_types.copy()
        for path, group in old.groups.items():
            for index in range(old.count, new.count):
                modules = cast(
                    Iterator[tuple[str, nn.Module]], group[0].named_modules()
                )
                for key, module in modules:
                    name = f"{path}.{index}.{key}".rstrip(".")
                    expected[name] = type(module)
        if expected != new.module_types:
            raise ValueError("Soft MoE expansion requires matching module structures.")

    @classmethod
    def validate_state(
        cls,
        old: SoftExpertLayout,
        new: SoftExpertLayout,
        source: dict[str, Tensor],
        target: dict[str, Tensor],
        projection_slots: dict[int, int],
    ) -> None:
        cls.validate_storage(source, target)
        expected = set(source)
        for path, group in old.groups.items():
            reference = group[0].state_dict(keep_vars=True)
            for index, expert in enumerate(new.groups[path]):
                current = expert.state_dict(keep_vars=True)
                if current.keys() != reference.keys():
                    raise ValueError(
                        f"Incompatible expert structure at {path}.{index}."
                    )
                for key, value in current.items():
                    name = f"{path}.{index}.{key}"
                    expected.add(name)
                    cls.validate_tensor(name, reference[key], value)
                    if reference[key].shape != value.shape:
                        raise ValueError(f"Incompatible expert shape at {name}.")
        if target.keys() != expected:
            raise ValueError("Soft MoE expansion requires matching tensor names.")
        for name, value in source.items():
            destination = target[name]
            cls.validate_tensor(name, value, destination)
            if value.is_floating_point() and not torch.isfinite(value).all():
                raise ValueError(f"Nonfinite source tensor at {name}.")
            if destination.shape == value.shape:
                continue
            slots = projection_slots.get(id(value))
            if (
                slots is None
                or value.ndim == 0
                or value.shape[:-1] != destination.shape[:-1]
                or value.size(-1) % (old.count * slots) != 0
                or value.size(-1) * new.count != destination.size(-1) * old.count
            ):
                raise ValueError(f"Unsupported Soft MoE shape change at {name}.")

    @staticmethod
    def validate_storage(source: dict[str, Tensor], target: dict[str, Tensor]) -> None:
        # A wider independent layout cannot reproduce a tie between old experts.
        previous: set[tuple[torch.device, int]] = set()
        for owner, tensors in (("source", source), ("candidate", target)):
            for name, value in tensors.items():
                if not value.numel():
                    continue
                storage = value.device, value.untyped_storage().data_ptr()
                if storage in previous:
                    raise ValueError(
                        f"Soft MoE {owner} needs independent storage at {name}."
                    )
                previous.add(storage)

    @staticmethod
    def validate_tensor(name: str, original: Tensor, destination: Tensor) -> None:
        if (
            original.dtype != destination.dtype
            or original.device != destination.device
            or isinstance(original, nn.Parameter)
            != isinstance(destination, nn.Parameter)
        ):
            raise ValueError(
                f"Mismatched Soft MoE dtype, device or tensor role at {name}."
            )

    @staticmethod
    def validate_contribution(count: int, old_experts: int, alpha: float) -> None:
        if type(old_experts) is not int or not 0 < old_experts < count:
            raise ValueError("old_experts must be a positive, smaller expert count.")
        if type(alpha) not in (int, float) or not 0 < alpha <= 1:
            raise ValueError("Soft MoE contribution alpha must be in (0, 1].")
