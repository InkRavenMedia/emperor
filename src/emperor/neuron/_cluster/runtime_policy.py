from collections.abc import Iterator
from dataclasses import dataclass
from heapq import heappop, heappush
from typing import TYPE_CHECKING, Protocol, cast

import torch
from torch import Tensor
from torch.nn import Module

if TYPE_CHECKING:

    class _NamedModules(Protocol):
        def named_modules(
            self, *, remove_duplicate: bool
        ) -> Iterator[tuple[str, Module]]: ...


@dataclass(frozen=True)
class _ModulePolicy:
    module: Module
    training: bool
    role: str


@dataclass(frozen=True)
class _ParameterPolicy:
    parameter: Tensor
    requires_grad: bool
    device: torch.device
    dtype: torch.dtype
    role: str


@dataclass(frozen=True)
class _BufferPolicy:
    buffer: Tensor
    device: torch.device
    dtype: torch.dtype
    role: str


@dataclass(frozen=True, eq=False)
class NeuronRuntimePolicy:
    """Inherit a template's runtime settings by role when building a new neuron."""

    template: Module
    cluster_device: torch.device
    cluster_dtype: torch.dtype | None

    def apply(self, module: Module) -> None:
        """Apply the template's role-complete runtime policy to a fresh module.

        All tied-role conflicts are detected before the fresh module is mutated.
        Tensor contexts and trainability are applied before module modes so custom
        ``train()`` implementations observe their final parameter and buffer policy.
        """

        module_policies = self.__module_policies(module)
        parameter_policies = self.__parameter_policies(module)
        buffer_policies = self.__buffer_policies(module)

        for policy in parameter_policies.values():
            policy.parameter.data = policy.parameter.data.to(
                device=policy.device,
                dtype=policy.dtype,
            )
            policy.parameter.requires_grad_(policy.requires_grad)
        for policy in buffer_policies.values():
            policy.buffer.data = policy.buffer.data.to(
                device=policy.device,
                dtype=policy.dtype,
            )
        for policy in module_policies.values():
            policy.module.train(policy.training)

    def __module_policies(self, module: Module) -> dict[int, _ModulePolicy]:
        template_modules = dict(
            cast("_NamedModules", self.template).named_modules(remove_duplicate=False)
        )
        policies: dict[int, _ModulePolicy] = {}
        for role, child in cast("_NamedModules", module).named_modules(
            remove_duplicate=False
        ):
            template_child = template_modules.get(role)
            if template_child is None:
                continue
            existing_policy = policies.get(id(child))
            if (
                existing_policy is not None
                and existing_policy.training != template_child.training
            ):
                raise RuntimeError(
                    "Cannot inherit Neuron runtime policy because grown module "
                    f"roles {existing_policy.role!r} and {role!r} are tied but their "
                    "template training modes differ."
                )
            policies[id(child)] = _ModulePolicy(
                module=child,
                training=template_child.training,
                role=role,
            )
        return self.__parent_first_module_policies(module, policies)

    @staticmethod
    def __parent_first_module_policies(
        module: Module,
        policies: dict[int, _ModulePolicy],
    ) -> dict[int, _ModulePolicy]:
        modules = list(module.modules())
        positions = {id(child): index for index, child in enumerate(modules)}
        children = [list(child.children()) for child in modules]
        parent_counts = [0] * len(modules)
        for descendants in children:
            for descendant in descendants:
                parent_counts[positions[id(descendant)]] += 1
        ready = [index for index, count in enumerate(parent_counts) if count == 0]
        ordered_policies: dict[int, _ModulePolicy] = {}
        while ready:
            position = heappop(ready)
            policy = policies.get(id(modules[position]))
            if policy is not None:
                ordered_policies[id(policy.module)] = policy
            for descendant in children[position]:
                descendant_position = positions[id(descendant)]
                parent_counts[descendant_position] -= 1
                if parent_counts[descendant_position] == 0:
                    heappush(ready, descendant_position)
        return ordered_policies

    def __parameter_policies(self, module: Module) -> dict[int, _ParameterPolicy]:
        template_parameters = dict(
            self.template.named_parameters(remove_duplicate=False)
        )
        policies: dict[int, _ParameterPolicy] = {}
        for role, parameter in module.named_parameters(remove_duplicate=False):
            template_parameter = template_parameters.get(role)
            device = (
                self.cluster_device
                if template_parameter is None
                else template_parameter.device
            )
            dtype = self.__inherited_tensor_dtype(
                parameter,
                template_parameter,
            )
            requires_grad = (
                parameter.requires_grad
                if template_parameter is None
                else template_parameter.requires_grad
            )
            existing_policy = policies.get(id(parameter))
            if (
                existing_policy is not None
                and existing_policy.requires_grad != requires_grad
            ):
                raise RuntimeError(
                    "Cannot inherit Neuron runtime policy because grown parameter "
                    f"roles {existing_policy.role!r} and {role!r} are tied but their "
                    "template requires_grad policies differ."
                )
            if existing_policy is not None and (
                existing_policy.device,
                existing_policy.dtype,
            ) != (
                device,
                dtype,
            ):
                raise RuntimeError(
                    "Cannot inherit Neuron runtime policy because grown parameter "
                    f"roles {existing_policy.role!r} and {role!r} are tied but their "
                    "template device or dtype contexts differ."
                )
            policies[id(parameter)] = _ParameterPolicy(
                parameter=parameter,
                requires_grad=requires_grad,
                device=device,
                dtype=dtype,
                role=role,
            )
        return policies

    def __buffer_policies(self, module: Module) -> dict[int, _BufferPolicy]:
        template_buffers = dict(self.template.named_buffers(remove_duplicate=False))
        policies: dict[int, _BufferPolicy] = {}
        for role, buffer in module.named_buffers(remove_duplicate=False):
            template_buffer = template_buffers.get(role)
            device = (
                self.cluster_device
                if template_buffer is None
                else template_buffer.device
            )
            dtype = self.__inherited_tensor_dtype(
                buffer,
                template_buffer,
            )
            existing_policy = policies.get(id(buffer))
            if existing_policy is not None and (
                existing_policy.device,
                existing_policy.dtype,
            ) != (
                device,
                dtype,
            ):
                raise RuntimeError(
                    "Cannot inherit Neuron runtime policy because grown buffer "
                    f"roles {existing_policy.role!r} and {role!r} are tied but their "
                    "template device or dtype contexts differ."
                )
            policies[id(buffer)] = _BufferPolicy(
                buffer=buffer,
                device=device,
                dtype=dtype,
                role=role,
            )
        return policies

    def __inherited_tensor_dtype(
        self,
        tensor: Tensor,
        template_tensor: Tensor | None,
    ) -> torch.dtype:
        if template_tensor is not None:
            return template_tensor.dtype
        if self.cluster_dtype is not None and (
            tensor.is_floating_point() or tensor.is_complex()
        ):
            return self.cluster_dtype
        return tensor.dtype
