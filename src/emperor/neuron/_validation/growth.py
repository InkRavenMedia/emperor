from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

if TYPE_CHECKING:
    from emperor.neuron._cluster.counters import GrowthCounterBaseline


class NeuronBirthValidator:
    @staticmethod
    def validate_parameter_roles(
        grown_parameters: Mapping[str, Tensor], parent_parameters: Mapping[str, Tensor]
    ) -> None:
        if grown_parameters.keys() != parent_parameters.keys():
            raise RuntimeError(
                "Mitosis initialization requires the grown and parent neurons "
                "to expose the same parameter roles."
            )

    @staticmethod
    def validate_tied_parent_parameter(
        existing_source_parameter_id: int, parent_parameter: Tensor
    ) -> None:
        if existing_source_parameter_id != id(parent_parameter):
            raise RuntimeError(
                "Mitosis initialization cannot copy distinct parent "
                "parameter roles into one tied grown parameter."
            )


class GrowthCounterValidator:
    @staticmethod
    def validate_maturity_baseline(
        baseline: GrowthCounterBaseline | None, names: tuple[str, ...]
    ) -> None:
        if (
            baseline is None
            or baseline.maturity_counters is None
            or baseline.neuron_names != names
        ):
            raise RuntimeError(
                "Distributed Neuron maturity requires a matching forward baseline."
            )

    @staticmethod
    def validate_batch_baseline(
        growth_counter_baseline: GrowthCounterBaseline | None,
        neuron_names: tuple[str, ...],
    ) -> None:
        if (
            growth_counter_baseline is None
            or growth_counter_baseline.neuron_names != neuron_names
        ):
            raise RuntimeError(
                "Distributed Neuron growth topology changed during a forward pass."
            )

    @staticmethod
    def validate_escape_baseline(
        growth_counter_baseline: GrowthCounterBaseline | None,
    ) -> None:
        if (
            growth_counter_baseline is None
            or growth_counter_baseline.escape_counts is None
        ):
            raise RuntimeError(
                "Distributed Neuron escape-count state changed during a forward pass."
            )


class NeuronRuntimePolicyValidator:
    @staticmethod
    def validate_tied_training_mode(
        existing_role: str, training: bool, role: str, template_child: nn.Module
    ) -> None:
        if training != template_child.training:
            raise RuntimeError(
                "Cannot inherit Neuron runtime policy because grown module "
                f"roles {existing_role!r} and {role!r} are tied but their "
                "template training modes differ."
            )

    @staticmethod
    def validate_tied_gradient_policy(
        existing_role: str, previous: bool, role: str, requires_grad: bool
    ) -> None:
        if previous != requires_grad:
            raise RuntimeError(
                "Cannot inherit Neuron runtime policy because grown parameter "
                f"roles {existing_role!r} and {role!r} are tied but their "
                "template requires_grad policies differ."
            )

    @staticmethod
    def validate_tied_tensor_context(
        kind: str,
        existing_role: str,
        previous_device: torch.device,
        previous_dtype: torch.dtype,
        role: str,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        if (previous_device, previous_dtype) != (device, dtype):
            raise RuntimeError(
                f"Cannot inherit Neuron runtime policy because grown {kind} "
                f"roles {existing_role!r} and {role!r} are tied but their "
                "template device or dtype contexts differ."
            )
