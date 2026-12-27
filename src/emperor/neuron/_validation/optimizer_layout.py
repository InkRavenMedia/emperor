from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Protocol, cast

from torch import nn
from torch.optim import Optimizer

from emperor.neuron._optimizer_state import OptimizerStateSchema, StateRecord


class _NamedGroup(Protocol):
    @property
    def names(self) -> list[str]: ...


class OptimizerLayoutValidator:
    @staticmethod
    def validate_capture_count(
        optimizers: Sequence[Optimizer], saved_optimizer_states: Sequence[StateRecord]
    ) -> None:
        if len(optimizers) != len(saved_optimizer_states):
            raise RuntimeError(
                "Cannot save Neuron optimizer layout metadata: the live and "
                "serialized optimizer counts differ."
            )

    @staticmethod
    def validate_capture_group_count(
        saved_groups: object, optimizer: Optimizer
    ) -> None:
        if not OptimizerStateSchema.is_record_list(saved_groups) or len(
            saved_groups
        ) != len(optimizer.param_groups):
            raise RuntimeError(
                "Cannot save Neuron optimizer layout metadata: the live and "
                "serialized parameter-group counts differ."
            )

    @classmethod
    def validate_parameter_groups(
        cls,
        groups: Sequence[StateRecord],
        names_by_group: Sequence[object],
        live_groups: Sequence[StateRecord] | None = None,
    ) -> None:
        seen_names: set[str] = set()
        seen_ids: set[int] = set()
        for index, (payload, names) in enumerate(
            zip(groups, names_by_group, strict=True)
        ):
            parameter_ids = payload.get("params")
            if live_groups is not None:
                live_names = cast(list[str], names)
                cls.validate_capture_group(
                    live_groups[index], payload, live_names, parameter_ids, seen_names
                )
                seen_names.update(live_names)
            else:
                cls.validate_parameter_list(names, parameter_ids)
            for parameter_id in cast(list[object], parameter_ids):
                cls.validate_parameter_id(parameter_id, seen_ids)
                seen_ids.add(cast(int, parameter_id))
            if live_groups is None:
                cls.validate_parameter_names(
                    payload.get("param_names"), cast(list[str], names)
                )

    @staticmethod
    def validate_capture_group(
        live_group: StateRecord,
        saved_group: StateRecord,
        names: list[str],
        saved_ids: object,
        seen_names: set[str],
    ) -> None:
        if not OptimizerStateSchema.is_list(saved_ids) or len(saved_ids) != len(names):
            raise RuntimeError(
                "Cannot save Neuron optimizer layout metadata: a live and "
                "serialized parameter-group size differs."
            )
        for group, source in ((live_group, "live"), (saved_group, "serialized")):
            labels = group.get("param_names")
            if labels is not None and (
                not OptimizerStateSchema.is_name_list(labels)
                or len(labels) != len(names)
            ):
                raise RuntimeError(
                    "Cannot save Neuron optimizer layout metadata: "
                    f"{source} param_names are not aligned with params."
                )
        if len(set(names)) != len(names) or seen_names.intersection(names):
            raise RuntimeError(
                "Cannot save Neuron optimizer layout metadata: a parameter "
                "appears more than once in an optimizer."
            )

        if not OptimizerStateSchema.is_name_list(names):
            raise RuntimeError("Invalid named Neuron optimizer group metadata.")

    @staticmethod
    def validate_parameter_list(names: object, parameter_ids: object) -> None:
        if (
            not OptimizerStateSchema.is_name_list(names)
            or not OptimizerStateSchema.is_list(parameter_ids)
            or len(names) != len(parameter_ids)
        ):
            raise RuntimeError("Invalid named Neuron optimizer group metadata.")

    @staticmethod
    def validate_parameter_id(parameter_id: object, seen_ids: set[int]) -> None:
        if type(parameter_id) is not int or parameter_id < 0:
            raise RuntimeError("Invalid named Neuron optimizer parameter ID.")
        if parameter_id in seen_ids:
            raise RuntimeError("Duplicate named Neuron optimizer parameter ID.")

    @staticmethod
    def validate_parameter_names(parameter_names: object, names: list[str]) -> None:
        if parameter_names is not None and (
            not OptimizerStateSchema.is_name_list(parameter_names)
            or len(parameter_names) != len(names)
        ):
            raise RuntimeError("Invalid named Neuron optimizer param_names metadata.")

    @staticmethod
    def validate_load_count(
        optimizers: Sequence[Optimizer], layouts: Sequence[StateRecord]
    ) -> None:
        if len(optimizers) != len(layouts):
            raise RuntimeError(
                "Cannot load named Neuron optimizer state: optimizer counts differ."
            )

    @staticmethod
    def validate_checkpoint(
        saved_optimizer_states: Sequence[StateRecord], layout: object
    ) -> None:
        if not OptimizerStateSchema.is_state_record(layout) or set(layout) != {
            "version",
            "optimizers",
        }:
            raise RuntimeError("Invalid named Neuron optimizer layout metadata.")
        version = layout["version"]
        if type(version) is not int or version != OptimizerStateSchema.LAYOUT_VERSION:
            raise RuntimeError(
                f"Unsupported named Neuron optimizer layout metadata version: {version!r}."
            )
        layouts = layout["optimizers"]
        if not OptimizerStateSchema.is_record_list(layouts):
            raise RuntimeError("Invalid named Neuron optimizer layout metadata.")
        if len(saved_optimizer_states) != len(layouts):
            raise RuntimeError(
                "Cannot load named Neuron optimizer state: optimizer counts differ."
            )

    @staticmethod
    def validate_checkpoint_parameter_names(
        saved_names: list[str], parameters: Mapping[str, nn.Parameter]
    ) -> None:
        if any(name not in parameters for name in saved_names):
            raise RuntimeError(
                "Cannot load named Neuron optimizer state: a saved parameter "
                "name is absent from the reconstructed model."
            )
        if len(saved_names) != len(set(saved_names)):
            raise RuntimeError(
                "Invalid named Neuron optimizer layout: duplicate parameter name."
            )

    @staticmethod
    def validate_live_group_membership(
        live_groups: list[list[str]],
        saved_groups: Sequence[_NamedGroup],
        saved_names: list[str],
    ) -> None:
        live_names = [name for group_names in live_groups for name in group_names]
        if len(live_names) != len(set(live_names)) or set(live_names) != set(
            saved_names
        ):
            raise RuntimeError(
                "Cannot load named Neuron optimizer state: configured parameter "
                "membership differs from the checkpoint."
            )
        if len(live_groups) != len(saved_groups):
            raise RuntimeError(
                "Cannot load named Neuron optimizer state: configured "
                "parameter-group counts differ from the checkpoint."
            )
        for live_names, group in zip(live_groups, saved_groups, strict=True):
            if set(live_names) != set(group.names):
                raise RuntimeError(
                    "Cannot load named Neuron optimizer state: configured "
                    "parameter-group membership differs from the checkpoint."
                )

    @staticmethod
    def validate_sync_policy(metadata: StateRecord) -> None:
        if set(metadata) != {"parameter_names", "sync_policy"}:
            raise RuntimeError("Invalid named Neuron optimizer layout metadata.")
        if metadata["sync_policy"] != OptimizerStateSchema.ROLE_SYNC_POLICY:
            raise RuntimeError("Invalid named Neuron optimizer sync policy.")

    @staticmethod
    def validate_group_metadata(groups: object, names: object) -> None:
        if (
            not OptimizerStateSchema.is_record_list(groups)
            or not OptimizerStateSchema.is_list(names)
            or len(groups) != len(names)
        ):
            raise RuntimeError("Invalid named Neuron optimizer group metadata.")

    @staticmethod
    def validate_optimizer_states(optimizer_states: object) -> None:
        if not OptimizerStateSchema.is_optimizer_state_sequence(optimizer_states):
            raise RuntimeError("Invalid Neuron optimizer checkpoint states.")

    @staticmethod
    def validate_scheduler_states(scheduler_states: object) -> None:
        if not OptimizerStateSchema.is_record_list(scheduler_states):
            raise RuntimeError("Invalid Neuron scheduler checkpoint states.")

    @staticmethod
    def validate_layout_record(layout: object) -> None:
        if layout is not None and not OptimizerStateSchema.is_state_record(layout):
            raise RuntimeError("Invalid named Neuron optimizer layout metadata.")

    @staticmethod
    def validate_required_layout(layout: StateRecord | None) -> None:
        if layout is None:
            raise RuntimeError(
                "Neuron optimizer checkpoints require canonical named-layout "
                "metadata; this checkpoint uses a retired optimizer layout."
            )
