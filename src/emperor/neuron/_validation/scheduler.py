from __future__ import annotations

from collections.abc import Iterable, Sequence

from emperor.neuron._optimizer_state import OptimizerStateSchema, StateRecord

PER_GROUP_SEQUENCE_NAMES = (
    "base_lrs",
    "_last_lr",
    "lr_lambdas",
    "min_lrs",
    "max_lrs",
    "base_momentums",
    "max_momentums",
)
_SUPPORTED_TORCH_SCHEDULERS = {
    "ChainedScheduler",
    "ConstantLR",
    "CosineAnnealingLR",
    "CosineAnnealingWarmRestarts",
    "CyclicLR",
    "ExponentialLR",
    "LambdaLR",
    "LinearLR",
    "MultiStepLR",
    "MultiplicativeLR",
    "OneCycleLR",
    "PolynomialLR",
    "ReduceLROnPlateau",
    "SequentialLR",
    "StepLR",
}


class OptimizerSchedulerValidator:
    @staticmethod
    def validate_scheduler_children(
        saved_children: object, children: Sequence[object]
    ) -> None:
        if not OptimizerStateSchema.is_record_list(saved_children) or len(
            saved_children
        ) != len(children):
            raise RuntimeError(
                "Cannot safely restore nested Neuron optimizer schedulers: "
                "live and saved child counts differ."
            )

    @staticmethod
    def validate_group_lengths(
        namespace: StateRecord, allowed_lengths: set[int], *, operation: str
    ) -> None:
        for sequence_name in PER_GROUP_SEQUENCE_NAMES:
            values = namespace.get(sequence_name)
            if (
                OptimizerStateSchema.is_list(values)
                and len(values) not in allowed_lengths
            ):
                expected_lengths = " or ".join(
                    str(length) for length in sorted(allowed_lengths)
                )
                raise RuntimeError(
                    f"Cannot safely {operation}: {sequence_name} has "
                    f"{len(values)} entries, expected {expected_lengths}."
                )

    @classmethod
    def validate_group_removal(
        cls,
        schedulers: Iterable[object],
        indices: tuple[int, ...],
        previous_group_count: int,
    ) -> None:
        for scheduler in schedulers:
            cls.validate_supported_scheduler(scheduler)
            if len(set(indices)) != len(indices) or any(
                index < 0 or index >= previous_group_count for index in indices
            ):
                raise RuntimeError("Invalid Neuron scheduler group-removal indices.")
            cls.validate_group_lengths(
                vars(scheduler),
                {previous_group_count, previous_group_count - len(indices)},
                operation="synchronize a pruned Neuron optimizer scheduler",
            )

    @staticmethod
    def validate_supported_scheduler(scheduler: object) -> None:
        scheduler_type = type(scheduler)
        if (
            scheduler_type.__module__ != "torch.optim.lr_scheduler"
            or scheduler_type.__name__ not in _SUPPORTED_TORCH_SCHEDULERS
        ):
            raise RuntimeError(
                "Cannot safely change Neuron optimizer group cardinality for "
                f"unrecognized scheduler {scheduler_type.__module__}."
                f"{scheduler_type.__qualname__}."
            )

    @classmethod
    def validate_saved_group_sequences(
        cls, scheduler: object, saved_state: StateRecord, group_count: int
    ) -> None:
        for name in PER_GROUP_SEQUENCE_NAMES:
            if OptimizerStateSchema.is_list(
                vars(scheduler).get(name)
            ) and not OptimizerStateSchema.is_list(saved_state.get(name)):
                raise RuntimeError(
                    f"Cannot safely restore a Neuron optimizer scheduler: invalid {name}."
                )
        cls.validate_group_lengths(
            saved_state,
            {group_count},
            operation="restore a Neuron optimizer scheduler",
        )

    @staticmethod
    def validate_scheduler_count(
        saved_states: Sequence[StateRecord], schedulers: Sequence[object]
    ) -> None:
        if len(saved_states) != len(schedulers):
            raise RuntimeError(
                "Cannot safely restore Neuron optimizer schedulers: "
                "live and saved scheduler counts differ."
            )
