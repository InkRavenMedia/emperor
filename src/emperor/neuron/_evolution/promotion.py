from __future__ import annotations

from collections.abc import Iterable
from copy import deepcopy
from dataclasses import replace
from itertools import chain
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor, nn
from torch.optim import Optimizer

from emperor.layers import RecurrentRuntimeStateGuard
from emperor.neuron._evolution.boundary import NucleusRegistration
from emperor.neuron._evolution.validation import NucleusPromotionValidator
from emperor.neuron._optimizer_scheduler import NeuronSchedulerMutationTransaction
from emperor.neuron._optimizer_transaction import NeuronOptimizerLoadTransaction
from emperor.nn import ForwardSchedule
from emperor.supervision import SupervisionContext

if TYPE_CHECKING:
    from emperor.neuron._neuron.core import Neuron, SequenceState
    from emperor.neuron._nucleus import Nucleus


class NucleusPromotion:
    """Replace the active processor in place at an explicit batch boundary."""

    VALIDATOR = NucleusPromotionValidator

    @classmethod
    def replace(
        cls,
        neuron: Neuron,
        replacement: Nucleus,
        *,
        probe: Tensor | SequenceState,
        optimizers: Iterable[Optimizer] = (),
        schedulers: Iterable[object] = (),
        student_optimizer: Optimizer | None = None,
        promoting: bool = False,
        progress: dict[str, Tensor] | None = None,
    ) -> Nucleus:
        cls.VALIDATOR.validate_replacement(neuron, replacement, promoting)
        cls.VALIDATOR.validate_probe(neuron, probe)
        tasks = list(optimizers)
        schedules = list(schedulers)
        owners = tasks if student_optimizer is None else [*tasks, student_optimizer]
        cls.VALIDATOR.validate_optimizers(owners, schedules)
        if student_optimizer is not None:
            cls.VALIDATOR.validate_student_optimizer(neuron.student, student_optimizer)

        old = neuron.nucleus
        configuration = neuron.cfg
        registration = NucleusRegistration(neuron)
        modes = [(module, module.training) for module in replacement.modules()]
        optimizer_state = NeuronOptimizerLoadTransaction()
        scheduler_state = NeuronSchedulerMutationTransaction()
        optimizer_state.prepare_for_load(owners)
        scheduler_state.prepare(schedules)
        try:
            if replacement.training != neuron.training:
                replacement.train(neuron.training)
            cls.__probe(neuron, probe, replacement)
            if tasks:
                cls.__replace_membership(neuron, tasks, replacement)
            if student_optimizer is not None:
                cls.__retire_optimizer(student_optimizer)
            # Students learn the full, restored output. Running the previous
            # compressor again would change the function that was probed.
            neuron.student = None
            neuron.sequence_compressor = None
            neuron.nucleus = replacement
            cls.VALIDATOR.validate_registration(neuron.nucleus, replacement, "nucleus")
            cls.VALIDATOR.validate_registration(neuron.student, None, "student")
            cls.VALIDATOR.validate_registration(
                neuron.sequence_compressor, None, "compressor"
            )
            neuron.cfg = replace(
                configuration,
                nucleus_config=deepcopy(replacement.cfg),
                sequence_compression_config=None,
            )
            for key, value in (progress or {}).items():
                neuron.register_buffer(key, value)
                cls.VALIDATOR.validate_registration(getattr(neuron, key), value, key)
            scheduler_state.commit(commit_optimizer=optimizer_state.commit)
        except BaseException:
            scheduler_state.clear()
            optimizer_state.clear()
            registration.restore()
            for module, training in modes:
                if module.training != training:
                    module.train(training)
            raise
        neuron.boundary.replaced = True
        return old

    @classmethod
    def __probe(
        cls, neuron: Neuron, probe: Tensor | SequenceState, replacement: Nucleus
    ) -> None:
        children = tuple(
            chain(
                neuron.nucleus.modules(),
                replacement.modules(),
                neuron.sequence_compressor.modules()
                if neuron.sequence_compressor is not None
                else (),
            )
        )
        neuron.VALIDATOR.validate_reference_topology(children)
        with (
            SupervisionContext.bind(None),
            torch.no_grad(),
            ForwardSchedule.freeze(),
            RecurrentRuntimeStateGuard().isolate_reference_forward(children),
        ):
            target, result = neuron.probe_nucleus(probe, replacement)
            cls.VALIDATOR.validate_outputs(neuron, probe, target, result)

    @classmethod
    def __replace_membership(
        cls, neuron: Neuron, tasks: list[Optimizer], replacement: Nucleus
    ) -> None:
        # A new architecture can introduce completely new roles. Keep the
        # owning group in place, preserving its options and scheduler slots.
        retired = {
            parameter: name
            for name, parameter in neuron.named_parameters()
            if name.startswith(("nucleus.", "sequence_compressor."))
        }
        members: list[nn.Parameter] = []
        owners: list[dict[str, Any]] = []
        for optimizer in tasks:
            for group in optimizer.param_groups:
                members.extend(group["params"])
                if not retired.keys().isdisjoint(group["params"]):
                    owners.append(group)
        cls.VALIDATOR.validate_task_ownership(
            members, set(retired), replacement, len(owners)
        )
        group = owners[0]
        parameters: list[nn.Parameter] = group["params"]
        first = next(i for i, p in enumerate(parameters) if p in retired)
        labels: list[str] | None = group.get("param_names")
        if labels is not None:
            prefix = None
            for p, label in zip(parameters, labels, strict=True):
                if p in retired:
                    cls.VALIDATOR.validate_label(label, retired[p], prefix)
                    prefix = label.removesuffix(retired[p])
            assert prefix is not None
            labels[:] = [
                label
                for p, label in zip(parameters, labels, strict=True)
                if p not in retired
            ]
            labels[first:first] = [
                prefix + "nucleus." + name for name, _ in replacement.named_parameters()
            ]
        parameters[:] = [p for p in parameters if p not in retired]
        parameters[first:first] = list(replacement.parameters())
        # No moment transfer between architectures, even for equal tensor shapes.
        for optimizer in tasks:
            for parameter in retired:
                optimizer.state.pop(parameter, None)

    @classmethod
    def discard(
        cls, neuron: Neuron, *, student_optimizer: Optimizer | None = None
    ) -> None:
        student = neuron.student
        neuron.VALIDATOR.validate_student_attached(student)
        assert student is not None
        cls.VALIDATOR.validate_no_gradients(student)
        if student_optimizer is not None:
            cls.VALIDATOR.validate_optimizers([student_optimizer], [])
            cls.VALIDATOR.validate_student_optimizer(student, student_optimizer)
        transaction = NeuronOptimizerLoadTransaction()
        registration = NucleusRegistration(neuron)
        transaction.prepare_for_load(
            [] if student_optimizer is None else [student_optimizer]
        )
        try:
            if student_optimizer is not None:
                cls.__retire_optimizer(student_optimizer)
            neuron.student = None
            cls.VALIDATOR.validate_registration(neuron.student, None, "student")
            transaction.commit()
        except BaseException:
            registration.restore()
            transaction.clear()
            raise

    @staticmethod
    def __retire_optimizer(optimizer: Optimizer) -> None:
        for group in optimizer.param_groups:
            group["params"].clear()
            if "param_names" in group:
                group["param_names"].clear()
        optimizer.state.clear()
