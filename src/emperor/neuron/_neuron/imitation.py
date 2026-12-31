from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from dataclasses import fields, replace
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from emperor.layers import LayerState, RecurrentRuntimeStateGuard
from emperor.nn import ForwardSchedule

if TYPE_CHECKING:
    from torch.optim import Optimizer

    from emperor.neuron._neuron.core import Neuron, SequenceState
    from emperor.neuron._nucleus import Nucleus


class NucleusImitation:
    """Compare restored pre-axon outputs. No training examples survive a call."""

    def __init__(self, site: Neuron) -> None:
        self.site = site

    def compare(
        self,
        source: Tensor | SequenceState,
        candidate: Nucleus,
        *,
        isolate_teacher: bool,
    ) -> tuple[Tensor | SequenceState, Tensor | SequenceState]:
        site = self.site
        if isinstance(source, Tensor):
            site.VALIDATOR.validate_forward_input(source)
            site.VALIDATOR.validate_feature_dimension(site, source)
            site.VALIDATOR.validate_tensor_compression(site)
            embedded = site.imitation_input(source)
            with self.__reference_pass() if isolate_teacher else nullcontext():
                target = LayerState.run_tensor_module(site.nucleus, embedded.clone())
            prediction = LayerState.run_tensor_module(candidate, embedded.clone())
            return target.hidden, prediction.hidden

        site.VALIDATOR.validate_sequence_state("Neuron imitation input", source)
        site.VALIDATOR.validate_sequence_input(site, source.hidden)
        site.VALIDATOR.validate_imitation_context(source)
        with self.__reference_pass() if isolate_teacher else nullcontext():
            restored = site.process_sequence_nucleus(self.__local(source))
        return restored, candidate(self.__local(source))

    def __owned_student(self) -> Nucleus:
        site = self.site
        student = site.student
        site.VALIDATOR.validate_student_attached(student)
        assert student is not None
        site.VALIDATOR.PROMOTION_VALIDATOR.validate_ownership(site, student)
        return student

    def train(self, source: Tensor | SequenceState, optimizer: Optimizer) -> Tensor:
        """Commit progress only after an isolated forward and a successful update."""
        site = self.site
        site.VALIDATOR.validate_student_optimizer(site, optimizer)
        site.VALIDATOR.validate_student_batch(source)
        student = self.__owned_student()
        site.VALIDATOR.validate_reference_topology(tuple(student.modules()))
        with (
            site.boundary.processing(),
            RecurrentRuntimeStateGuard().rollback_handoff_on_failure(student),
        ):
            optimizer.zero_grad(set_to_none=True)
            try:
                error = self.__loss(source, student)
                site.VALIDATOR.validate_student_loss(error)
                torch.autograd.backward(error)
                site.VALIDATOR.validate_student_gradients(student)
                self.__update(student, optimizer)
            finally:
                optimizer.zero_grad(set_to_none=True)
        if hasattr(site, "imitation_steps"):
            site.imitation_steps.add_(1)
        return error.detach()

    def __update(self, student: Nucleus, optimizer: Optimizer) -> None:
        # Membership snapshots alone cannot undo in-place changes to moments.
        # Keep a recovery point only for the explicit student update.
        moments = deepcopy(optimizer.state_dict())
        weights = [
            (p, p.detach().clone()) for p in student.parameters() if p.grad is not None
        ]
        try:
            optimizer.step()
            self.site.VALIDATOR.validate_student_update(optimizer)
        except BaseException:
            with torch.no_grad():
                for parameter, old in weights:
                    parameter.copy_(old)
            optimizer.load_state_dict(moments)
            raise

    def loss(self, source: Tensor | SequenceState) -> Tensor:
        return self.__loss(source, self.__owned_student())

    def __loss(self, source: Tensor | SequenceState, student: Nucleus) -> Tensor:
        from emperor.supervision import SupervisionContext

        site = self.site
        with (
            site.boundary.processing(),
            SupervisionContext.bind(None),
            nullcontext() if student.training else ForwardSchedule.freeze(),
        ):
            target, prediction = self.compare(source, student, isolate_teacher=True)
            if isinstance(source, Tensor):
                site.VALIDATOR.validate_imitation_outputs(source, target, prediction)
                assert isinstance(target, Tensor) and isinstance(prediction, Tensor)
                error = self.__error(target, prediction)
            else:
                site.VALIDATOR.validate_imitation_sequence(source, target, prediction)
                assert not isinstance(target, Tensor) and not isinstance(
                    prediction, Tensor
                )
                valid = ~target.resolve_expansion_padding_mask()
                error = self.__error(target.hidden[valid], prediction.hidden[valid])
        site.boundary.track(error)
        return error

    def evaluate(self, source: Tensor | SequenceState) -> Tensor:
        # Keep child-specific training flags and isolate student buffers too.
        site = self.site
        student = self.__owned_student()
        site.VALIDATOR.validate_student_batch(source)
        modules = tuple(site.nucleus.modules()) + tuple(student.modules())
        if site.sequence_compressor is not None:
            modules += tuple(site.sequence_compressor.modules())
        modes = {child: child.training for child in modules}
        try:
            for child in modules:
                if child.training:
                    child.eval()
            with (
                torch.no_grad(),
                ForwardSchedule.freeze(),
                RecurrentRuntimeStateGuard().isolate_reference_forward(student),
            ):
                error = self.__loss(source, student)
                site.VALIDATOR.validate_student_loss(error)
                return error
        finally:
            for child, training in modes.items():
                if child.training != training:
                    child.train(training)

    @contextmanager
    def __reference_pass(self) -> Generator[None, None, None]:
        children = tuple(self.site.nucleus.modules())
        if self.site.sequence_compressor is not None:
            children += tuple(self.site.sequence_compressor.modules())
        self.site.VALIDATOR.validate_reference_topology(children)
        with (
            torch.no_grad(),
            ForwardSchedule.freeze(),
            RecurrentRuntimeStateGuard().isolate_reference_forward(children),
        ):
            yield

    def __local(self, state: SequenceState) -> SequenceState:
        local = replace(
            state.detach_recurrent_context(),
            loss=None,
            residual_state=None,
            halting_state=None,
        )
        for field in fields(local):
            value = getattr(local, field.name)
            if isinstance(value, Tensor):
                setattr(local, field.name, value.detach().clone())
        local.hidden = self.site.imitation_input(local.hidden)
        return local

    @staticmethod
    def __error(target: Tensor, output: Tensor) -> Tensor:
        dtype = torch.promote_types(output.dtype, torch.float32)
        difference = output.to(dtype) - target.detach().to(dtype)
        return difference.square().sum() / max(1, difference.numel())
