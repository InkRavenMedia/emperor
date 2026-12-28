"""Supervised Fixed-Point Forcing kept separate from categorical flow inference."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from emperor.experiments._flow_validation import FlowReasoningObjectiveValidator

if TYPE_CHECKING:
    from torch import Tensor

    from emperor.layers import FlowReasoningRecurrent, FlowReasoningState, LayerState


class FlowReasoningObjective:
    """One supervised evaluation at the canonical interpolant with a detached carry."""

    VALIDATOR = FlowReasoningObjectiveValidator

    @classmethod
    def fixed_point_forcing(
        cls,
        model: FlowReasoningRecurrent,
        state: LayerState,
        targets: Tensor,
        *,
        time: float,
        start_time: float | None = None,
        rollout_steps: int = 1,
    ) -> Tensor:
        """Return mean cross-entropy over free targets. The ID −100 excludes a site."""
        import torch
        from torch.nn.functional import cross_entropy, one_hot

        from emperor.layers import RecurrentRuntimeStateGuard
        from emperor.nn import ForwardSchedule

        step = model.step
        model.VALIDATOR.validate_state(state, model.input_dim)
        step.validate_input_layout(state)
        cls.VALIDATOR.validate_request(
            state, targets, time, start_time, rollout_steps, step.max_denoiser_calls
        )
        guard = RecurrentRuntimeStateGuard()
        with (
            guard.rollback_handoff_on_failure(model.modules()),
            ForwardSchedule.once_per_recurrent_run(),
        ):
            initial = step.initialize_recurrent_state(state, include_caller_loss=False)
            free = targets != -100
            if initial.known_mask is not None:
                free = free & ~initial.known_mask
            if initial.padding is not None:
                free = free & ~initial.padding
            cls.VALIDATOR.validate_targets(targets, free, step.solution_classes)
            noise = initial.solution_field.detach()
            clean = one_hot(targets.masked_fill(~free, 0), step.solution_classes).to(
                noise.dtype
            )
            clean = torch.where(free.unsqueeze(-1), clean, noise)
            carry = initial.solution_probabilities
            if rollout_steps:
                with torch.no_grad(), guard.isolate_provisional_branch(model.modules()):
                    carry = cls._rollout(
                        model, initial, clean, time, start_time, rollout_steps
                    )
            # A rollout supplies only the belief. Rebuild the supervised field from
            # the original noise and clean answer and use a fresh residual history.
            supervised = replace(
                initial,
                solution_field=torch.lerp(noise, clean, time),
                solution_probabilities=carry.detach(),
            )
            _, logits = step.evaluate_belief(supervised, time)
            return cross_entropy(logits[free].to(noise.dtype), targets[free])

    @staticmethod
    def _rollout(
        model: FlowReasoningRecurrent,
        initial: FlowReasoningState,
        clean: Tensor,
        time: float,
        start_time: float | None,
        steps: int,
    ) -> Tensor:
        import torch

        step = model.step
        noise = initial.solution_field
        if start_time is None:
            axis = initial.batch_axis
            shape = [1] * noise.ndim
            shape[axis] = noise.size(axis)
            start = torch.rand(shape, dtype=noise.dtype, device=noise.device) * time
        else:
            start = noise.new_tensor(start_time)
        interval = (time - start) / steps
        current = replace(
            initial,
            solution_field=torch.lerp(noise, clean, start),
            residual_state=step.pipeline.fork_recurrent_residual_state(
                initial.residual_state
            ),
        )
        for index in range(steps):
            left = start + index * interval
            current, _ = step.evaluate_belief(current, left)
            if index + 1 < steps:
                current = replace(
                    current,
                    solution_field=torch.lerp(
                        current.solution_field,
                        current.solution_probabilities,
                        interval / (1 - left),
                    ),
                )
        return current.solution_probabilities
