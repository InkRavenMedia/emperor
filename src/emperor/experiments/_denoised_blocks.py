"""Feature-codec reconstruction and teacher-forced velocity targets for LaDiR."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from emperor.experiments._denoised_blocks_validation import (
    DenoisedBlocksObjectiveValidator,
)

if TYPE_CHECKING:
    from torch import Tensor

    from emperor.layers import DenoisedBlocksRecurrent, LayerState


class DenoisedBlocksObjective:
    """Supervise a feature codec and velocity field separately from rollout inference."""

    VALIDATOR = DenoisedBlocksObjectiveValidator

    @classmethod
    def interpolation(
        cls,
        clean: Tensor,
        noise: Tensor,
        *,
        noise_fraction: float,
    ) -> tuple[Tensor, Tensor]:
        import torch

        cls.VALIDATOR.validate_interpolation(clean, noise, noise_fraction)
        return torch.lerp(clean, noise, noise_fraction), noise - clean

    @classmethod
    def flow_matching(
        cls,
        model: DenoisedBlocksRecurrent,
        state: LayerState,
        clean_blocks: Tensor,
        *,
        noise_fraction: float,
        noise: Tensor | None = None,
        reconstruction_weight: float = 1.0,
        kl_weight: float = 0.001,
    ) -> Tensor:
        """Evaluate one velocity per reference block, conditioned on earlier clean codes."""
        import torch

        from emperor.layers import RecurrentRuntimeStateGuard
        from emperor.nn import ForwardSchedule

        step = model.step
        model.VALIDATOR.validate_state(state, model.input_dim)
        step.validate_input_layout(state)
        guard = RecurrentRuntimeStateGuard()
        with (
            guard.rollback_handoff_on_failure(model.modules()),
            ForwardSchedule.once_per_recurrent_run(),
        ):
            current = step.initialize_recurrent_state(state, include_caller_loss=False)
            cls.VALIDATOR.validate_request(
                current.prompt,
                current.padding,
                clean_blocks,
                width=model.input_dim,
                slots=step.slots,
                maximum=model.max_steps,
                noise_fraction=noise_fraction,
                reconstruction_weight=reconstruction_weight,
                kl_weight=kl_weight,
            )
            posterior = step.codec.posterior(clean_blocks)
            reconstruction = step.codec.decode(
                posterior.rsample().to(clean_blocks.dtype)
            )
            clean = posterior.mean.detach().to(clean_blocks.dtype)
            if noise is None:
                noise = torch.randn_like(clean)
            noisy, target = cls.interpolation(
                clean, noise, noise_fraction=noise_fraction
            )
            estimates: list[Tensor] = []
            for index in range(clean.size(1)):
                velocity, _ = step.evaluate_velocity(
                    current, noisy[:, index], noise_fraction
                )
                estimates.append(velocity)
                current = replace(
                    current,
                    transition_index=index + 1,
                    committed=(*current.committed, clean[:, index]),
                )
            precision = torch.promote_types(clean.dtype, torch.float32)
            errors = torch.stack(estimates, dim=1).to(precision) - target.to(precision)
            reconstruction_error = reconstruction.to(precision) - clean_blocks.to(
                precision
            )
            return (
                errors.square().mean()
                + reconstruction_weight * reconstruction_error.square().mean()
                + kl_weight * posterior.divergence().to(precision).mean()
            )
