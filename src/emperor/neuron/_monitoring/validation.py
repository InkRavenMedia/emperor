from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from emperor.monitoring import MonitorSettings

if TYPE_CHECKING:
    from emperor.neuron._trace import NeuronClusterTrace


class NeuronMonitorValidator(MonitorSettings.VALIDATOR):
    @staticmethod
    def validate_cluster_ownership(
        beam_width: int, owner: object, callback: object
    ) -> None:
        if beam_width == 1 and owner is not None and owner is not callback:
            raise RuntimeError(
                "NeuronCluster is already monitored by another "
                "NeuronClusterMonitorCallback."
            )

    @staticmethod
    def validate_token_act(trace: NeuronClusterTrace) -> None:
        """Check exact terminal coverage per position, including mixed images."""
        valid = trace.token_valid_mask
        if valid is None or len(trace.input_shape) != 3:
            raise ValueError("Token ACT requires a sequence trace with entry masks.")
        expected = valid
        escaped = torch.zeros_like(valid, dtype=torch.bool)
        prior_scored = torch.zeros_like(escaped)
        inconsistent = torch.zeros((), dtype=torch.bool, device=valid.device)
        visits = [
            (
                trace.entry_token_act,
                trace.entry_valid_mask,
                trace.entry_chosen_branch_indices,
                trace.entry_active_mask,
                trace.entry_halt_mask,
            ),
            *(
                (
                    s.token_act,
                    s.valid_mask,
                    s.chosen_branch_indices,
                    s.active_mask,
                    s.halt_mask,
                )
                for s in trace.steps
            ),
        ]
        for index, (visit, branches, winner, active, halted) in enumerate(visits):
            if visit is None:
                raise ValueError("Token ACT requires masks on every visit.")
            scored = visit.gate_scored_mask
            crossed = visit.threshold_halt_mask
            forced = visit.forced_halt_mask
            missing = visit.escaped_mask
            prior_mass = visit.threshold_with_prior_mass_mask
            for mask in (visit.live_mask, scored, crossed, forced, missing, prior_mass):
                if (
                    mask.dtype != torch.bool
                    or mask.shape != trace.input_shape[:2]
                    or mask.device != valid.device
                ):
                    raise ValueError(
                        "Token ACT masks must be aligned Boolean [B,T] tensors."
                    )

            occupied = branches.gather(1, winner[:, None])
            eligible = expected & occupied
            inconsistent |= (visit.live_mask != expected).any()
            inconsistent |= (missing != (expected & ~occupied)).any()
            # The schedule is shared. On an eligible scoring visit all live
            # positions with real winners are scored, and only the cap forces.
            inconsistent |= scored.any() & (scored != eligible).any()
            inconsistent |= forced.any() & (forced != eligible).any()
            if index != len(trace.steps):
                inconsistent |= forced.any()
            inconsistent |= (crossed & ~scored).any() | (forced & scored).any()
            inconsistent |= (prior_mass & ~(crossed & prior_scored)).any()
            prior_scored |= scored
            expected = eligible & ~(crossed | forced)
            escaped = escaped | missing
            inconsistent |= (active != expected.any(dim=1)).any()
            complete = valid.any(dim=1) & ~(active | escaped.any(dim=1))
            inconsistent |= (halted != complete).any()
        if inconsistent | expected.any():
            raise ValueError(
                "Token ACT masks must match the winning route and each valid "
                "position must exit exactly once by threshold, force or escape."
            )
