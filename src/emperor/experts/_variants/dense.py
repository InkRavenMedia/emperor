"""Execute every expert for each input token."""

import torch
from torch import Tensor

from emperor.experts._token import TokenExperts, TokenMixtureOfExperts
from emperor.experts._validation.dense import DenseMixtureOfExpertsValidator


class DenseExperts(TokenExperts):
    def forward(
        self,
        input_batch: Tensor,
        probabilities: Tensor,
        indices: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        # Broadcast the token view without materializing one copy per expert.
        assignments = input_batch.unsqueeze(1).expand(-1, self.num_experts, -1)
        return self.__evaluate_assignments(assignments, probabilities)

    def forward_assignments(
        self,
        input_batch: Tensor,
        probabilities: Tensor,
        indices: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        assignments = input_batch.reshape(-1, self.num_experts, self.input_dim)
        return self.__evaluate_assignments(assignments, probabilities)

    def __evaluate_assignments(
        self, assignments: Tensor, probabilities: Tensor
    ) -> tuple[Tensor, Tensor]:
        outputs: list[Tensor] = []
        total_loss = assignments.new_zeros(())
        input_weights = (
            probabilities.reshape(-1, self.num_experts)
            if self.weighting.before
            else None
        )
        for expert_index, samples in enumerate(assignments.unbind(dim=1)):
            if input_weights is not None:
                samples = self.weighting.apply_before(
                    samples, input_weights[:, expert_index]
                )
            output, loss = self._run_expert(expert_index, samples)
            outputs.append(output)
            total_loss = total_loss + loss

        outputs_by_token = torch.stack(outputs, dim=1)
        return outputs_by_token.flatten(0, 1), total_loss


class DenseMixtureOfExperts(TokenMixtureOfExperts):
    VALIDATOR = DenseMixtureOfExpertsValidator
    EXPERTS = DenseExperts
