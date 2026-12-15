from dataclasses import dataclass, field

from torch import Tensor


@dataclass
class NeuronClusterTraceStep:
    probabilities: Tensor
    selected_coordinates: Tensor
    valid_mask: Tensor
    escape_mask: Tensor
    chosen_branch_indices: Tensor
    halt_mask: Tensor
    active_mask: Tensor
    exit_branch_indices: Tensor | None = None

    @classmethod
    def capture(
        cls,
        probabilities: Tensor,
        selected_coordinates: Tensor,
        valid_mask: Tensor,
        escape_mask: Tensor,
        chosen_branch_indices: Tensor,
        halt_mask: Tensor,
        active_mask: Tensor,
    ) -> "NeuronClusterTraceStep":
        """Own a detached copy of each field, including masks saved for backward."""
        return cls(
            probabilities.detach().clone(),
            selected_coordinates.detach().clone(),
            valid_mask.detach().clone(),
            escape_mask.detach().clone(),
            chosen_branch_indices.detach().clone(),
            halt_mask.detach().clone(),
            active_mask.detach().clone(),
        )


@dataclass
class NeuronClusterTrace:
    input_shape: tuple[int, ...]
    entry_coordinates: Tensor
    entry_probabilities: Tensor
    entry_selected_coordinates: Tensor
    entry_valid_mask: Tensor
    entry_escape_mask: Tensor
    entry_chosen_branch_indices: Tensor
    entry_halt_mask: Tensor
    entry_active_mask: Tensor
    steps: list[NeuronClusterTraceStep] = field(
        default_factory=list[NeuronClusterTraceStep]
    )
    exit_coordinates: Tensor | None = None
    exit_rounds: Tensor | None = None
