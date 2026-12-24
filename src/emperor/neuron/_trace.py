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
    gate_scored_mask: Tensor | None = None
    threshold_halt_mask: Tensor | None = None
    forced_halt_mask: Tensor | None = None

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
        *,
        gate_scored_mask: Tensor | None = None,
        threshold_halt_mask: Tensor | None = None,
        forced_halt_mask: Tensor | None = None,
    ) -> "NeuronClusterTraceStep":
        return cls(
            probabilities.detach().clone(),
            selected_coordinates.detach().clone(),
            valid_mask.detach().clone(),
            escape_mask.detach().clone(),
            chosen_branch_indices.detach().clone(),
            halt_mask.detach().clone(),
            active_mask.detach().clone(),
            gate_scored_mask=cls.__snapshot(gate_scored_mask),
            threshold_halt_mask=cls.__snapshot(threshold_halt_mask),
            forced_halt_mask=cls.__snapshot(forced_halt_mask),
        )

    @staticmethod
    def __snapshot(mask: Tensor | None) -> Tensor | None:
        return mask.detach().clone() if mask is not None else None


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
    entry_gate_scored_mask: Tensor | None = None
    entry_threshold_halt_mask: Tensor | None = None
    entry_forced_halt_mask: Tensor | None = None
