from dataclasses import dataclass, field

from torch import Tensor

from emperor.neuron._monitoring.validation import NeuronMonitorValidator


@dataclass(frozen=True)
class TokenACTTrace:
    """One visit, in original [image, position] order.

    Live positions include this visit's exits. The other masks are events on
    this visit only, so summing each terminal cause over visits counts it once.
    """

    live_mask: Tensor
    gate_scored_mask: Tensor
    threshold_halt_mask: Tensor
    forced_halt_mask: Tensor
    escaped_mask: Tensor
    threshold_with_prior_mass_mask: Tensor

    def snapshot(self) -> "TokenACTTrace":
        return TokenACTTrace(
            self.live_mask.detach().clone(),
            self.gate_scored_mask.detach().clone(),
            self.threshold_halt_mask.detach().clone(),
            self.forced_halt_mask.detach().clone(),
            self.escaped_mask.detach().clone(),
            self.threshold_with_prior_mass_mask.detach().clone(),
        )

    @property
    def live_count(self) -> Tensor:
        return self.live_mask.sum(dim=1)

    @property
    def gate_scored_count(self) -> Tensor:
        return self.gate_scored_mask.sum(dim=1)

    @property
    def threshold_halt_count(self) -> Tensor:
        return self.threshold_halt_mask.sum(dim=1)

    @property
    def threshold_with_prior_mass_count(self) -> Tensor:
        return self.threshold_with_prior_mass_mask.sum(dim=1)

    @property
    def forced_halt_count(self) -> Tensor:
        return self.forced_halt_mask.sum(dim=1)

    @property
    def escaped_count(self) -> Tensor:
        return self.escaped_mask.sum(dim=1)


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
    token_act: TokenACTTrace | None = None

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
        token_act: TokenACTTrace | None = None,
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
            token_act=token_act.snapshot() if token_act is not None else None,
        )

    @staticmethod
    def __snapshot(mask: Tensor | None) -> Tensor | None:
        return mask.detach().clone() if mask is not None else None


@dataclass
class NeuronClusterTrace:
    VALIDATOR = NeuronMonitorValidator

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
    entry_token_act: TokenACTTrace | None = None

    def validate_token_act(self) -> None:
        self.VALIDATOR.validate_token_act(self)

    @property
    def token_valid_mask(self) -> Tensor | None:
        """Positions present at entry, including ones that escape immediately."""
        return self.entry_token_act.live_mask if self.entry_token_act else None

    @property
    def token_depth(self) -> Tensor | None:
        """Number of visits through the terminal event, zero for padding."""
        if self.entry_token_act is None:
            return None
        depth = self.entry_token_act.live_mask.long()
        for step in self.steps:
            assert step.token_act is not None
            depth = depth + step.token_act.live_mask
        return depth
