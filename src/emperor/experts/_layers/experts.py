"""Construction and execution of independent, numerically registered experts."""

from typing import TYPE_CHECKING, cast

from torch import Tensor, nn

from emperor.experts._config import MixtureOfExpertsConfig
from emperor.experts._validation.experts import ExpertsValidator
from emperor.layers import Layer, LayerStackConfig, RecurrentCompositionConfig
from emperor.nn import Module

if TYPE_CHECKING:
    from typing import overload


class Experts(nn.ModuleList):
    """Own only the expert networks so iteration and state keys follow expert order."""

    VALIDATOR = ExpertsValidator

    def __init__(self, cfg: MixtureOfExpertsConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.input_dim = cast(int, cfg.input_dim)
        self.output_dim = cast(int, cfg.output_dim)
        self.num_experts = cast(int, cfg.num_experts)
        self.expert_model_config = self._resolve_expert_model_config()

        for _ in range(self.num_experts):
            dimensions = LayerStackConfig(
                input_dim=self.input_dim, output_dim=self.output_dim
            )
            self.append(self.expert_model_config.build(dimensions))

    def _resolve_expert_model_config(
        self,
    ) -> LayerStackConfig | RecurrentCompositionConfig:
        return cast(
            LayerStackConfig | RecurrentCompositionConfig, self.cfg.expert_model_config
        )

    if TYPE_CHECKING:

        @overload
        def __getitem__(self, idx: slice) -> nn.ModuleList: ...

        @overload
        def __getitem__(self, idx: int) -> Module: ...

    def __getitem__(self, idx: int | slice) -> nn.Module:
        # ModuleList slicing normally calls the subclass constructor, rebuilding experts.
        if isinstance(idx, slice):
            return nn.ModuleList(list(self)[idx])
        return super().__getitem__(idx)

    def _run_expert(
        self, expert_index: int, expert_samples: Tensor
    ) -> tuple[Tensor, Tensor]:
        expert_state = Layer.run_model_from_hidden(self[expert_index], expert_samples)
        self.VALIDATOR.validate_output_rows(self, expert_samples, expert_state.hidden)
        expert_loss = expert_state.loss
        if expert_loss is None:
            expert_loss = expert_samples.new_zeros(())
        return expert_state.hidden, expert_loss
