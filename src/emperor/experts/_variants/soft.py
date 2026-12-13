"""Route sequences through fixed expert slots and restore the token layout."""

from copy import deepcopy
from dataclasses import replace
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor

from emperor._validation import AdaptiveGroupingTraversal
from emperor.experts._base import MixtureOfExperts
from emperor.experts._config import SoftMixtureOfExpertsConfig
from emperor.experts._layers.experts import Experts
from emperor.experts._validation.experts import SoftExpertsValidator
from emperor.experts._validation.soft import SoftMixtureOfExpertsValidator
from emperor.layers import LayerStackConfig

if TYPE_CHECKING:
    from emperor.augmentations.adaptive_parameters import (
        AdaptiveParameterAugmentationConfig,
        SumGroupingConfig,
    )
    from emperor.experts._routing.soft import SoftMoERouter


class SoftExperts(Experts):
    """Slot networks shared by Soft MoE and attention projections."""

    VALIDATOR = SoftExpertsValidator

    def _resolve_expert_model_config(self) -> LayerStackConfig:
        config = cast(SoftMixtureOfExpertsConfig, self.cfg)
        expert_stack = deepcopy(cast(LayerStackConfig, config.expert_model_config))
        # A slot group spans one expert's slots in a single sequence.
        for _, child in AdaptiveGroupingTraversal(
            expert_stack, root="SoftMoE.expert_slots"
        ).configs():
            augmentation = cast("AdaptiveParameterAugmentationConfig", child)
            grouping = cast("SumGroupingConfig", augmentation.grouping_config)
            augmentation.grouping_config = replace(
                grouping, sequence_length=config.slots_per_expert
            )
        return expert_stack

    def forward_slots(
        self, input_slots: Tensor, *, causal_prefix_flag: bool = False
    ) -> tuple[Tensor, Tensor]:
        """Run each expert on its own slots, preserving batch and prefix order."""
        if causal_prefix_flag:
            self.VALIDATOR.validate_causal_slot_grouping(self)
        self.VALIDATOR.validate_slot_inputs(self, input_slots)
        batch_size, _, slot_count, _ = input_slots.shape
        # Flatten the batch and slot axes together once for all expert networks.
        rows_by_expert = input_slots.transpose(0, 1).flatten(1, 2)
        outputs: list[Tensor] = []
        total_loss = input_slots.new_zeros(())
        for expert_index, samples in enumerate(rows_by_expert.unbind(0)):
            output, loss = self._run_expert(expert_index, samples)
            outputs.append(output.reshape(batch_size, slot_count, self.output_dim))
            total_loss = total_loss + loss
        return torch.stack(outputs, dim=1), total_loss


class SoftMixtureOfExperts(MixtureOfExperts):
    VALIDATOR = SoftMixtureOfExpertsValidator

    def __init__(
        self,
        cfg: SoftMixtureOfExpertsConfig,
        overrides: SoftMixtureOfExpertsConfig | None = None,
    ) -> None:
        super().__init__(cfg, overrides)
        config = cast(SoftMixtureOfExpertsConfig, self.cfg)
        self.soft_router = cast("SoftMoERouter", config.resolve_router_config().build())
        self.expert_modules = config.build_experts()

    def forward(
        self,
        input_batch: Tensor,
        probabilities: Tensor | None = None,
        indices: Tensor | None = None,
        skip_mask: Tensor | None = None,
        *,
        causal_prefix_flag: bool = False,
    ) -> tuple[Tensor, Tensor | None, Tensor]:
        self.VALIDATOR.validate_forward_inputs(
            self, input_batch, probabilities, indices, skip_mask
        )
        input_slots, routing, router_loss = self.soft_router.compress_tokens(
            input_batch, skip_mask, causal_prefix_flag=causal_prefix_flag
        )
        output_slots, expert_loss = self.expert_modules.forward_slots(
            input_slots, causal_prefix_flag=causal_prefix_flag
        )
        output = routing.decompress_slots(output_slots)
        total_loss = expert_loss if router_loss is None else expert_loss + router_loss
        return output, skip_mask, total_loss
