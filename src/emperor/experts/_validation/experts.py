"""Output contracts for the expert execution container."""

from typing import TYPE_CHECKING

from torch import Tensor

from emperor._validation import (
    _adaptive_grouping_paths,
    _validate_adaptive_sequence_input,
)

if TYPE_CHECKING:
    from emperor.experts._layers.experts import Experts


class ExpertsValidator:
    @classmethod
    def validate_output_rows(
        cls, experts: "Experts", expert_samples: Tensor, expert_output: object
    ) -> None:
        if _adaptive_grouping_paths(
            experts.expert_model_config,
            root="MixtureOfExpertsConfig.expert_model_config",
        ):
            cls._validate_row_shape("Grouped", experts, expert_samples, expert_output)

    @staticmethod
    def _validate_row_shape(
        owner: str, experts: "Experts", expert_samples: Tensor, expert_output: object
    ) -> None:
        expected_output_shape = (expert_samples.size(0), experts.output_dim)
        if (
            isinstance(expert_output, Tensor)
            and expert_output.shape == expected_output_shape
        ):
            return
        raise ValueError(
            f"{owner} expert must return one row per retained assignment: "
            f"expected {expected_output_shape}."
        )


class SoftExpertsValidator(ExpertsValidator):
    @classmethod
    def validate_output_rows(
        cls, experts: "Experts", expert_samples: Tensor, expert_output: object
    ) -> None:
        cls._validate_row_shape("Soft MoE", experts, expert_samples, expert_output)

    @staticmethod
    def validate_causal_slot_grouping(experts: "Experts") -> None:
        if _adaptive_grouping_paths(
            experts.expert_model_config, root="SoftMoE.experts"
        ):
            raise ValueError(
                "Soft MoE adaptive grouping is unsupported for causal prefixes."
            )

    @staticmethod
    def validate_slot_inputs(experts: "Experts", input_slots: object) -> None:
        if not isinstance(input_slots, Tensor) or input_slots.ndim != 4:
            raise ValueError("Expert slots require [batch, experts, slots, features].")
        if (
            input_slots.shape[0] == 0
            or input_slots.shape[1] != experts.num_experts
            or input_slots.shape[2] == 0
            or input_slots.shape[3] != experts.input_dim
        ):
            raise ValueError(
                "Expert slots require nonempty batches/slots and the configured "
                "expert count and input dimension."
            )
        _validate_adaptive_sequence_input(
            experts.expert_model_config,
            root="SoftMoE.expert_slots",
            sequence_length=input_slots.shape[2],
            input_order="BATCH_FIRST",
        )
