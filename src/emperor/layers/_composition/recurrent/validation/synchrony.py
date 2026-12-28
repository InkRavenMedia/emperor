from __future__ import annotations

from typing import TYPE_CHECKING, cast

from emperor._validation import ConfigurationVisit
from emperor.layers._composition.recurrent.validation.projection import (
    RecurrentProjectionValidator,
)
from emperor.layers._composition.recurrent.validation.reasoning import (
    ReasoningValidator,
)
from emperor.layers._composition.recurrent.variants.synchrony.config import (
    SynchronyRecurrentConfig,
)

if TYPE_CHECKING:
    from torch import Tensor

    from emperor.layers._composition.recurrent.config import RecurrentLayerConfig


class SynchronyValidator(ReasoningValidator):
    CONFIG = SynchronyRecurrentConfig
    PROJECTION_VALIDATOR = RecurrentProjectionValidator
    OPTIONAL_FIELDS = {
        *ReasoningValidator.OPTIONAL_FIELDS,
        "neuron_hidden_dim",
        "action_neurons",
        "output_neurons",
        "query_config",
        "observation_config",
        "synapse_input_config",
        "readout_config",
    }

    @classmethod
    def validate_config(cls, cfg: RecurrentLayerConfig) -> None:
        super().validate_config(cfg)
        config = cast(SynchronyRecurrentConfig, cfg)
        width = cast(int, config.output_dim)
        for key in (
            "history_length",
            "max_synchrony_elements",
            "action_neurons",
            "output_neurons",
            "neuron_hidden_dim",
        ):
            value = getattr(config, key)
            if value is not None:
                cls.ITERATION_VALIDATOR.validate_positive_integer(key, value)
        for key in ("action_neurons", "output_neurons"):
            if getattr(config, key) is not None and getattr(config, key) > width:
                raise ValueError(f"{key} must not exceed the processing width.")
        action, answer = config.selected_neurons(True), config.selected_neurons(False)
        incoming = action * (action + 1) // 2
        outgoing = answer * (answer + 1) // 2
        for template, source in (
            (config.query_config, incoming),
            (config.observation_config, width),
            (config.synapse_input_config, width * 2),
            (config.readout_config, outgoing),
        ):
            if template is not None:
                cls.PROJECTION_VALIDATOR.validate_template(template, source, width)
        peak = max(
            2 * width,
            incoming,
            outgoing,
            2 * config.history_length * (config.neuron_hidden_dim or 1),
        )
        if width * peak > config.max_synchrony_elements:
            raise ValueError(
                "Private or projection weights exceed max_synchrony_elements."
            )
        for visit in ConfigurationVisit.walk(config.block_config, "block_config"):
            if getattr(visit.config, "causal_attention_mask_flag", False):
                raise ValueError(
                    "Synchrony observation banks require noncausal attention."
                )
            if getattr(visit.config, "sequence_expansion_config", None) is not None:
                raise ValueError(
                    "Synchrony histories require stable sites. Disable sequence expansion."
                )

    @staticmethod
    def validate_bank(first: Tensor, causal: bool, per_site: int, maximum: int) -> None:
        if first.ndim not in (2, 3):
            raise ValueError(
                "Synchrony expects one feature vector or a sequence per example."
            )
        if causal:
            raise ValueError("Synchrony requires a noncausal observation bank.")
        tokens = first.size(1) if first.ndim == 3 else 1
        if first.size(0) * tokens * max(per_site, tokens + 1) > maximum:
            raise ValueError(
                "Observation scores or histories exceed max_synchrony_elements."
            )

    @staticmethod
    def validate_alignment(output: Tensor, activation: Tensor) -> None:
        if output.shape != activation.shape:
            raise ValueError(
                "Synchrony requires each block call to preserve all neuron sites."
            )
