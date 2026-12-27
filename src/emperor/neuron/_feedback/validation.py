from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from emperor._validation import AdaptiveGroupingTraversal
from emperor.linears import LinearLayerConfig
from emperor.neuron._options import NeuronFeedbackOptions

if TYPE_CHECKING:
    from torch import Tensor

    from .config import NeuronFeedbackConfig


class FeedbackValidator:
    @classmethod
    def validate(cls, config: NeuronFeedbackConfig, width: int) -> None:
        from .config import IndependentFeedbackConfig, SharedFeedbackConfig

        if type(width) is not int or width <= 0:
            raise ValueError("Feedback width must be a positive integer.")
        option = config.feedback_option
        cls._require_type("feedback_option", option, NeuronFeedbackOptions)
        if option is NeuronFeedbackOptions.DISABLED:
            raise ValueError(
                "DISABLED requires the cluster learning_config to be absent."
            )
        cls._validate_roles(config)

        projections = config.projections
        cls._require_type(
            "projections",
            projections,
            (IndependentFeedbackConfig, SharedFeedbackConfig),
        )
        if isinstance(projections, SharedFeedbackConfig):
            cls._validate_projection("trunk", projections.trunk, width)
        heads = projections.readouts()
        for name, settings, projection in (
            ("reconstruction", config.reconstruction, heads.reconstruction),
            ("memory", config.memory, heads.memory),
            ("synthetic", config.synthetic, heads.synthetic),
        ):
            if (settings is None) != (projection is None):
                raise ValueError(
                    f"Provide a {name} projection exactly when {name} is enabled."
                )
            if projection is not None:
                cls._validate_projection(name, projection, width)

    @classmethod
    def _validate_roles(cls, config: NeuronFeedbackConfig) -> None:
        from .config import (
            DirectInputGradientConfig,
            InputReconstructionConfig,
            PreviousVisitSumConfig,
        )

        option = config.feedback_option
        for name, enabled, settings, expected in (
            (
                "reconstruction",
                option.uses_reconstruction,
                config.reconstruction,
                InputReconstructionConfig,
            ),
            ("memory", option.uses_memory, config.memory, PreviousVisitSumConfig),
            (
                "synthetic",
                option.uses_synthetic,
                config.synthetic,
                DirectInputGradientConfig,
            ),
        ):
            if enabled != (settings is not None):
                raise ValueError(
                    f"{name} settings must match feedback_option {option.name}."
                )
            if settings is not None:
                cls._require_type(name, settings, expected)

        if config.reconstruction is not None:
            cls._validate_weight("reconstruction.weight", config.reconstruction.weight)
        if config.memory is not None:
            cls._validate_weight("memory.weight", config.memory.weight)
        if config.synthetic is not None:
            cls._validate_weight("injection_weight", config.synthetic.injection_weight)
            cls._validate_weight("return_weight", config.synthetic.return_weight)

    @staticmethod
    def _require_type(
        name: str, value: object, expected: type | tuple[type, ...]
    ) -> None:
        if not isinstance(value, expected):
            raise TypeError(
                f"Invalid feedback {name} configuration: {type(value).__name__}."
            )

    @staticmethod
    def _validate_weight(name: str, value: float) -> None:
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be a finite nonnegative number.")

    @staticmethod
    def _validate_projection(name: str, config: object, width: int) -> None:
        if not isinstance(config, LinearLayerConfig):
            raise TypeError(f"Feedback {name} requires a LinearLayerConfig.")
        if type(config.bias_flag) is not bool:
            raise TypeError(f"Feedback {name} requires a Boolean bias_flag.")
        for axis in ("input_dim", "output_dim"):
            size = getattr(config, axis)
            if size is not None and (type(size) is not int or size != width):
                raise ValueError(f"Feedback {name}.{axis} must match width {width}.")
        traversal = AdaptiveGroupingTraversal(config, name)
        for path, augmentation in traversal.configs():
            if augmentation is not getattr(
                config, "adaptive_augmentation_config", None
            ):
                raise ValueError(
                    f"Feedback does not support nested grouping at {path}."
                )
            grouping = getattr(augmentation, "grouping_config", None)
            if grouping is None or grouping.scope.name != "SEQUENCE":
                raise ValueError(
                    f"Feedback {name} requires SEQUENCE grouping to isolate images."
                )

    @staticmethod
    def validate_inputs(
        hidden: Tensor,
        valid: Tensor,
        width: int,
        memory_input: Tensor | None,
        memory_valid: Tensor | None,
    ) -> None:
        if hidden.ndim != 3 or hidden.size(-1) != width:
            raise ValueError("Feedback requires [batch, length, width] features.")
        if valid.shape != hidden.shape[:2] or valid.dtype != torch.bool:
            raise ValueError(
                "Feedback requires a Boolean [batch, length] validity mask."
            )
        if (memory_input is None) != (memory_valid is None):
            raise ValueError("memory_input and memory_valid must be supplied together.")
        if memory_input is not None and memory_input.shape != hidden.shape:
            raise ValueError("memory_input must match current features.")
        if memory_valid is not None and (
            memory_valid.shape != valid.shape or memory_valid.dtype != torch.bool
        ):
            raise ValueError("memory_valid must be a matching Boolean mask.")

    @staticmethod
    def validate_sequence_length(sequence_length: int | None, valid: Tensor) -> None:
        if sequence_length != valid.size(1):
            raise ValueError("Feedback sequence_length must match the routed sequence.")

    @staticmethod
    def validate_trailing_padding(valid: Tensor) -> None:
        if (valid[:, 1:] & ~valid[:, :-1]).any():
            raise ValueError("Grouped feedback requires trailing padding.")
