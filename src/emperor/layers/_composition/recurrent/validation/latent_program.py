from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor, nn

from emperor._validation import ConfigurationVisit, RecurrentSlotLayout
from emperor.layers._composition.recurrent.validation.projection import (
    RecurrentProjectionValidator,
)
from emperor.layers._composition.recurrent.validation.reasoning import (
    ReasoningValidator,
)
from emperor.layers._composition.recurrent.variants.latent_program.config import (
    LatentProgramRecurrentConfig,
)
from emperor.layers._composition.recurrent.variants.latent_program.state import (
    LatentProgramLayerState,
    SupportPairs,
)
from emperor.layers._composition.residual.config import AttentionResidualConfig

if TYPE_CHECKING:
    from emperor.layers._composition.recurrent.config import RecurrentLayerConfig


class LatentProgramValidator(ReasoningValidator):
    CONFIG = LatentProgramRecurrentConfig
    OPTIONAL_FIELDS = {
        *ReasoningValidator.OPTIONAL_FIELDS,
        "num_classes",
        "pair_encoder_config",
    }
    PROJECTION_VALIDATOR = RecurrentProjectionValidator

    @classmethod
    def validate_config(cls, cfg: RecurrentLayerConfig) -> None:
        super().validate_config(cfg)
        config = cast(LatentProgramRecurrentConfig, cfg)
        cls.validate_finite("step_size", config.step_size)
        if config.step_size <= 0:
            raise ValueError("step_size must be positive.")
        if type(config.stop_update_gradient_flag) is not bool:
            raise TypeError("stop_update_gradient_flag must be a boolean.")
        for key in ("max_support_pairs", "max_episode_elements"):
            cls.ITERATION_VALIDATOR.validate_positive_integer(key, getattr(config, key))
        if config.num_classes is not None:
            cls.ITERATION_VALIDATOR.validate_positive_integer(
                "num_classes", config.num_classes
            )
            if config.num_classes < 2:
                raise ValueError(
                    "num_classes must be at least two for categorical search."
                )
        width = cast(int, config.output_dim)
        pair_width = width + (config.num_classes or width)
        if width * pair_width > config.max_episode_elements:
            raise ValueError("Pair encoder dimensions exceed max_episode_elements.")
        if config.pair_encoder_config is not None:
            try:
                cls.PROJECTION_VALIDATOR.validate_template(
                    config.pair_encoder_config, pair_width, width
                )
            except (TypeError, ValueError) as error:
                raise type(error)(f"pair_encoder_config: {error}") from error
        if config.smooth_iteration_growth_flag:
            raise ValueError(
                "Latent program search selects a single incumbent. Disable smooth iteration growth."
            )
        if config.halting_config is not None or config.stopping_config is not None:
            raise ValueError(
                "The query is decoded only at the end of search. Disable halting and stopping_config."
            )
        if isinstance(config.residual_config, AttentionResidualConfig):
            raise ValueError(
                "Attention residual history would change the decoder across search steps."
            )
        for visit in ConfigurationVisit.walk(config, "latent_program"):
            cls.validate_independent_rows(visit)

    @staticmethod
    def validate_independent_rows(visit: ConfigurationVisit) -> None:
        for name in (
            "compression_config",
            "memory_config",
            "grouping_config",
            "sequence_expansion_config",
            "test_time_training_learning_rate",
        ):
            if getattr(visit.config, name, None) is not None:
                raise ValueError(
                    f"{visit.path}.{name} requires history or mixes support rows."
                )
        if getattr(visit.config, "capacity_factor", None):
            raise ValueError(f"{visit.path}.capacity_factor can couple separate tasks.")
        if hasattr(visit.config, "batch_first_flag") or getattr(
            visit.config, "causal_attention_mask_flag", False
        ):
            raise ValueError(
                f"{visit.path} requires sequence context. Use an independent row processor."
            )

    @staticmethod
    def validate_row_model(model: nn.Module) -> None:
        if getattr(model, "requires_sequence_input", False):
            raise ValueError(
                "Latent program search needs a pointwise processor without sequence context."
            )

    @classmethod
    def validate_state(cls, state: object, expected_feature_dim: int) -> None:
        if not isinstance(state, LatentProgramLayerState):
            raise TypeError(
                "Supply query and support pairs in LatentProgramLayerState."
            )
        super().validate_state(state, expected_feature_dim)
        x = state.hidden
        if x.ndim not in (2, 3) or x.numel() == 0 or not x.is_floating_point():
            raise ValueError(
                "Queries must be nonempty floating [B,D] or [B,Q,D] inputs."
            )
        if x.ndim == 3 and RecurrentSlotLayout.current_batch_first() is False:
            raise ValueError("Latent program queries use batch-first [B,Q,D] order.")

    @staticmethod
    def validate_episode(
        module: nn.Module,
        state: LatentProgramLayerState,
        config: LatentProgramRecurrentConfig,
    ) -> None:
        if any(child.training for child in module.modules()):
            raise ValueError(
                "Latent program search requires eval() on the controller, pair encoder and decoder."
            )
        x = state.hidden
        inputs = state.support_inputs
        targets = state.support_outputs
        if (
            not isinstance(cast(object, inputs), Tensor)
            or inputs.ndim != 3
            or inputs.size(0) != x.size(0)
            or inputs.size(2) != x.size(-1)
            or inputs.dtype != x.dtype
            or inputs.device != x.device
        ):
            raise ValueError(
                "support_inputs must match the query's batch, width, dtype and device in [B,S,D] order."
            )
        n, s, d = inputs.shape
        if s == 0 or s > config.max_support_pairs:
            raise ValueError(
                "Each episode requires between one and max_support_pairs demonstrations."
            )
        if (
            max(x.numel(), n * s * (d + (config.num_classes or d)))
            > config.max_episode_elements
        ):
            raise ValueError(
                "Query or support feature tensors exceed max_episode_elements."
            )
        shape = (n, s) if config.num_classes is not None else (n, s, d)
        dtype = torch.long if config.num_classes is not None else x.dtype
        if (
            not isinstance(cast(object, targets), Tensor)
            or targets.shape != shape
            or targets.dtype != dtype
            or targets.device != x.device
        ):
            raise ValueError(
                f"support_outputs must have shape {shape} and dtype {dtype} on the query device."
            )
        mask = state.support_mask
        if mask is not None:
            if (
                not isinstance(cast(object, mask), Tensor)
                or mask.shape != (n, s)
                or mask.dtype != torch.bool
                or mask.device != x.device
            ):
                raise ValueError(
                    "support_mask must be boolean [B,S] on the query device."
                )
            if not mask.any(1).all():
                raise ValueError("Every task needs at least one valid support pair.")
        if not x.isfinite().all():
            raise ValueError("Queries must be finite.")

    @staticmethod
    def validate_pairs(pairs: SupportPairs, classes: int | None) -> None:
        if not pairs.inputs.isfinite().all() or not pairs.outputs.isfinite().all():
            raise ValueError("All valid support inputs and outputs must be finite.")
        if (
            classes is not None
            and ((pairs.outputs < 0) | (pairs.outputs >= classes)).any()
        ):
            raise ValueError("Valid support_outputs labels must be in [0,num_classes).")

    @staticmethod
    def validate_readout_mode(modules: tuple[nn.Module, ...]) -> None:
        if any(child.training for module in modules for child in module.modules()):
            raise ValueError(
                "Use eval() on the bound task readout before latent program search."
            )

    @staticmethod
    def validate_logits(logits: object, rows: Tensor, classes: int) -> None:
        if (
            not isinstance(logits, Tensor)
            or logits.shape != (rows.size(0), classes)
            or logits.device != rows.device
            or not logits.is_floating_point()
        ):
            raise ValueError(
                "The bound task readout must return floating [rows,num_classes] logits on the query device."
            )

    @staticmethod
    def validate_finite_tensor(value: Tensor, name: str) -> None:
        if not value.isfinite().all():
            raise FloatingPointError(f"Non-finite {name} during latent program search.")

    @staticmethod
    def validate_derivative_path(score: Tensor) -> None:
        if not score.requires_grad:
            raise ValueError(
                "The support objective must be differentiable in the task code."
            )

    @classmethod
    def validate_gradient(cls, gradient: Tensor | None) -> None:
        if gradient is None:
            raise ValueError("The support objective must depend on the task code.")
        cls.validate_finite_tensor(gradient, "task code gradient")
