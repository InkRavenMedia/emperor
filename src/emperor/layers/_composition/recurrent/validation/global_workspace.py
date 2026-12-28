from __future__ import annotations

from typing import TYPE_CHECKING, cast

from torch import nn

from emperor._validation import ConfigurationVisit
from emperor.config import ConfigBase
from emperor.layers._composition.recurrent.config import RecurrentCompositionConfig
from emperor.layers._composition.recurrent.validation.reasoning import (
    ReasoningValidator,
)
from emperor.layers._composition.recurrent.variants.global_workspace.config import (
    GlobalWorkspaceRecurrentConfig,
)

if TYPE_CHECKING:
    from torch import Tensor

    from emperor.layers._composition.recurrent.config import RecurrentLayerConfig
    from emperor.layers._state import LayerState


class GlobalWorkspaceValidator(ReasoningValidator):
    CONFIG = GlobalWorkspaceRecurrentConfig
    ROLE_FIELDS = ("write_config", "read_config", "gate_projection_config")
    OPTIONAL_FIELDS = {*ReasoningValidator.OPTIONAL_FIELDS, *ROLE_FIELDS, "top_k"}

    @classmethod
    def validate_config(cls, cfg: RecurrentLayerConfig) -> None:
        super().validate_config(cfg)
        config = cast(GlobalWorkspaceRecurrentConfig, cfg)
        cls.ITERATION_VALIDATOR.validate_positive_integer(
            "workspace_slots", config.workspace_slots
        )
        cls.ITERATION_VALIDATOR.validate_positive_integer(
            "max_workspace_elements", config.max_workspace_elements
        )
        cls.validate_size(
            1,
            1,
            cast(int, config.output_dim),
            config.workspace_slots,
            config.max_workspace_elements,
        )
        if config.top_k is not None:
            cls.ITERATION_VALIDATOR.validate_positive_integer("top_k", config.top_k)
        if type(config.gated_workspace_flag) is not bool:
            raise TypeError("gated_workspace_flag must be a boolean.")
        if (
            not config.gated_workspace_flag
            and config.gate_projection_config is not None
        ):
            raise ValueError(
                "gate_projection_config requires gated_workspace_flag=True."
            )
        for field in cls.ROLE_FIELDS:
            role = getattr(config, field)
            if role is not None and (
                not isinstance(role, ConfigBase)
                or isinstance(role, RecurrentCompositionConfig)
            ):
                raise TypeError(f"{field} requires a pointwise ConfigBase template.")
        if config.stopping_config is not None:
            raise ValueError(
                "Disable stopping_config. Shared answer stopping can couple specialists."
            )
        for visit in ConfigurationVisit.walk(config, "global_workspace"):
            cls.validate_isolation(visit)

    @staticmethod
    def validate_isolation(visit: ConfigurationVisit) -> None:
        cfg = visit.config
        if getattr(cfg, "causal_attention_mask_flag", False):
            raise ValueError(
                f"{visit.path} uses causal attention. Global writes require unrestricted evidence."
            )
        if hasattr(cfg, "cross_attention_config"):
            raise ValueError(
                f"{visit.path} is a decoder. Use a noncausal encoder or pointwise block."
            )
        for key in (
            "compression_config",
            "sequence_expansion_config",
            "grouping_config",
            "test_time_training_learning_rate",
        ):
            if getattr(cfg, key, None) is not None:
                raise ValueError(
                    f"{visit.path}.{key} can mix or resize private specialist rows. Disable it."
                )
        if getattr(cfg, "capacity_factor", None):
            raise ValueError(
                f"{visit.path}.capacity_factor must be zero to avoid competition across private rows."
            )
        if hasattr(cfg, "batch_first_flag") and not visit.path.startswith(
            "global_workspace.block_config"
        ):
            raise ValueError(
                f"{visit.path} must process independent rows. Put sequence models in block_config."
            )

    @staticmethod
    def validate_private_modules(model: nn.Module) -> None:
        if any(
            isinstance(
                child,
                (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm),
            )
            for child in model.modules()
        ):
            raise ValueError(
                "Batch normalization would couple private specialist rows."
            )

    @classmethod
    def validate_state(cls, state: object, expected_feature_dim: int) -> None:
        super().validate_state(state, expected_feature_dim)
        state = cast("LayerState", state)
        if state.hidden.ndim not in (2, 3):
            raise ValueError(
                "Global workspace requires [batch, features] or a rank-three sequence."
            )
        if hasattr(state, "target_attention_mask") or getattr(
            state, "causal_prefix_flag", False
        ):
            raise ValueError(
                "Global workspace cannot expose a causal decoder's future positions."
            )

    @staticmethod
    def validate_size(
        batch: int, tokens: int, width: int, slots: int, maximum: int
    ) -> None:
        if batch * max(tokens, width) * slots > maximum:
            raise ValueError(
                "workspace_slots exceed max_workspace_elements for this batch, length or width."
            )

    @staticmethod
    def validate_visibility(
        causal: bool, hidden: Tensor, padding: Tensor | None
    ) -> None:
        if causal:
            raise ValueError(
                "Global workspace cannot preserve causal visibility. Use unrestricted inputs."
            )
        if padding is not None and padding.device != hidden.device:
            raise ValueError(
                "The padding mask and specialist inputs must share a device."
            )

    @staticmethod
    def validate_attention_limits(
        hidden: Tensor, limits: tuple[tuple[int, int], ...]
    ) -> None:
        for batch_size, sequence_length in limits:
            if hidden.size(0) > batch_size:
                raise ValueError(
                    f"Global workspace exceeds the block's batch_size ({batch_size})."
                )
            if hidden.ndim == 3 and hidden.size(1) > sequence_length:
                raise ValueError(
                    f"Global workspace exceeds the block's sequence_length ({sequence_length})."
                )
