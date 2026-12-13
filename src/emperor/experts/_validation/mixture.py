"""Configuration and input contracts shared by independent mixture algorithms."""

from dataclasses import replace
from typing import TYPE_CHECKING, Generic, TypeVar, cast

from torch import Tensor

from emperor._validation import ValidatorBase
from emperor.experts._config import MixtureOfExpertsConfig

if TYPE_CHECKING:
    from emperor.experts._base import MixtureOfExperts


_Config = TypeVar("_Config", bound=MixtureOfExpertsConfig)


class MixtureOfExpertsValidator(ValidatorBase, Generic[_Config]):
    CONFIG_TYPE: type[MixtureOfExpertsConfig] = MixtureOfExpertsConfig

    @classmethod
    def validate_config_type(cls, cfg: object) -> None:
        if type(cfg) is not cls.CONFIG_TYPE:
            raise TypeError(
                "Configuration Error: `cfg` must be of type "
                f"{cls.CONFIG_TYPE.__name__}, received type {type(cfg).__name__}"
            )

    @classmethod
    def validate_overrides_type(cls, overrides: object) -> None:
        if overrides is not None and type(overrides) is not cls.CONFIG_TYPE:
            raise TypeError(
                "Configuration Error: `overrides` must be of type "
                f"{cls.CONFIG_TYPE.__name__} or None, received type "
                f"{type(overrides).__name__}"
            )

    @classmethod
    def validate(cls, model: "MixtureOfExperts") -> None:
        cls._validate_configuration(cast(_Config, model.cfg))

    @classmethod
    def validate_config(cls, cfg: _Config, *, input_dim: int, output_dim: int) -> None:
        """Preflight a layer template using the dimensions supplied by the stack."""
        cls.validate_config_type(cfg)
        cls._validate_configuration(
            replace(cfg, input_dim=input_dim, output_dim=output_dim)
        )

    @classmethod
    def _validate_configuration(cls, cfg: _Config) -> None:
        from emperor.layers import LayerStackConfig, RecurrentCompositionConfig

        cls.validate_required_fields(cfg)
        cls.validate_field_types(cfg)
        if not isinstance(
            cfg.expert_model_config, (LayerStackConfig, RecurrentCompositionConfig)
        ):
            raise TypeError(
                "Configuration Error: 'expert_model_config' must be of type "
                "LayerStackConfig or RecurrentCompositionConfig, received type "
                f"{type(cfg.expert_model_config).__name__}"
            )
        cls.validate_positive_integer("input_dim", cfg.input_dim)
        cls.validate_positive_integer("output_dim", cfg.output_dim)
        cls.validate_positive_integer("num_experts", cfg.num_experts)

    @staticmethod
    def validate_positive_integer(name: str, value: int | None) -> None:
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(
                f"Configuration Error: '{name}' must be a positive integer, "
                f"received {value!r}."
            )

    @staticmethod
    def grouping_child_boundaries(config: MixtureOfExpertsConfig) -> dict[str, str]:
        return {"expert_model_config": "expert"}

    @staticmethod
    def validate_external_probabilities_are_not_given(
        probabilities: Tensor | None,
        indices: Tensor | None,
    ) -> None:
        if indices is not None or probabilities is not None:
            raise ValueError(
                "`probabilities` and `indices` must both be None when the "
                "MixtureOfExperts layer owns routing. Providing external routing "
                "inputs where they are not expected is not allowed."
            )
