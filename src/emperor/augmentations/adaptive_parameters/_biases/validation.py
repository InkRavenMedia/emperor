from collections.abc import Iterable
from typing import TYPE_CHECKING

from torch.types import Tensor

from emperor._validation import ValidatorBase
from emperor.augmentations.adaptive_parameters._validation import (
    AdaptiveGeneratorValidatorBase,
)
from emperor.layers import ActivationOptions

if TYPE_CHECKING:
    from emperor.augmentations.adaptive_parameters._biases.base import (
        DynamicBiasAbstract,
    )
    from emperor.augmentations.adaptive_parameters._biases.config import (
        DynamicBiasConfig,
    )


class DynamicBiasValidator(AdaptiveGeneratorValidatorBase, ValidatorBase):
    OPTIONAL_FIELDS = {"decay_config"}

    @classmethod
    def validate(cls, model: "DynamicBiasAbstract") -> None:
        cls.validate_generator_config_fields(model.cfg)
        cls.validate_model_config(model.cfg)

    @classmethod
    def validate_generator_config_fields(cls, cfg: "DynamicBiasConfig") -> None:
        super().validate_generator_config_fields(cfg)
        cls.validate_decay_parameters(cfg)

    @staticmethod
    def ensure_parameters_exist(bias_params: Tensor | None) -> None:
        if bias_params is None:
            raise ValueError(
                "bias_params must not be None. Provide a valid bias tensor for "
                "this dynamic bias strategy."
            )

    @staticmethod
    def validate_gate_activation(gate_activation: object) -> None:
        if gate_activation is not None and not isinstance(
            gate_activation, ActivationOptions
        ):
            raise TypeError("gate_activation must be ActivationOptions.")


class WeightedBankDynamicBiasValidator(DynamicBiasValidator):
    OPTIONAL_FIELDS = DynamicBiasValidator.OPTIONAL_FIELDS | {"bank_expansion_factor"}

    @classmethod
    def validate_generator_config_fields(cls, cfg: "DynamicBiasConfig") -> None:
        super().validate_generator_config_fields(cfg)
        cls.validate_bank_expansion_factor(cfg)


class MatrixBiasMixtureValidator(DynamicBiasValidator):
    @classmethod
    def validate(cls, model) -> None:
        cls.validate_initialization_config(model.cfg)

    @classmethod
    def validate_initialization_config(cls, cfg) -> None:
        cls.validate_config_fields(cfg)
        cls.validate_matrix_mixture_dimensions(cfg)
        cls.validate_field_types(cfg)
        cls.validate_decay_parameters(cfg)
        cls.validate_generator_stack(cfg.model_config)

    @classmethod
    def validate_config_fields(cls, cfg) -> None:
        unsupported = cls.unsupported_config_fields(cfg)
        if unsupported & {"top_k", "sampler_config"}:
            raise ValueError(
                "Legacy MatrixBiasMixture options top_k and sampler_config are "
                "incompatible with dense routing. Configure model_config and num_experts."
            )
        if unsupported:
            raise ValueError(
                "Complete parameter bank config contains unsupported fields."
            )

    @classmethod
    def validate_forward_inputs(cls, model, bias_params, context) -> None:
        cls.validate_matrix_mixture_context(model, context)
        cls.ensure_parameters_exist(bias_params)
        cls.validate_bias_params(model, bias_params, context)

    @staticmethod
    def validate_checkpoint_keys(state_dict: Iterable[str], prefix: str) -> None:
        if any(key.startswith(f"{prefix}sampler.") for key in state_dict):
            raise RuntimeError(
                f"Legacy MatrixBiasMixture sampler checkpoint at {prefix or '<root>'} "
                "is incompatible with dense scorer state."
            )
