from dataclasses import fields
from typing import TYPE_CHECKING

import torch
from torch.types import Tensor

from emperor._validation import ValidatorBase
from emperor.augmentations.adaptive_parameters._validation import (
    AdaptiveGeneratorValidatorBase,
)
from emperor.augmentations.adaptive_parameters._biases.config import AdditiveDynamicBiasConfig, MultiplicativeDynamicBiasConfig
from emperor.layers import ActivationOptions

if TYPE_CHECKING:
    from emperor.augmentations.adaptive_parameters._biases.base import (
        DynamicBiasAbstract,
    )


class DynamicBiasValidator(AdaptiveGeneratorValidatorBase, ValidatorBase):
    OPTIONAL_FIELDS = {"bank_expansion_factor", "decay_config"}

    @classmethod
    def validate_generator_stack(cls, config):
        from emperor.layers import Layer, LayerStack, LayerStackConfig
        from emperor.linears import LinearLayer

        if not isinstance(config, LayerStackConfig):
            raise TypeError("Active generator must use a LayerStackConfig.")
        if config.registry_owner() is not LayerStack:
            raise ValueError("Active generator must use an ordinary LayerStack.")
        layer = config.layer_config
        if layer is None or layer.registry_owner() is not Layer:
            raise ValueError("Active generator must use ordinary feed-forward Layers.")
        if (
            layer.layer_model_config is None
            or layer.layer_model_config.registry_owner() is not LinearLayer
        ):
            raise ValueError("Active generator must wrap ordinary LinearLayer configs.")
        for owner in (config, layer):
            for name in (
                "gate_config",
                "halting_config",
                "memory_config",
                "shared_gate_config",
                "shared_halting_config",
                "shared_memory_config",
            ):
                if getattr(owner, name, None) is not None:
                    raise ValueError(f"Active generator does not support {name}.")
        if config.hidden_dim is not None and (
            type(config.hidden_dim) is not int or config.hidden_dim <= 0
        ):
            raise ValueError("Generator hidden_dim must be a positive integer.")

    @classmethod
    def validate(cls, model: "DynamicBiasAbstract") -> None:
        cls.validate_initialization_fields(model)
        cls.validate_gate_activation(model.cfg)
        cls.validate_variant_config(model)
        cls.validate_model_config(model.cfg)

    @classmethod
    def validate_initialization_fields(cls, model: "DynamicBiasAbstract") -> None:
        cls.validate_required_fields(model.cfg)
        cls.validate_field_types(model.cfg)
        cls.validate_dimensions(
            input_dim=model.cfg.input_dim,
            output_dim=model.cfg.output_dim,
        )
        cls.validate_decay_parameters(model.cfg)

    @classmethod
    def validate_variant_config(cls, model: "DynamicBiasAbstract") -> None:
        from emperor.augmentations.adaptive_parameters._biases.variants.weighted_bank import (
            WeightedBankDynamicBias,
        )

        if isinstance(model, WeightedBankDynamicBias):
            cls.validate_bank_expansion_factor(model)

    @staticmethod
    def validate_bank_expansion_factor(model: "DynamicBiasAbstract") -> None:
        from emperor.augmentations.adaptive_parameters._options import (
            BankExpansionFactorOptions,
        )

        factor = model.cfg.bank_expansion_factor
        if factor is None or not isinstance(factor, BankExpansionFactorOptions):
            raise ValueError(
                f"{type(model).__name__} requires bank_expansion_factor to be a "
                f"BankExpansionFactorOptions value, received {factor!r}."
            )
        if factor == BankExpansionFactorOptions.DISABLED:
            raise ValueError(
                f"{type(model).__name__} requires bank_expansion_factor > 0, "
                f"received {factor}. "
                f"Use FACTOR_OF_ONE, FACTOR_OF_TWO, FACTOR_OF_THREE, or "
                f"FACTOR_OF_FOUR."
            )

    @staticmethod
    def validate_gate_activation(cfg) -> None:
        if not isinstance(cfg, (AdditiveDynamicBiasConfig, MultiplicativeDynamicBiasConfig)):
            return
        gate_activation = cfg.gate_activation
        if gate_activation is None:
            raise ValueError(f"gate_activation is required for {type(cfg).__name__}, received None")
        if not isinstance(gate_activation, ActivationOptions):
            raise TypeError(
                f"gate_activation must be ActivationOptions for "
                f"{type(cfg).__name__}, got {type(gate_activation).__name__}"
            )

    @staticmethod
    def ensure_parameters_exist(bias_params: Tensor | None) -> None:
        if bias_params is None:
            raise ValueError(
                "bias_params must not be None. Provide a valid bias tensor for "
                "this dynamic bias strategy."
            )


class MatrixBiasMixtureValidator(DynamicBiasValidator):
    @classmethod
    def validate(cls, model) -> None:
        cls.validate_initialization_config(model.cfg)

    @classmethod
    def validate_initialization_config(cls, cfg) -> None:
        cls.validate_config_fields(cfg)
        for name in ("input_dim", "output_dim", "num_experts"):
            value = getattr(cfg, name)
            if type(value) is not int or value <= 0:
                raise ValueError(
                    f"{name} must be a positive integer, received {value!r}."
                )
        cls.validate_field_types(cfg)
        cls.validate_decay_parameters(cfg)
        cls.validate_generator_stack(cfg.model_config)

    @staticmethod
    def validate_config_fields(cfg) -> None:
        unsupported = (
            vars(cfg).keys() - {field.name for field in fields(cfg)} - {"_passed_args"}
        )
        if unsupported & {"top_k", "sampler_config"}:
            raise ValueError(
                "Legacy MatrixBiasMixture options top_k and sampler_config are "
                "incompatible with dense routing. Configure model_config and num_experts."
            )
        if unsupported:
            raise ValueError(
                "Complete parameter bank config contains unsupported fields."
            )

    @staticmethod
    def validate_matching_value(name, value, expected):
        if value is not None and (
            type(value) is not type(expected) or value != expected
        ):
            raise ValueError(f"{name} must match {expected!r}, received {value!r}.")

    @classmethod
    def validate_forward_inputs(cls, model, bias_params, context):
        if (
            not isinstance(context, Tensor)
            or context.ndim != 2
            or context.shape[-1] != model.input_dim
        ):
            raise ValueError(
                "Matrix mixture context must have shape [contexts, input_dim]."
            )
        cls.ensure_parameters_exist(bias_params)
        cls.validate_bias_params(model, bias_params, context)
