from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor

from emperor._validation import DistributedForward, ValidatorBase
from emperor.compression import Compression, CompressionAxisOptions, CompressionConfig
from emperor.layers import AttentionResidualConfig
from emperor.neuron._axons.validation import AxonsValidator
from emperor.neuron._nucleus.validation import NucleusValidator
from emperor.neuron._terminal.validation import Validator
from emperor.neuron._validation.common import NeuronValidationMixin
from emperor.supervision import SupervisionConfig

if TYPE_CHECKING:
    from emperor.config import ConfigBase
    from emperor.neuron._config import NeuronConfig
    from emperor.neuron._neuron.core import Neuron


class NeuronValidator(ValidatorBase, NeuronValidationMixin):
    AXONS_VALIDATOR = AxonsValidator
    NUCLEUS_VALIDATOR = NucleusValidator
    TERMINAL_VALIDATOR = Validator

    OPTIONAL_FIELDS = {
        "coordinate_embedding_flag",
        "sequence_compression_config",
        "supervision_configs",
        "sequence_residual_config",
    }

    @classmethod
    def validate(cls, cfg: NeuronConfig) -> None:
        cls.validate_required_fields(cfg)
        cls.validate_field_types(cfg)
        if cfg.supervision_configs is not None:
            SupervisionConfig.resolve_many(
                cfg.supervision_configs,
                location=f"{type(cfg).__name__}.supervision_configs",
            )
        cls.validate_coordinate_embedding_options(cfg)
        cls.validate_nucleus_model_dimensions(cfg)
        assert cfg.terminal_config is not None and cfg.nucleus_config is not None
        width = cfg.terminal_config.input_dim
        cls.validate_sequence_compression(
            cfg.sequence_compression_config, cfg.nucleus_config.model_config, width
        )
        cls.validate_sequence_residual(cfg.sequence_residual_config, width)
        cls.validate_axons_memory_dimensions(cfg)
        cls.validate_terminal_composition(cfg)

    @staticmethod
    def validate_sequence_compression(
        compression: object, model_config: ConfigBase | None, width: int | None
    ) -> None:
        if compression is None:
            return
        if not isinstance(compression, CompressionConfig):
            raise TypeError("sequence_compression_config requires CompressionConfig.")
        if compression.axis is CompressionAxisOptions.FEATURE:
            raise ValueError(
                "Neuron sequence_compression_config requires SEQUENCE compression."
            )
        if compression.input_dim not in (None, width):
            raise ValueError(
                "sequence_compression_config.input_dim must match terminal_config.input_dim."
            )
        from emperor.transformer import SequenceExpansion

        assert model_config is not None
        Compression.VALIDATOR.validate_enclosed(compression, model_config)
        SequenceExpansion.VALIDATOR.validate_fixed_token_output(
            model_config, "Neuron sequence compression"
        )

    @classmethod
    def validate_sequence_residual(cls, residual: object, width: int | None) -> None:
        if residual is None:
            return
        if not isinstance(residual, AttentionResidualConfig):
            raise TypeError(
                "sequence_residual_config requires AttentionResidualConfig."
            )
        if residual.residual_dim != width:
            raise ValueError(
                "sequence_residual_config.residual_dim must match terminal_config.input_dim."
            )

        cls.validate_child_config(residual.registry_owner(), residual)

    @classmethod
    def validate_coordinate_embedding_options(cls, cfg: NeuronConfig) -> None:
        flag = cfg.coordinate_embedding_flag
        if flag is None:
            return
        cls.__validate_embedding_flag(flag)
        if not flag:
            return
        assert cfg.terminal_config is not None
        terminal_input_dim = cfg.terminal_config.input_dim
        if terminal_input_dim is not None and terminal_input_dim < 3:
            raise ValueError(
                "coordinate_embedding_flag requires terminal_config.input_dim "
                "of at least 3 so every coordinate axis receives at least one "
                f"encoding channel, received input_dim={terminal_input_dim}."
            )

    @staticmethod
    def __validate_embedding_flag(value: object) -> None:
        if not isinstance(value, bool):
            raise TypeError(
                "coordinate_embedding_flag must be a bool for NeuronConfig, "
                f"got {type(value).__name__}."
            )

    @classmethod
    def validate_nucleus_model_dimensions(cls, cfg: NeuronConfig) -> None:
        assert cfg.nucleus_config is not None and cfg.terminal_config is not None
        cls.NUCLEUS_VALIDATOR.validate_config(cfg.nucleus_config)
        nucleus_model_config = cfg.nucleus_config.model_config
        terminal_input_dim = cfg.terminal_config.input_dim
        for dimension_name in ("input_dim", "output_dim"):
            configured_dimension = getattr(nucleus_model_config, dimension_name, None)
            if configured_dimension is None:
                continue
            if configured_dimension != terminal_input_dim:
                raise ValueError(
                    "nucleus_config.model_config must preserve the terminal "
                    "feature dimension for NeuronConfig, received "
                    f"{dimension_name}={configured_dimension} and terminal "
                    f"input_dim={terminal_input_dim}."
                )

    @classmethod
    def validate_axons_memory_dimensions(cls, cfg: NeuronConfig) -> None:
        assert cfg.axons_config is not None and cfg.terminal_config is not None
        cls.AXONS_VALIDATOR.validate_config(cfg.axons_config)
        memory_config = cfg.axons_config.memory_config
        if memory_config is None:
            return
        if memory_config.input_dim is None:
            raise ValueError(
                "axons_config.memory_config.input_dim is required for NeuronConfig, "
                "received None."
            )
        terminal_input_dim = cfg.terminal_config.input_dim
        if memory_config.input_dim != terminal_input_dim:
            raise ValueError(
                "axons_config.memory_config.input_dim must preserve the terminal "
                "feature dimension for NeuronConfig, received memory input_dim="
                f"{memory_config.input_dim} and terminal input_dim="
                f"{terminal_input_dim}."
            )

    @classmethod
    def validate_terminal_composition(cls, cfg: NeuronConfig) -> None:
        assert cfg.terminal_config is not None
        cls.TERMINAL_VALIDATOR.validate_config_composition(cfg.terminal_config)

    @classmethod
    def validate_forward_input(cls, input: Tensor) -> None:
        cls.validate_tensor_rank("Neuron input", input, 2)

    @classmethod
    def validate_sequence_input(cls, model: Neuron, hidden: Tensor) -> None:
        cls.validate_tensor_rank("Neuron sequence input", hidden, 3)
        cls.validate_feature_dimension(model, hidden)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            cls.validate_distributed_sequence(model)

    @classmethod
    def validate_distributed_sequence(cls, model: Neuron) -> None:
        if model.sequence_compressor is not None:
            DistributedForward.check_conditional(
                model.sequence_compressor, model.nucleus
            )
        memory = getattr(model.axons, "memory_model", None)
        if memory is not None:
            DistributedForward.check_conditional(memory)

    @staticmethod
    def validate_feature_dimension(model: Neuron, input: Tensor) -> None:
        input_dim = model.terminal.input_dim
        if input.shape[-1] != input_dim:
            raise ValueError(
                "Neuron input feature dimension must match terminal_config.input_dim, "
                f"received input_dim={input_dim} and input shape {tuple(input.shape)}."
            )

    @staticmethod
    def validate_route_halting_model(model: object) -> None:
        from emperor.halting import AdaptiveComputationTime

        if not isinstance(model, AdaptiveComputationTime):
            raise TypeError("A winning Neuron requires an ACT route predictor.")

    @staticmethod
    def validate_tensor_compression(model: Neuron) -> None:
        if model.sequence_compressor is not None:
            raise ValueError(
                "Neuron sequence compression requires whole-sequence input."
            )
