from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from emperor._validation import DistributedForward, ValidatorBase
from emperor.compression import Compression, CompressionAxisOptions, CompressionConfig
from emperor.layers import AttentionResidualConfig
from emperor.neuron._axons.validation import AxonsValidator
from emperor.neuron._evolution.validation import NucleusPromotionValidator
from emperor.neuron._nucleus.validation import NucleusValidator
from emperor.neuron._terminal.validation import Validator
from emperor.neuron._validation.common import NeuronValidationMixin
from emperor.supervision import SupervisionConfig

if TYPE_CHECKING:
    from emperor.config import ConfigBase
    from emperor.neuron._config import NeuronConfig
    from emperor.neuron._neuron.core import Neuron, SequenceState
    from emperor.neuron._nucleus import Nucleus


class NeuronValidator(ValidatorBase, NeuronValidationMixin):
    AXONS_VALIDATOR = AxonsValidator
    PROMOTION_VALIDATOR = NucleusPromotionValidator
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

    @staticmethod
    def validate_manual_attachment(model: Neuron) -> None:
        from emperor.sampler import RoutingBatch

        if model.boundary.busy or RoutingBatch.in_backward():
            raise RuntimeError(
                "Attach a student between batches after completing backward."
            )
        if torch.is_inference_mode_enabled():
            raise RuntimeError("Attach a trainable student outside inference mode.")
        if (
            torch.distributed.is_initialized()
            and torch.distributed.get_world_size() > 1
        ):
            raise RuntimeError("Student attachment requires a single rank.")
        if model.student_requires_preparation:
            raise RuntimeError(
                "Use cluster.prepare_student for this configured region."
            )

    @classmethod
    def validate_student_config(cls, model: Neuron, config: object) -> None:
        from emperor.neuron._config import NucleusConfig

        if model.student is not None:
            raise RuntimeError("The neuron already has an attached student.")
        if not isinstance(config, NucleusConfig):
            raise TypeError("attach_student requires a NucleusConfig.")
        cls.validate_nucleus_model_dimensions(replace(model.cfg, nucleus_config=config))
        if getattr(config.model_config, "embedding_dim", None) not in (
            None,
            model.terminal.input_dim,
        ):
            raise ValueError("Student embedding_dim must match terminal input_dim.")

    @staticmethod
    def validate_regional_signal(source: Tensor, output: Tensor) -> None:
        # A width-one result would otherwise broadcast over the entire route.
        if output.shape != source.shape:
            raise ValueError("A regional nucleus must preserve the signal shape.")

    @staticmethod
    def validate_regional_sequence(source: SequenceState, result: object) -> None:
        if not isinstance(result, type(source)):
            raise TypeError("A regional nucleus must preserve the sequence state type.")
        hidden = result.hidden
        if (
            hidden.ndim != 3
            or hidden.size(0) != source.hidden.size(0)
            or hidden.size(-1) != source.hidden.size(-1)
        ):
            raise ValueError(
                "A regional nucleus must preserve batch and feature dimensions."
            )

    @staticmethod
    def validate_student(model: Neuron, student: object) -> None:
        from emperor.neuron._nucleus import Nucleus

        if not isinstance(student, Nucleus):
            raise TypeError("The student config must build a Nucleus.")
        if not any(parameter.requires_grad for parameter in student.parameters()):
            raise ValueError("The student requires trainable parameters.")
        shared_parameters = set(model.parameters()).intersection(student.parameters())
        shared_buffers = set(model.buffers()).intersection(student.buffers())
        if shared_parameters or shared_buffers:
            raise ValueError(
                "The student must have independent parameters and buffers."
            )

    @staticmethod
    def validate_student_attached(student: Nucleus | None) -> None:
        if student is None:
            raise RuntimeError("Call attach_student before computing imitation_loss.")

    @staticmethod
    def validate_reference_topology(children: tuple[torch.nn.Module, ...]) -> None:
        from emperor.neuron._cluster.model import NeuronCluster

        # A reference pass can isolate counter buffers but cannot undo births or pruning.
        for child in children:
            if (
                isinstance(child, NeuronCluster)
                and child.training
                and (
                    child.growth_threshold is not None
                    or child.pruning_threshold is not None
                    or child.tracks_usage
                )
            ):
                raise RuntimeError(
                    "Call eval() on nested clusters with growth, pruning or usage tracking before imitation."
                )

    @staticmethod
    def validate_imitation_context(state: SequenceState) -> None:
        controller = getattr(state, "controller_state", None)
        if controller is not None and not isinstance(controller, Tensor):
            raise TypeError("Imitation requires a tensor controller state or None.")

    @classmethod
    def validate_imitation_sequence(
        cls, source: SequenceState, target: object, output: object
    ) -> None:
        if not isinstance(target, type(source)) or not isinstance(output, type(source)):
            raise TypeError("Both nuclei must return the input sequence state type.")
        cls.validate_imitation_outputs(source.hidden, target.hidden, output.hidden)
        if not torch.equal(
            target.resolve_expansion_padding_mask(),
            output.resolve_expansion_padding_mask(),
        ):
            raise ValueError("Imitation requires matching output token positions.")

    @staticmethod
    def validate_imitation_outputs(
        source: Tensor, target: object, output: object
    ) -> None:
        if not isinstance(target, Tensor) or not isinstance(output, Tensor):
            raise TypeError("Both nuclei must return tensor processing outputs.")
        if target.shape != source.shape or output.shape != source.shape:
            raise ValueError(
                "Imitation requires both outputs to match the input shape."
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

    @staticmethod
    def validate_change_boundary(site: Neuron, *, clustered: bool = False) -> None:
        from emperor.sampler import RoutingBatch

        if site.boundary.clustered and not clustered:
            raise RuntimeError(
                "Use the owning cluster for nucleus replacement and discard."
            )
        if (
            site.boundary.busy
            or RoutingBatch.in_backward()
            or torch.is_inference_mode_enabled()
        ):
            raise RuntimeError(
                "Finish forward and backward before changing a nucleus between batches."
            )
        if site.feedback is not None or site.updates is not None:
            raise RuntimeError("Replacement requires ordinary end-to-end learning.")
        if (
            torch.distributed.is_initialized()
            and torch.distributed.get_world_size() > 1
        ):
            raise RuntimeError("Nucleus replacement requires a single rank.")

    @classmethod
    def validate_student_optimizer(
        cls, site: Neuron, optimizer: torch.optim.Optimizer
    ) -> None:
        student = site.student
        cls.validate_student_attached(student)
        assert student is not None
        if not student.training or not torch.is_grad_enabled():
            raise RuntimeError(
                "train_student requires a training student with gradients enabled."
            )
        if (
            site.boundary.busy
            or torch.distributed.is_initialized()
            and torch.distributed.get_world_size() > 1
        ):
            raise RuntimeError("Train a student between batches on one rank.")
        actual = [p for group in optimizer.param_groups for p in group["params"]]
        expected = set(student.parameters())
        owners = set(actual)
        if (
            len(actual) != len(owners)
            or not owners <= expected
            or not expected.issuperset(optimizer.state)
            or not all(p in owners for p in expected if p.requires_grad)
        ):
            raise ValueError(
                "A student optimizer must own only this student and cover its trainable parameters."
            )

    @classmethod
    def validate_student_batch(cls, source: Tensor | SequenceState) -> None:
        if isinstance(source, Tensor):
            if not source.numel():
                raise ValueError("A student step requires a nonempty input.")
            return
        cls.validate_sequence_state("Neuron imitation input", source)
        if not (~source.resolve_expansion_padding_mask()).any():
            raise ValueError("A student step requires at least one valid token.")

    @staticmethod
    def validate_student_loss(loss: Tensor) -> None:
        if not torch.isfinite(loss):
            raise ValueError("Student imitation loss must be finite.")

    @staticmethod
    def validate_student_gradients(student: Nucleus) -> None:
        gradients = [p.grad for p in student.parameters() if p.grad is not None]
        if (
            not gradients
            or not torch.stack([torch.isfinite(g).all() for g in gradients]).all()
        ):
            raise ValueError("Student imitation needs finite gradients.")

    @staticmethod
    def validate_student_update(optimizer: torch.optim.Optimizer) -> None:
        # Even finite gradients can overflow a moment or the parameter itself.
        # A CPU step counter may accompany device-local weights and moments.
        checks: dict[torch.device, list[Tensor]] = {}
        for group in optimizer.param_groups:
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                state = optimizer.state.get(parameter, {})
                for value in (parameter, *state.values()):
                    if isinstance(value, Tensor) and value.is_floating_point():
                        checks.setdefault(value.device, []).append(
                            torch.isfinite(value.detach()).all()
                        )
        if any(not torch.stack(values).all() for values in checks.values()):
            raise ValueError("Student weights and optimizer state must stay finite.")

    @staticmethod
    def validate_replacement_replay() -> None:
        from emperor.sampler import RoutingBatch

        if RoutingBatch.in_backward():
            raise RuntimeError(
                "Nucleus replacement does not support activation checkpoint replay."
            )
