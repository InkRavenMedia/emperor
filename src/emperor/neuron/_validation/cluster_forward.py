from collections.abc import Mapping
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from emperor._validation import DistributedForward
from emperor.neuron._cluster.routing.validation import SequenceRoutingValidator
from emperor.neuron._neuron.validation import NeuronValidator
from emperor.neuron._options import (
    NeuronHaltingOwnerOptions,
    NeuronSequenceRoutingOptions,
)
from emperor.neuron._validation.common import NeuronValidationMixin

if TYPE_CHECKING:
    from emperor.neuron._cluster.model import NeuronCluster


class ClusterForwardValidationMixin(NeuronValidationMixin):
    NEURON_VALIDATOR = NeuronValidator
    SEQUENCE_VALIDATOR = SequenceRoutingValidator

    @classmethod
    def validate_attention_memory_ownership(
        cls,
        memory_roles: Mapping[tuple[torch.device, int], int],
        active_roles: Mapping[tuple[torch.device, int], int],
        cluster_roles: Mapping[tuple[torch.device, int], int],
    ) -> None:
        if not memory_roles:
            raise ValueError(
                "The active nucleus has no attention source memory parameters."
            )
        if any(active_roles.get(key) != count for key, count in memory_roles.items()):
            raise ValueError(
                "Attention source memory parameters cannot be shared with a frozen role."
            )
        cls.validate_frozen_ownership(active_roles, cluster_roles)

    @staticmethod
    def validate_frozen_ownership(
        active_roles: Mapping[tuple[torch.device, int], int],
        cluster_roles: Mapping[tuple[torch.device, int], int],
    ) -> None:
        if any(cluster_roles.get(key) != count for key, count in active_roles.items()):
            raise ValueError(
                "A protected neuron cannot share parameters "
                "with its student, another neuron or a cluster-owned component."
            )

    @staticmethod
    def validate_memory_trainability(
        parameters: Mapping[torch.nn.Parameter, tuple[torch.device, int]],
        memory_ids: set[tuple[torch.device, int]],
    ) -> None:
        # A distinct view can carry a different requires_grad flag while
        # sharing the same memory weights with an optimizer-visible tensor.
        flags: dict[tuple[torch.device, int], bool] = {}
        for parameter, key in parameters.items():
            if key in memory_ids:
                trainable = parameter.requires_grad
                if flags.setdefault(key, trainable) != trainable:
                    raise ValueError(
                        "Trainable attention memory cannot share storage with a frozen parameter."
                    )

    @staticmethod
    def validate_usage_tracking(freezing: bool = False) -> None:
        from emperor.sampler import RoutingBatch

        if (
            torch.distributed.is_available()
            and torch.distributed.is_initialized()
            and torch.distributed.get_world_size() > 1
        ):
            raise ValueError("Regional usage tracking requires single-rank training.")
        if freezing and RoutingBatch.in_backward():
            raise RuntimeError(
                "Regional freezing, evolution and replacement do not support activation checkpoint replay."
            )

    @classmethod
    def validate_usage_boundary(cls, in_forward: bool) -> None:
        from emperor.neuron._learning.batch import LocalLearningBatch
        from emperor.sampler import RoutingBatch

        cls.validate_usage_tracking()
        if (
            in_forward
            or RoutingBatch.in_backward()
            or torch.is_inference_mode_enabled()
            or LocalLearningBatch.is_active()
        ):
            raise RuntimeError(
                "Change a neuron's policy between batches, outside forward, backward, "
                "local learning and inference mode."
            )

    @staticmethod
    def validate_conditional_forward(model: "NeuronCluster") -> None:
        if not model.training:
            if model.cfg.stopping_config is not None:
                from emperor.halting import TaskReadout

                TaskReadout.check_bound_modules()
            return
        if (
            model.growth_threshold is None
            and model.pruning_threshold is None
            and model.learning_config is None
        ):
            return
        if torch.distributed.get_world_size() > 1:
            raise ValueError(
                "Conditional multi-rank routing requires nested clusters with "
                "fixed membership and no local training, or children in eval mode. "
                "Ranks can make different numbers of calls or mix unrelated collectives."
            )

    @classmethod
    def validate_distributed_route(cls, model: "NeuronCluster") -> None:
        if model.sequence_routing_mode is NeuronSequenceRoutingOptions.SEQUENTIAL:
            for site in model.cluster.values():
                cls.__validate_sequential_site(site)
            return

        conditional: list[torch.nn.Module] = [model.cluster]
        if model.halting_model is not None:
            conditional.append(model.halting_model)
        skips_empty_entry = model.learning_config is not None or (
            model.sequence_routing_mode is NeuronSequenceRoutingOptions.LEARNED
            and (
                model.beam_width > 1
                or model.halting_owner is NeuronHaltingOwnerOptions.WINNING_NEURON
            )
        )
        if skips_empty_entry:
            conditional.append(model.entry_sampler)
        DistributedForward.check_conditional(*conditional)

    @classmethod
    def __validate_sequential_site(cls, site: torch.nn.Module) -> None:
        from emperor.neuron._neuron.core import Neuron

        if isinstance(site, Neuron):
            cls.NEURON_VALIDATOR.validate_distributed_sequence(site)
            return
        for child in site.modules():
            if isinstance(child, Neuron):
                cls.NEURON_VALIDATOR.validate_distributed_sequence(child)

    @staticmethod
    def validate_local_training(state: object) -> None:
        from emperor.transformer import TransformerEncoderLayerState

        if isinstance(state, torch.Tensor):
            hidden = state
        elif isinstance(state, TransformerEncoderLayerState):
            hidden = state.hidden
        else:
            raise TypeError(
                "Local learning requires a tensor or TransformerEncoderLayerState."
            )
        if hidden.dtype not in (
            torch.float32,
            torch.float64,
        ) or torch.is_autocast_enabled(hidden.device.type):
            raise ValueError(
                "Local learning requires FP32 training or FP64 gradient checks."
            )
        if (
            torch.distributed.is_initialized()
            and torch.distributed.get_world_size() > 1
        ):
            raise ValueError("Local learning requires single-device training.")

    @staticmethod
    def validate_forward_input(input: object) -> None:
        if not isinstance(input, Tensor):
            raise TypeError(
                "NeuronCluster input must be a Tensor, "
                f"received {type(input).__name__}."
            )
        if input.dim() < 2:
            raise ValueError(
                "NeuronCluster input must be a feature-last tensor with at least "
                f"2 dimensions, received shape {tuple(input.shape)}."
            )

    @staticmethod
    def validate_serialized_state(state: dict[str, object]) -> None:
        required = {"_NeuronCluster__routing", "neuron_config", "sequence_routing_mode"}
        if not required.issubset(state):
            raise RuntimeError(
                "Unsupported NeuronCluster serialization. Use a current checkpoint."
            )

    @staticmethod
    def validate_serialized_learning_identity(
        saved: Tensor | None, configured: Tensor | None
    ) -> None:
        if (saved is None) != (configured is None) or (
            saved is not None
            and configured is not None
            and not torch.equal(saved.cpu(), configured.cpu())
        ):
            raise RuntimeError(
                "Serialized NeuronCluster learning policy does not match its identity."
            )

    @classmethod
    def validate_input(
        cls, model: "NeuronCluster", input: object, return_trace: bool = False
    ) -> None:
        if return_trace and model.beam_width > 1:
            raise NotImplementedError(
                "return_trace is not supported when beam_width > 1; route "
                "traces describe a single chosen branch per sample and beams "
                "have no such branch."
            )
        if isinstance(input, Tensor):
            if model.sequence_routing_mode is not None:
                raise TypeError(
                    "A whole-sequence cluster expects a TransformerEncoderLayerState "
                    "or TransformerDecoderLayerState."
                )
            cls.validate_forward_input(input)
            cls.validate_input_feature_dimension(input, model.input_dim)
            if model.learning_config is not None and model.training:
                cls.validate_local_training(input)
            return
        cls.validate_sequence_state("NeuronCluster input", input)
        if model.learning_config is not None and model.training:
            cls.validate_local_training(input)
        if model.sequence_routing_mode is None:
            raise ValueError(
                "A sequence routing mode is required for transformer states."
            )

    @staticmethod
    def validate_input_feature_dimension(input: Tensor, input_dim: int) -> None:
        if input.shape[-1] != input_dim:
            raise ValueError(
                "NeuronCluster input feature dimension must match "
                "neuron_config.terminal_config.input_dim, received "
                f"input_dim={input_dim} and input shape {tuple(input.shape)}."
            )

    @staticmethod
    def validate_reference_inference(model: "NeuronCluster") -> None:
        from emperor.neuron._exit import WeightedReadinessVoteConfig

        if (
            model.training
            or model.beam_width != 1
            or model.sequence_routing_mode is NeuronSequenceRoutingOptions.SEQUENTIAL
            or model.halting_model is not None
            or model.halting_owner is NeuronHaltingOwnerOptions.WINNING_NEURON
            or model.cfg.stopping_config is not None
            or (
                model.learning_config is not None
                and isinstance(model.learning_config.exit, WeightedReadinessVoteConfig)
            )
        ):
            raise ValueError(
                "Reference inference requires a single route without another exit policy."
            )

    @staticmethod
    def validate_reference_tensor_rank(input: Tensor) -> None:
        if input.ndim != 2:
            raise ValueError(
                "Reference inference requires one tensor row per sample ID."
            )

    @classmethod
    def validate_reference_encoder(cls, input: object) -> None:
        from emperor.transformer import TransformerEncoderLayerState

        if (
            not isinstance(input, TransformerEncoderLayerState)
            or input.hidden.ndim != 3
        ):
            raise ValueError("Reference inference requires aligned encoder samples.")
        cls.SEQUENCE_VALIDATOR.validate_masks(
            input.hidden, input.key_padding_mask, input.attention_mask
        )

    @staticmethod
    def validate_reference_padding(padding: Tensor) -> None:
        if padding.all(1).any():
            raise ValueError(
                "Reference inference requires at least one valid position per sample."
            )
