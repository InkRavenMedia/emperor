import copy
from dataclasses import replace
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from emperor._validation import DistributedForward, ValidatorBase
from emperor.neuron._neuron.validation import NeuronValidator
from emperor.neuron._options import (
    NeuronHaltingOwnerOptions,
    NeuronSequenceRoutingOptions,
)
from emperor.neuron._validation.common import NeuronValidationMixin

if TYPE_CHECKING:
    from emperor.halting import HaltingConfig
    from emperor.neuron._cluster.model import NeuronCluster
    from emperor.neuron._config import NeuronClusterConfig, NeuronConfig, TerminalConfig


class NeuronClusterValidator(ValidatorBase, NeuronValidationMixin):
    NEURON_VALIDATOR = NeuronValidator

    OPTIONAL_FIELDS = {
        "learning_config",
        "stopping_config",
        "sequence_routing_mode",
        "sequence_preserve_positions",
        "routing_balance_loss_weight",
        "beam_width",
        "entry_sampler_config",
        "escape_driven_growth_flag",
        "growth_cooldown_steps",
        "growth_local_maturity_flag",
        "growth_threshold",
        "growth_warmup_steps",
        "max_total_growths",
        "halting_config",
        "halting_owner",
        "initial_x_axis_total_neurons",
        "initial_y_axis_total_neurons",
        "initial_z_axis_total_neurons",
        "mitosis_initialization_flag",
        "pruning_threshold",
    }

    @classmethod
    def validate(cls, model: "NeuronCluster") -> None:
        cls.validate_required_fields(model.cfg)
        cls.validate_field_types(model.cfg)
        assert model.cfg.neuron_config is not None
        cls.NEURON_VALIDATOR.validate(
            cls.__neuron_config_with_validation_positions(model.cfg.neuron_config)
        )
        cls.validate_positive_integer(
            "x_axis_total_neurons",
            model.cfg.x_axis_total_neurons,
        )
        cls.validate_positive_integer(
            "y_axis_total_neurons",
            model.cfg.y_axis_total_neurons,
        )
        cls.validate_positive_integer(
            "z_axis_total_neurons",
            model.cfg.z_axis_total_neurons,
        )
        cls.validate_initial_grid_dimensions(model.cfg)
        cls.validate_positive_integer(
            "max_steps",
            model.cfg.max_steps,
        )
        cls.validate_beam_width(model.cfg.beam_width)
        cls.validate_growth_threshold(model.cfg.growth_threshold)
        cls.validate_pruning_threshold(model.cfg.pruning_threshold)
        cls.validate_growth_placement_options(model.cfg)
        cls.validate_growth_budget_options(model.cfg)
        cls.validate_growth_warmup_steps(model.cfg)
        cls.validate_halting_owner(model.cfg)
        cls.validate_halting_config(model.cfg)
        cls.validate_sequence_routing(model.cfg)
        if model.cfg.stopping_config is not None:
            cls.validate_stopping(model.cfg)
        if model.cfg.learning_config is not None:
            cls.validate_learning(model.cfg)

    @classmethod
    def validate_stopping(cls, cfg: "NeuronClusterConfig") -> None:
        from emperor.halting import ContinuousStabilityConfig, PredictionConfig

        stopping: object = getattr(cfg, "stopping_config", None)
        if not isinstance(stopping, (PredictionConfig, ContinuousStabilityConfig)):
            raise TypeError("Expected a prediction stopping policy.")
        if cfg.max_steps is not None and stopping.min_steps > cfg.max_steps + 1:
            raise ValueError("min_steps exceeds the cluster round limit.")
        if (
            cfg.sequence_routing_mode is NeuronSequenceRoutingOptions.SEQUENTIAL
            or cfg.beam_width not in (None, 1)
            or cfg.halting_config is not None
        ):
            raise ValueError(
                "Prediction stopping requires learned routing, beam width one and no weighted gate."
            )
        if cls.__uses_readiness_vote(cfg):
            raise ValueError("Prediction stopping cannot replace a readiness vote.")

    @staticmethod
    def __uses_readiness_vote(cfg: "NeuronClusterConfig") -> bool:
        from emperor.neuron._config import LocalSequenceLearningConfig
        from emperor.neuron._exit import WeightedReadinessVoteConfig

        return isinstance(
            cfg.learning_config, LocalSequenceLearningConfig
        ) and isinstance(cfg.learning_config.exit, WeightedReadinessVoteConfig)

    @staticmethod
    def validate_learning(cfg: "NeuronClusterConfig") -> None:
        from emperor.neuron._config import LocalSequenceLearningConfig
        from emperor.sampler import SamplerConfig

        if not isinstance(cfg.learning_config, LocalSequenceLearningConfig):
            raise TypeError("learning_config must be a LocalSequenceLearningConfig.")
        if cfg.sequence_routing_mode not in (
            None,
            NeuronSequenceRoutingOptions.LEARNED,
        ):
            raise ValueError(
                "Local learning requires learned encoder or tensor routing."
            )
        if cfg.beam_width not in (None, 1):
            raise ValueError("Local learning requires beam_width=1.")
        if cfg.halting_config is not None:
            raise ValueError("Local learning replaces cluster halting_config.")
        if cfg.routing_balance_loss_weight:
            raise ValueError(
                "Local learning requires zero routing_balance_loss_weight."
            )
        assert cfg.neuron_config is not None and cfg.max_steps is not None
        terminal = cfg.neuron_config.terminal_config
        assert terminal is not None and terminal.input_dim is not None
        if terminal.routing_tree_config is not None:
            raise ValueError("Local learning requires a flat Terminal sampler.")
        for sampler in (terminal.sampler_config, cfg.entry_sampler_config):
            if isinstance(sampler, SamplerConfig) and any(
                (
                    sampler.coefficient_of_variation_loss_weight,
                    sampler.switch_loss_weight,
                    sampler.zero_centred_loss_weight,
                    sampler.mutual_information_loss_weight,
                )
            ):
                raise ValueError(
                    "Local learning requires zero routing sampler penalties."
                )
        cfg.learning_config.validate(terminal.input_dim, cfg.max_steps)

    @staticmethod
    def validate_conditional_forward(model: "NeuronCluster") -> None:
        if not model.training:
            if model.cfg.stopping_config is not None:
                # This cluster can call the enclosing task's prediction
                # head, even when that head is outside the routed subtree.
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
            # The order is fixed, but site compression and memory can skip work.
            for site in model.cluster.values():
                cls.__validate_sequential_site(site)
            return

        # Walk conditional roots separately. A child of the unconditional
        # entry sampler can also be registered under a conditional site.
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
        # A wrapper may delegate to one or more live Neurons.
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

    @classmethod
    def validate_sequence_routing(cls, cfg: "NeuronClusterConfig") -> None:
        mode = cfg.sequence_routing_mode
        if mode is not None and type(mode) is not NeuronSequenceRoutingOptions:
            raise TypeError(
                "sequence_routing_mode must be a NeuronSequenceRoutingOptions value."
            )
        positions = cfg.sequence_preserve_positions
        if positions is not None and type(positions) is not bool:
            raise TypeError("sequence_preserve_positions must be a bool.")
        assert (
            cfg.neuron_config is not None
            and cfg.neuron_config.terminal_config is not None
        )
        terminal = cfg.neuron_config.terminal_config
        cls.__validate_routing_samplers(cfg, terminal)
        cfg.validate_routing_balance_loss_weight(
            cfg.routing_balance_loss_weight,
            mode,
            has_routing_tree=terminal.routing_tree_config is not None,
        )
        if mode is None:
            cls.__validate_tensor_components(cfg.neuron_config)
            return

        residual = cfg.neuron_config.sequence_residual_config
        if residual is not None and residual.block_size != 1:
            raise ValueError(
                "Between-neuron residual history stores one source per round (block_size=1)."
            )
        if mode is NeuronSequenceRoutingOptions.SEQUENTIAL:
            cls.__validate_sequential_route(cfg)
        elif cfg.halting_config is not None:
            cls.__validate_sequence_halting(cfg.halting_config)

    @classmethod
    def __validate_routing_samplers(
        cls, cfg: "NeuronClusterConfig", terminal: "TerminalConfig"
    ) -> None:
        from emperor.sampler import CentroidRouterConfig, SamplerConfig

        winner_act = cfg.halting_owner is NeuronHaltingOwnerOptions.WINNING_NEURON
        if winner_act and terminal.routing_tree_config is not None:
            raise ValueError("WINNING_NEURON requires a flat Terminal sampler.")
        for sampler in (terminal.sampler_config, cfg.entry_sampler_config):
            if not isinstance(sampler, SamplerConfig) or not sampler.has_routing_policy:
                continue
            if isinstance(sampler.router_config, CentroidRouterConfig):
                if winner_act:
                    raise ValueError(
                        "WINNING_NEURON requires probabilities, not signed centroid gates."
                    )
                if cfg.beam_width not in (None, 1) or cls.__uses_readiness_vote(cfg):
                    raise ValueError(
                        "Signed centroid gates require beam width one and no readiness vote."
                    )
            if (
                cfg.sequence_routing_mode
                not in (None, NeuronSequenceRoutingOptions.LEARNED)
                or cfg.routing_balance_loss_weight
            ):
                raise ValueError(
                    "Routing variants require learned routing and zero routing_balance_loss_weight."
                )

    @staticmethod
    def __validate_tensor_components(neuron: "NeuronConfig") -> None:
        if neuron.sequence_compression_config is not None:
            raise ValueError(
                "Neuron sequence compression requires whole-sequence routing."
            )
        if neuron.sequence_residual_config is not None:
            raise ValueError(
                "Neuron sequence residuals require whole-sequence routing."
            )

    @staticmethod
    def __validate_sequential_route(cfg: "NeuronClusterConfig") -> None:
        if cfg.beam_width not in (None, 1):
            raise ValueError("Multi-route sequence beams require learned routing.")
        if any(
            value is not None
            for value in (
                cfg.growth_threshold,
                cfg.pruning_threshold,
                cfg.halting_config,
            )
        ):
            raise ValueError(
                "Sequential routing requires fixed membership and completes every neuron visit; use learned routing for growth, pruning or cluster halting."
            )

    @staticmethod
    def __validate_sequence_halting(halting: "HaltingConfig") -> None:
        from emperor.halting import (
            AdaptiveComputationTimeConfig,
            SoftHaltingConfig,
            StickBreakingConfig,
        )

        if not isinstance(
            halting,
            (StickBreakingConfig, SoftHaltingConfig, AdaptiveComputationTimeConfig),
        ):
            raise ValueError(
                "Whole-sequence outer halting requires stick-breaking, soft halting or ACT."
            )

    @staticmethod
    def __neuron_config_with_validation_positions(
        neuron_config: "NeuronConfig",
    ) -> "NeuronConfig":
        from emperor.neuron._config import TerminalConfig

        terminal_config = neuron_config.terminal_config
        if not isinstance(terminal_config, TerminalConfig):
            return neuron_config
        if all(
            getattr(terminal_config, field_name) is not None
            for field_name in (
                "x_axis_position",
                "y_axis_position",
                "z_axis_position",
            )
        ):
            return neuron_config
        resolved_neuron_config = copy.deepcopy(neuron_config)
        assert resolved_neuron_config.terminal_config is not None
        for field_name in (
            "x_axis_position",
            "y_axis_position",
            "z_axis_position",
        ):
            if getattr(resolved_neuron_config.terminal_config, field_name) is None:
                setattr(
                    resolved_neuron_config.terminal_config,
                    field_name,
                    0,
                )
        return resolved_neuron_config

    @classmethod
    def validate_initial_grid_dimensions(cls, cfg: "NeuronClusterConfig") -> None:
        initial_capacity_pairs = (
            (
                "initial_x_axis_total_neurons",
                cfg.initial_x_axis_total_neurons,
                "x_axis_total_neurons",
                cfg.x_axis_total_neurons,
            ),
            (
                "initial_y_axis_total_neurons",
                cfg.initial_y_axis_total_neurons,
                "y_axis_total_neurons",
                cfg.y_axis_total_neurons,
            ),
            (
                "initial_z_axis_total_neurons",
                cfg.initial_z_axis_total_neurons,
                "z_axis_total_neurons",
                cfg.z_axis_total_neurons,
            ),
        )
        for (
            initial_dimension_name,
            initial_dimension,
            capacity_name,
            capacity,
        ) in initial_capacity_pairs:
            if initial_dimension is None:
                continue
            cls.validate_positive_integer(initial_dimension_name, initial_dimension)
            assert capacity is not None
            if initial_dimension > capacity:
                raise ValueError(
                    f"{initial_dimension_name} cannot exceed {capacity_name}, "
                    f"received {initial_dimension_name}={initial_dimension} and "
                    f"{capacity_name}={capacity}."
                )

    @classmethod
    def validate_beam_width(cls, beam_width: int | None) -> None:
        if beam_width is None:
            return
        cls.validate_positive_integer("beam_width", beam_width)

    @classmethod
    def validate_growth_threshold(cls, growth_threshold: int | None) -> None:
        if growth_threshold is None:
            return
        cls.validate_positive_integer("growth_threshold", growth_threshold)

    @classmethod
    def validate_pruning_threshold(cls, pruning_threshold: int | None) -> None:
        if pruning_threshold is None:
            return
        cls.validate_positive_integer("pruning_threshold", pruning_threshold)

    @staticmethod
    def validate_growth_placement_options(cfg: "NeuronClusterConfig") -> None:
        growth_flag_fields = (
            ("growth_local_maturity_flag", cfg.growth_local_maturity_flag),
            ("escape_driven_growth_flag", cfg.escape_driven_growth_flag),
            ("mitosis_initialization_flag", cfg.mitosis_initialization_flag),
        )
        for flag_name, flag_value in growth_flag_fields:
            if flag_value is None:
                continue
            if type(flag_value) is not bool:
                raise TypeError(
                    f"{flag_name} must be a bool for NeuronClusterConfig, "
                    f"got {type(flag_value).__name__}."
                )
            if flag_value and cfg.growth_threshold is None:
                raise ValueError(
                    f"{flag_name} requires growth_threshold to be set for "
                    "NeuronClusterConfig; growth options have no effect when "
                    "growth is disabled."
                )

    @classmethod
    def validate_growth_budget_options(cls, cfg: "NeuronClusterConfig") -> None:
        growth_budget_fields = (
            ("growth_cooldown_steps", cfg.growth_cooldown_steps),
            ("max_total_growths", cfg.max_total_growths),
        )
        for budget_name, budget_value in growth_budget_fields:
            if budget_value is None:
                continue
            cls.validate_positive_integer(budget_name, budget_value)
            if cfg.growth_threshold is None:
                raise ValueError(
                    f"{budget_name} requires growth_threshold to be set for "
                    "NeuronClusterConfig; growth options have no effect when "
                    "growth is disabled."
                )

    @classmethod
    def validate_growth_warmup_steps(cls, cfg: "NeuronClusterConfig") -> None:
        if cfg.growth_warmup_steps is None:
            return
        cls.validate_positive_integer("growth_warmup_steps", cfg.growth_warmup_steps)
        if cfg.growth_threshold is None:
            raise ValueError(
                "growth_warmup_steps requires growth_threshold to be set for "
                "NeuronClusterConfig; growth options have no effect when "
                "growth is disabled."
            )

    @staticmethod
    def validate_halting_owner(cfg: "NeuronClusterConfig") -> None:
        owner = cfg.halting_owner
        if owner is None or owner is NeuronHaltingOwnerOptions.CLUSTER:
            return
        if owner is not NeuronHaltingOwnerOptions.WINNING_NEURON:
            raise TypeError("halting_owner requires a NeuronHaltingOwnerOptions value.")
        from emperor.halting import (
            AdaptiveComputationTime,
            AdaptiveComputationTimeConfig,
            HaltingHiddenStateModeOptions,
        )

        if cfg.sequence_routing_mode is not NeuronSequenceRoutingOptions.LEARNED:
            raise ValueError(
                "WINNING_NEURON requires LEARNED encoder sequence routing."
            )
        if cfg.beam_width not in (None, 1):
            raise ValueError("WINNING_NEURON requires beam_width=1.")
        halting = cfg.halting_config
        if not isinstance(halting, AdaptiveComputationTimeConfig) or (
            halting.registry_owner() is not AdaptiveComputationTime
        ):
            raise ValueError("WINNING_NEURON requires AdaptiveComputationTimeConfig.")
        if halting.hidden_state_mode is not HaltingHiddenStateModeOptions.RAW:
            raise ValueError("WINNING_NEURON requires RAW route continuation.")
        assert (
            cfg.neuron_config is not None
            and cfg.neuron_config.terminal_config is not None
        )
        AdaptiveComputationTime.VALIDATOR.validate_gate_template(
            halting.halting_gate_config, cfg.neuron_config.terminal_config.input_dim
        )

    @classmethod
    def validate_halting_config(cls, cfg: "NeuronClusterConfig") -> None:
        halting_config = cfg.halting_config
        if halting_config is None:
            return

        halting_model_type = cls.__resolve_halting_model_type(halting_config)
        cls.__validate_halting_lifecycle(halting_config, halting_model_type)
        cls.__validate_halting_owner_steps(
            halting_config, halting_model_type, getattr(cfg, "max_steps", None)
        )
        cls.__validate_halting_input_dimension(cfg, halting_config)
        assert (
            cfg.neuron_config is not None
            and cfg.neuron_config.terminal_config is not None
        )
        resolved = replace(
            halting_config, input_dim=cfg.neuron_config.terminal_config.input_dim
        )
        cls.validate_child_config(halting_model_type, resolved)

    @staticmethod
    def __resolve_halting_model_type(halting_config: object) -> type:
        from emperor.halting import HaltingConfig

        if not isinstance(halting_config, HaltingConfig):
            raise TypeError(
                "halting_config must be an instance of HaltingConfig for "
                f"NeuronClusterConfig, got {type(halting_config).__name__}"
            )
        try:
            return halting_config.registry_owner()
        except NotImplementedError as registry_error:
            raise ValueError(
                "halting_config must be a concrete halting config for "
                "NeuronClusterConfig"
            ) from registry_error

    @staticmethod
    def __validate_halting_lifecycle(
        halting_config: "HaltingConfig",
        halting_model_type: object,
    ) -> None:
        from emperor.halting import HaltingBase

        implements_halting_interface = (
            isinstance(halting_model_type, type)
            and issubclass(halting_model_type, HaltingBase)
            and halting_model_type.implements_halting_interface()
        )
        if not implements_halting_interface:
            halting_model_name = (
                halting_model_type.__name__
                if isinstance(halting_model_type, type)
                else type(halting_model_type).__name__
            )
            raise ValueError(
                f"halting_config {type(halting_config).__name__} builds "
                f"{halting_model_name}, which does not implement the HaltingBase "
                "lifecycle required by NeuronCluster"
            )

    @staticmethod
    def __validate_halting_owner_steps(
        halting_config: "HaltingConfig",
        halting_model_type: type,
        max_steps: int | None,
    ) -> None:
        validator = getattr(halting_model_type, "VALIDATOR", None)
        validate_owner_step_contract = getattr(
            validator,
            "validate_owner_step_contract",
            None,
        )
        if callable(validate_owner_step_contract):
            validate_owner_step_contract(
                halting_config,
                owner_step_limit=max_steps + 1
                if max_steps is not None
                and getattr(halting_model_type, "supports_forced_remainder", False)
                else None,
                owner_name="NeuronClusterConfig",
            )

    @staticmethod
    def __validate_halting_input_dimension(
        cfg: "NeuronClusterConfig",
        halting_config: "HaltingConfig",
    ) -> None:
        assert (
            cfg.neuron_config is not None
            and cfg.neuron_config.terminal_config is not None
        )
        terminal_input_dim = cfg.neuron_config.terminal_config.input_dim
        if (
            halting_config.input_dim is not None
            and halting_config.input_dim != terminal_input_dim
        ):
            raise ValueError(
                "halting_config.input_dim must match "
                "neuron_config.terminal_config.input_dim for NeuronClusterConfig, "
                f"got halting_config.input_dim={halting_config.input_dim} and "
                f"terminal input_dim={terminal_input_dim}."
            )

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
