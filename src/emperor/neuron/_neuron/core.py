from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor
from torch.optim import Optimizer

from emperor.compression import Compression, CompressionConfig
from emperor.layers import LayerConfig, LayerState
from emperor.neuron._axons import Axons
from emperor.neuron._config import NeuronConfig
from emperor.neuron._evolution.boundary import NucleusBoundary, NucleusRegistration
from emperor.neuron._feedback import NeuronFeedback
from emperor.neuron._learning import LocalLearningPass
from emperor.neuron._neuron.imitation import NucleusImitation
from emperor.neuron._neuron.validation import NeuronValidator
from emperor.neuron._nucleus import Nucleus
from emperor.neuron._options import NeuronUpdateOptions
from emperor.neuron._terminal import Terminal
from emperor.neuron._terminal.core import RouteObserver
from emperor.neuron._update import VisitOptimizer, VisitOptimizerConfig
from emperor.nn import Module

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Protocol

    from emperor.halting import AdaptiveComputationTime, HaltingConfig
    from emperor.layers import LayerStack
    from emperor.linears import LinearAbstract
    from emperor.neuron._config import LocalSequenceLearningConfig, NucleusConfig
    from emperor.transformer import (
        TransformerDecoderLayerState,
        TransformerEncoderLayerState,
    )

    SequenceState = TransformerEncoderLayerState | TransformerDecoderLayerState

    class _ModuleState(Protocol):
        def __setstate__(self, state: dict[str, object]) -> None: ...

    class _ResidualHistory(Protocol):
        next_source_padding: Tensor | None

        def append(self, source: Tensor, /) -> None: ...

    class _SequenceResidual(Protocol):
        def new_state(self, source: Tensor, /) -> _ResidualHistory: ...

        def __call__(
            self,
            current: Tensor,
            previous: Tensor,
            /,
            *,
            residual_state: _ResidualHistory,
        ) -> Tensor: ...


class Neuron(Module):
    supervision_site = "NEURON"
    nucleus_region_index: int | None = None
    student_requires_preparation = False
    detach_output = False
    introduction_length = 0
    advance_experts: Callable[[float], None] | None = None
    COORDINATE_EMBEDDING_FREQUENCY_BASE = 10000.0
    VALIDATOR = NeuronValidator

    batch_counter: Tensor
    processed_batches: Tensor
    evolution_stage: Tensor
    imitation_steps: Tensor
    active_identity: Tensor
    retired_processor_roles: dict[int, str] | None = None
    introduced_experts: Tensor
    introduction_progress: Tensor
    student_experts: Tensor
    updates_resumed: Tensor
    atrophy_counter: Tensor
    coordinate_embedding: Tensor | None
    warmup_remaining_steps: Tensor
    routed_training_calls: Tensor
    growth_parent_coordinate: Tensor

    def __init__(
        self,
        cfg: NeuronConfig,
        overrides: NeuronConfig | None = None,
    ) -> None:
        super().__init__()
        self.VALIDATOR.validate_config_types(cfg, overrides, NeuronConfig)
        self.cfg: NeuronConfig = self._override_config(cfg, overrides)
        self.VALIDATOR.validate(self.cfg)
        self.coordinate_embedding_flag: bool = bool(self.cfg.coordinate_embedding_flag)
        self.__initialize_components()
        self.student: Nucleus | None = None
        self.boundary = NucleusBoundary()
        self.route_halting_model: AdaptiveComputationTime | None = None
        self.feedback: NeuronFeedback | None = None
        self.readiness: LinearAbstract | LayerStack | None = None
        self.updates: VisitOptimizer | None = None
        self.__initialize_counters()
        self.__register_coordinate_embedding()

    def __setstate__(self, state: dict[str, object]) -> None:
        cast("_ModuleState", super()).__setstate__(state)
        if not hasattr(self, "boundary"):
            self.boundary = NucleusBoundary()
        if not hasattr(self, "student"):
            self.student = None
        if getattr(self, "updates", None) is not None:
            VisitOptimizer.install_hooks(self)

    def attach_student(self, config: NucleusConfig) -> Nucleus:
        """Register an independent processor without changing normal visits.

        Build a dedicated optimizer over the returned nucleus's parameters.
        For strict state_dict restores, attach the same architecture first.
        """
        self.VALIDATOR.validate_manual_attachment(self)
        student = self.build_student(config)
        NucleusRegistration.attach(self, student)
        return student

    def build_student(self, config: NucleusConfig) -> Nucleus:
        """Build without registering so a checkpoint load can stage its changes."""
        self.VALIDATOR.validate_student_config(self, config)
        student = cast(Nucleus, deepcopy(config).build())
        self.VALIDATOR.validate_student(self, student)
        self.__prepare_heads(self.nucleus, student)
        return student

    def build_processor(self, config: NucleusConfig) -> Nucleus:
        """Place an unregistered replacement on this neuron's device."""
        active = cast(Nucleus, deepcopy(config).build())
        self.__prepare_heads(self.nucleus, active)
        return active

    def imitation_loss(self, input: Tensor | SequenceState) -> Tensor:
        """Mean squared error against the active processor before axons and routing.

        For sequences, the target includes any compression and restoration.
        Compare corresponding unpadded tokens. Only the student receives
        gradients. Its schedule advances in train mode and freezes in eval.
        Set dynamic clusters in the active processor to eval before imitation.
        """
        return NucleusImitation(self).loss(input)

    def evaluate_student(self, input: Tensor | SequenceState) -> Tensor:
        """Measure held-out error with both processors in isolated evaluation mode."""
        return NucleusImitation(self).evaluate(input)

    def train_student(
        self, input: Tensor | SequenceState, optimizer: Optimizer
    ) -> Tensor:
        """One explicit, isolated imitation update. Return a detached pre-step MSE."""
        return NucleusImitation(self).train(input, optimizer)

    def probe_nucleus(
        self, probe: Tensor | SequenceState, candidate: Nucleus
    ) -> tuple[Tensor | SequenceState, Tensor | SequenceState]:
        return NucleusImitation(self).compare(probe, candidate, isolate_teacher=False)

    def replace_nucleus(
        self,
        replacement: Nucleus,
        *,
        probe: Tensor | SequenceState,
        optimizers: tuple[Optimizer, ...] = (),
        schedulers: tuple[object, ...] = (),
    ) -> Nucleus:
        """Install a trained standalone processor, retiring any outer compression."""
        from emperor.neuron._evolution.promotion import NucleusPromotion

        self.VALIDATOR.validate_change_boundary(self)
        with self.boundary.processing():
            return NucleusPromotion.replace(
                self,
                replacement,
                probe=probe,
                optimizers=optimizers,
                schedulers=schedulers,
            )

    def promote_student(
        self,
        *,
        probe: Tensor | SequenceState,
        optimizers: tuple[Optimizer, ...] = (),
        schedulers: tuple[object, ...] = (),
        student_optimizer: Optimizer | None = None,
    ) -> Nucleus:
        """Explicitly transfer ownership of a trained student at a batch boundary."""
        from emperor.neuron._evolution.promotion import NucleusPromotion

        self.VALIDATOR.validate_change_boundary(self)
        self.VALIDATOR.validate_student_attached(self.student)
        assert self.student is not None
        with self.boundary.processing():
            return NucleusPromotion.replace(
                self,
                self.student,
                probe=probe,
                optimizers=optimizers,
                schedulers=schedulers,
                student_optimizer=student_optimizer,
                promoting=True,
            )

    def discard_student(self, *, student_optimizer: Optimizer | None = None) -> None:
        from emperor.neuron._evolution.promotion import NucleusPromotion

        self.VALIDATOR.validate_change_boundary(self)
        NucleusPromotion.discard(self, student_optimizer=student_optimizer)

    def initialize_route_halting(self, config: HaltingConfig, width: int) -> None:
        model = self._build_from_config(config, input_dim=width)
        self.VALIDATOR.validate_route_halting_model(model)
        model = cast("AdaptiveComputationTime", model)
        self.__prepare_heads(self.route_halting_model, model)
        # Only the cluster sees the entire trajectory across changes of winner.
        model.tracks_own_trajectory = False
        self.route_halting_model = model

    def initialize_learning(
        self, config: LocalSequenceLearningConfig, width: int
    ) -> None:
        if self.updates is not None:
            self.updates.require_closed()
        feedback = NeuronFeedback(config.feedback, width)
        readiness = config.exit.build_readiness(width)
        self.__prepare_heads(self.feedback, feedback, readiness)
        updates = None
        if config.update_option is NeuronUpdateOptions.PER_VISIT:
            updates = VisitOptimizer(
                self, config.optimizer_config or VisitOptimizerConfig()
            ).train(self.training)

        if self.feedback is not None:
            del self.readiness, self.updates
        self.feedback = feedback
        self.readiness = readiness
        self.updates = updates

    def __prepare_heads(
        self, previous: torch.nn.Module | None, *children: torch.nn.Module | None
    ) -> None:
        device, dtype = self.__head_placement(previous)
        move = (
            device != torch.get_default_device() or dtype != torch.get_default_dtype()
        )
        for child in children:
            if child is None:
                continue
            if move:
                child.to(device=device, dtype=dtype)
            if child.training != self.training:
                child.train(self.training)

    def __head_placement(
        self, previous: torch.nn.Module | None
    ) -> tuple[torch.device, torch.dtype | None]:
        owner = self if previous is None else previous
        for tensors in (owner.parameters(), owner.buffers()):
            first = None
            for tensor in tensors:
                if tensor.ndim == 0 or not tensor.is_floating_point():
                    continue
                if tensor.dtype == self.dtype:
                    return tensor.device, tensor.dtype
                if first is None:
                    first = tensor
            if first is not None:
                return first.device, first.dtype
        dtype = self.dtype if isinstance(self.dtype, torch.dtype) else None
        return self.batch_counter.device, dtype

    def __initialize_components(self) -> None:
        nucleus_config = self.cfg.nucleus_config
        axons_config = self.cfg.axons_config
        terminal_config = self.cfg.terminal_config
        assert nucleus_config is not None and axons_config is not None
        assert terminal_config is not None and terminal_config.input_dim is not None

        self.sequence_compressor = self.__build_sequence_compressor(
            nucleus_config, terminal_config.input_dim
        )
        if self.sequence_compressor is not None:
            nucleus_config = cast(
                "NucleusConfig",
                self.sequence_compressor.configure_block(nucleus_config),
            )
        self.nucleus = cast(Nucleus, nucleus_config.build())
        self.axons = cast(Axons, axons_config.build())
        self.terminal = cast(Terminal, terminal_config.build())
        residual = self.cfg.sequence_residual_config
        self.sequence_residual = (
            cast("_SequenceResidual", residual.build())
            if residual is not None
            else None
        )

    def __build_sequence_compressor(
        self, nucleus_config: NucleusConfig, width: int
    ) -> Compression | None:
        compression = self.cfg.sequence_compression_config
        if compression is None:
            return None
        assert nucleus_config.model_config is not None
        template = LayerConfig.find_processing_linear_template(
            nucleus_config.model_config
        )
        compression = compression.with_scorer_template(template, width)
        return compression.build(CompressionConfig(input_dim=width))

    def __initialize_counters(self) -> None:
        self.register_buffer(
            "batch_counter",
            torch.tensor(0, dtype=torch.int64),
            persistent=True,
        )
        self.register_buffer(
            "atrophy_counter",
            torch.tensor(0, dtype=torch.int64),
            persistent=True,
        )

    def __register_coordinate_embedding(self) -> None:
        if self.coordinate_embedding_flag:
            self.register_buffer(
                "coordinate_embedding",
                self.__initialize_coordinate_embedding(),
                persistent=False,
            )
        else:
            self.coordinate_embedding = None

    def __initialize_coordinate_embedding(self) -> Tensor:
        axis_positions = (
            self.terminal.x_axis_position,
            self.terminal.y_axis_position,
            self.terminal.z_axis_position,
        )
        axis_channel_counts = self.__split_channels_across_axes(self.terminal.input_dim)
        axis_encodings = [
            self.__sinusoidal_axis_encoding(axis_position, axis_channel_count)
            for axis_position, axis_channel_count in zip(
                axis_positions,
                axis_channel_counts,
                strict=True,
            )
        ]
        return torch.cat(axis_encodings)

    @staticmethod
    def __split_channels_across_axes(input_dim: int) -> tuple[int, int, int]:
        channels, remainder = divmod(input_dim, 3)
        return channels + int(remainder > 0), channels + int(remainder > 1), channels

    def __sinusoidal_axis_encoding(
        self,
        axis_position: int,
        axis_channel_count: int,
    ) -> Tensor:
        channel_indices = torch.arange(axis_channel_count, dtype=torch.float32)
        frequency_exponents = (channel_indices - channel_indices % 2) / float(
            axis_channel_count
        )
        sinusoidal_angles = float(axis_position) / torch.pow(
            torch.tensor(self.COORDINATE_EMBEDDING_FREQUENCY_BASE),
            frequency_exponents,
        )
        return torch.where(
            channel_indices % 2 == 0,
            torch.sin(sinusoidal_angles),
            torch.cos(sinusoidal_angles),
        )

    def forward(
        self, input: Tensor | SequenceState
    ) -> tuple[Tensor, Tensor, Tensor, Tensor] | SequenceState:
        if self.boundary.active:
            return self.__visit(input)
        with self.boundary.processing():
            result = self.__visit(input)
            if isinstance(result, tuple):
                self.boundary.track(result[0], result[3], result[1])
            else:
                self.boundary.track(result.hidden, result.loss)
            return result

    def __visit(
        self, input: Tensor | SequenceState
    ) -> tuple[Tensor, Tensor, Tensor, Tensor] | SequenceState:
        if not isinstance(input, Tensor):
            return self.process_sequence(input)

        signal = self.process_signal_state(input)
        probabilities, selected_neurons, auxiliary_loss = self.route_signal(
            signal.hidden
        )
        if signal.loss is not None:
            auxiliary_loss = auxiliary_loss + signal.loss
        return signal.hidden, probabilities, selected_neurons, auxiliary_loss

    def process_signal(self, input: Tensor) -> Tensor:
        self.VALIDATOR.validate_forward_input(input)
        if self.boundary.active:
            return self.__signal(input)
        with self.boundary.processing():
            output = self.__signal(input)
            self.boundary.track(output)
            return output

    def __signal(self, input: Tensor) -> Tensor:
        embedded_input = self.__signal_input(input)
        record_loss = LayerState.loss_recorder(self)
        if record_loss is None:
            return self.axons(self.nucleus(embedded_input))
        state = LayerState.run_tensor_module(self.nucleus, embedded_input)
        loss = state.loss
        if self.feedback is not None:
            loss = LocalLearningPass.capture(self, state.hidden.unsqueeze(1), loss)
        record_loss(loss)
        return self.axons(state.hidden)

    def process_signal_state(self, input: Tensor) -> LayerState:
        state = LayerState.run_tensor_module(self, input, forward=self.process_signal)
        if not self.boundary.active and state.loss is not None:
            # A direct process_signal call already tracked the hidden path.
            self.boundary.track(state.loss)
        if self.nucleus_region_index is not None:
            self.VALIDATOR.validate_regional_signal(input, state.hidden)
            if self.detach_output:
                state = replace(state, hidden=state.hidden.detach())
        return state

    def __signal_input(self, input: Tensor) -> Tensor:
        self.VALIDATOR.validate_feature_dimension(self, input)
        self.VALIDATOR.validate_tensor_compression(self)
        if self.training:
            self.batch_counter += 1
        return self.__inject_coordinate_embedding(input)

    def process_sequence(self, state: SequenceState) -> SequenceState:
        if self.boundary.active:
            return self.__sequence(state)
        with self.boundary.processing():
            result = self.__sequence(state)
            self.boundary.track(result.hidden, result.loss)
            return result

    def __sequence(self, state: SequenceState) -> SequenceState:
        self.VALIDATOR.validate_sequence_state("Neuron input", state)
        self.VALIDATOR.validate_sequence_input(self, state.hidden)
        from emperor.supervision import SupervisionContext

        scope = SupervisionContext.current()
        if self.training and (
            scope is None
            or not scope.batch_size
            or (scope.rows < scope.batch_size).any()
        ):
            self.batch_counter += 1
        local = replace(
            state,
            hidden=self.__inject_coordinate_embedding(state.hidden),
            loss=None,
            residual_state=None,
            halting_state=None,
        )
        result = self.process_sequence_nucleus(local)
        if self.nucleus_region_index is not None:
            self.VALIDATOR.validate_regional_sequence(state, result)
        loss = result.loss
        if self.feedback is not None:
            loss = LocalLearningPass.capture(self, result.hidden, loss)
        hidden = self.axons.process_sequence(
            result.hidden, result.expansion_padding_mask
        )
        return replace(
            result,
            hidden=hidden.detach() if self.detach_output else hidden,
            loss=LayerState.sum_losses(state.loss, loss),
            residual_state=None,
            halting_state=None,
        )

    def process_sequence_nucleus(self, state: SequenceState) -> SequenceState:
        if self.boundary.active:
            return self.__sequence_nucleus(state)
        with self.boundary.processing():
            result = self.__sequence_nucleus(state)
            self.boundary.track(result.hidden, result.loss)
            return result

    def __sequence_nucleus(self, state: SequenceState) -> SequenceState:
        if self.sequence_compressor is None:
            return self.nucleus(state)
        return self.sequence_compressor(self.nucleus, state)

    def imitation_input(self, input: Tensor) -> Tensor:
        """Embed once without connecting the comparison to the incoming graph."""
        return self.__inject_coordinate_embedding(input.detach()).detach()

    def __inject_coordinate_embedding(self, input: Tensor) -> Tensor:
        if self.coordinate_embedding is None:
            return input
        return input + self.coordinate_embedding.to(
            device=input.device,
            dtype=input.dtype,
        )

    def route_signal(
        self, processed_signal: Tensor, *, observe_routes: RouteObserver | None = None
    ) -> tuple[Tensor, Tensor, Tensor]:
        self.VALIDATOR.validate_forward_input(processed_signal)
        self.VALIDATOR.validate_feature_dimension(self, processed_signal)
        routed_signal = self.__inject_coordinate_embedding(processed_signal)
        if observe_routes is None:
            route = self.terminal(routed_signal)
        else:
            route = self.terminal(routed_signal, observe_routes=observe_routes)
        _, probabilities, selected_neurons, auxiliary_loss = route
        return probabilities, selected_neurons, auxiliary_loss
