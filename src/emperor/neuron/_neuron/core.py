from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor

from emperor.compression import Compression, CompressionConfig
from emperor.layers import LayerConfig, LayerState
from emperor.neuron._axons import Axons
from emperor.neuron._config import NeuronConfig
from emperor.neuron._feedback import NeuronFeedback
from emperor.neuron._learning import LocalLearningPass
from emperor.neuron._neuron.validation import NeuronValidator
from emperor.neuron._nucleus import Nucleus
from emperor.neuron._options import NeuronUpdateOptions
from emperor.neuron._terminal import Terminal
from emperor.neuron._terminal.core import RouteObserver
from emperor.neuron._update import VisitOptimizer, VisitOptimizerConfig
from emperor.nn import Module

if TYPE_CHECKING:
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
    COORDINATE_EMBEDDING_FREQUENCY_BASE = 10000.0
    VALIDATOR = NeuronValidator

    batch_counter: Tensor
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
        self.route_halting_model: AdaptiveComputationTime | None = None
        self.feedback: NeuronFeedback | None = None
        self.readiness: LinearAbstract | LayerStack | None = None
        self.updates: VisitOptimizer | None = None
        self.__initialize_counters()
        self.__register_coordinate_embedding()

    def __setstate__(self, state: dict[str, object]) -> None:
        cast("_ModuleState", super()).__setstate__(state)
        # Older whole-model saves predate the private optimizer's save hook.
        if getattr(self, "updates", None) is not None:
            VisitOptimizer.install_hooks(self)

    def initialize_route_halting(self, config: HaltingConfig, width: int) -> None:
        from emperor.halting import AdaptiveComputationTime

        model = self._build_from_config(config, input_dim=width)
        if not isinstance(model, AdaptiveComputationTime):
            raise TypeError("A winning Neuron requires an ACT route predictor.")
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

        # Assigning None to a registered child leaves its name in PyTorch's
        # registry. Strict loading would then ignore old readiness or Adam keys.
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
        # Keep a replacement on the existing head's device and precision.
        # A scalar gain can have a different dtype without promoting the
        # signal. An outer module cast can also leave self.dtype stale.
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
        return LayerState.run_tensor_module(self, input, forward=self.process_signal)

    def __signal_input(self, input: Tensor) -> Tensor:
        self.VALIDATOR.validate_forward_input(input)
        self.VALIDATOR.validate_feature_dimension(self, input)
        if self.sequence_compressor is not None:
            raise ValueError(
                "Neuron sequence compression requires whole-sequence input."
            )
        if self.training:
            self.batch_counter += 1
        return self.__inject_coordinate_embedding(input)

    def process_sequence(self, state: SequenceState) -> SequenceState:
        self.VALIDATOR.validate_sequence_state("Neuron input", state)
        self.VALIDATOR.validate_sequence_input(self, state.hidden)
        if self.training:
            self.batch_counter += 1
        local = replace(
            state,
            hidden=self.__inject_coordinate_embedding(state.hidden),
            loss=None,
            residual_state=None,
            halting_state=None,
        )
        result = self.__process_sequence_nucleus(local)
        loss = result.loss
        if self.feedback is not None:
            loss = LocalLearningPass.capture(self, result.hidden, loss)
        hidden = self.axons.process_sequence(
            result.hidden, result.expansion_padding_mask
        )
        return replace(
            result,
            hidden=hidden,
            loss=LayerState.sum_losses(state.loss, loss),
            residual_state=None,
            halting_state=None,
        )

    def __process_sequence_nucleus(self, state: SequenceState) -> SequenceState:
        if self.sequence_compressor is None:
            return self.nucleus(state)
        return self.sequence_compressor(self.nucleus, state)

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
