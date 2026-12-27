from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol, cast

from emperor.layers._composition.gate.config import ParallelGateCompositionConfig
from emperor.layers._stack.topology import LayerStackTopology
from emperor.layers._stack.validation import LayerStackValidator
from emperor.nn import Module

if TYPE_CHECKING:
    from emperor.halting import HaltingConfig, HaltingInterface, HaltingStateBase
    from emperor.layers._composition.gate import GateCompositionAbstract
    from emperor.layers._composition.gate.config import GateCompositionConfig
    from emperor.layers._config import LayerStackConfig
    from emperor.memory import DynamicMemoryConfig, MemoryInterface


class _SharedControllerLayer(Protocol):
    def _bind_shared_gate(
        self, config: GateCompositionConfig, model: GateCompositionAbstract
    ) -> None: ...

    def _bind_shared_halting(
        self,
        model: HaltingInterface[HaltingStateBase],
    ) -> None: ...

    def _bind_shared_memory(self, model: MemoryInterface) -> None: ...


class LayerStackSharedControllers(Module):
    VALIDATOR = LayerStackValidator

    def __init__(
        self,
        cfg: LayerStackConfig,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.input_dim: int = self.cfg.input_dim
        self.output_dim: int = self.cfg.output_dim
        self.gate_config: GateCompositionConfig | None = self.cfg.shared_gate_config
        self.halting_config: HaltingConfig | None = self.cfg.shared_halting_config
        self.memory_config: DynamicMemoryConfig | None = self.cfg.shared_memory_config

    def bind(self, stack_layers: Sequence[_SharedControllerLayer]) -> None:
        self.__maybe_bind_gate(stack_layers)
        self.__maybe_bind_halting(stack_layers)
        self.__maybe_bind_memory(stack_layers)

    def __maybe_bind_gate(
        self,
        stack_layers: Sequence[_SharedControllerLayer],
    ) -> None:
        config = self.gate_config
        if config is None:
            return
        if isinstance(config, ParallelGateCompositionConfig):
            topology = LayerStackTopology(self.cfg)
            indices = topology.gate_indices(config)
            model = config.build_for(*topology.resolve()[indices.start])
            model.placement = topology.gate_placement(config)
        else:
            indices = range(len(stack_layers))
            model = self._build_from_config(config, gate_dim=self.output_dim)
        self.VALIDATOR.validate_shared_gate_model(model)
        shared_model = cast("GateCompositionAbstract", model)
        shared_model.shared = True
        for index in indices:
            stack_layers[index]._bind_shared_gate(  # pyright: ignore[reportPrivateUsage]
                config,
                shared_model,
            )

    def __maybe_bind_halting(
        self,
        stack_layers: Sequence[_SharedControllerLayer],
    ) -> None:
        config = self.halting_config
        if config is None:
            return
        model = self._build_from_config(config, input_dim=self.output_dim)
        self.VALIDATOR.validate_shared_halting_model(model)
        shared_model = cast("HaltingInterface[HaltingStateBase]", model)
        for stack_layer in stack_layers:
            stack_layer._bind_shared_halting(  # pyright: ignore[reportPrivateUsage]
                shared_model
            )

    def __maybe_bind_memory(
        self,
        stack_layers: Sequence[_SharedControllerLayer],
    ) -> None:
        config = self.memory_config
        if config is None:
            return
        model = self._build_from_config(
            config,
            input_dim=self.input_dim,
            output_dim=self.output_dim,
        )
        self.VALIDATOR.validate_shared_memory_model(model)
        shared_model = cast("MemoryInterface", model)
        for stack_layer in stack_layers:
            stack_layer._bind_shared_memory(  # pyright: ignore[reportPrivateUsage]
                shared_model
            )
