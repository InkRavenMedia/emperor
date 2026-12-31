from __future__ import annotations

from abc import ABC, abstractmethod
from copy import deepcopy
from dataclasses import fields, is_dataclass
from enum import Enum
from hashlib import sha256
from typing import TYPE_CHECKING, ClassVar, cast

import torch
from torch import Tensor, nn

from emperor.layers._composition.recurrent.state import RecurrentState
from emperor.layers._composition.recurrent.validation.common import (
    RecurrentCompositionValidator,
)
from emperor.layers._composition.recurrent.validation.runtime import (
    RecurrentRuntimeValidator,
)
from emperor.layers._state import LayerState
from emperor.layers._support import LayerModuleBase

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Protocol

    from torch.utils.hooks import RemovableHandle

    from emperor.layers._composition.recurrent.config import RecurrentCompositionConfig

    class _CheckpointHooks(Protocol):
        def register_load_state_dict_pre_hook(
            self, hook: Callable[..., None]
        ) -> RemovableHandle: ...
        def register_state_dict_post_hook(
            self, hook: Callable[..., None]
        ) -> object: ...


class _RecurrentCheckpointIdentity:
    VALIDATOR = RecurrentRuntimeValidator

    """Keep resume semantics separate from the tensor keys used for transfer."""

    @classmethod
    def _value(cls, value: object) -> object:
        if isinstance(value, type):
            return (value.__module__, value.__qualname__)
        if isinstance(value, Enum):
            return (cls._value(type(value)), value.name)
        if is_dataclass(value):
            return (
                cls._value(type(value)),
                tuple(
                    (field.name, cls._value(getattr(value, field.name)))
                    for field in fields(value)
                    if field.init
                    and not (
                        field.name == "policy"
                        and getattr(value, field.name) is None
                        and type(value).__name__ == "SequenceExpansionConfig"
                    )
                    # Preserve existing identities when optional features are absent.
                    and (
                        field.name
                        not in (
                            "supervision_configs",
                            "nucleus_regions",
                            "evolution_stages",
                            "train_attention_source_memory",
                        )
                        or getattr(value, field.name)
                    )
                ),
            )
        if isinstance(value, (tuple, list)):
            items = cast(tuple[object, ...] | list[object], value)
            return (type(items).__name__, tuple(cls._value(item) for item in items))
        if isinstance(value, dict):
            mapping = cast(dict[str, object], value)
            return {key: cls._value(mapping[key]) for key in sorted(mapping)}
        if isinstance(value, (torch.dtype, torch.device)):
            return str(value)
        cls.VALIDATOR.validate_checkpoint_scalar(value)
        return value

    def __call__(
        self,
        module: nn.Module,
        state: dict[str, Tensor],
        prefix: str,
        metadata: dict[str, object],
    ) -> None:
        config = cast("RecurrentCompositionAbstract", module).cfg
        metadata["emperor_recurrent_v1"] = sha256(
            repr(self._value(config)).encode("utf-8")
        ).hexdigest()


class RecurrentCompositionAbstract(LayerModuleBase, ABC):
    VALIDATOR = RecurrentCompositionValidator

    supports_recurrent_diagnostics = False
    _STEP_OWNED_NAMES: ClassVar[tuple[str, ...]] = ()

    def __init__(
        self,
        cfg: RecurrentCompositionConfig,
        overrides: RecurrentCompositionConfig | None = None,
    ) -> None:
        super().__init__()
        # A caller may edit and reuse this template between builds. Keep the
        # execution schedule and the identity recorded at save time in sync.
        self.cfg: RecurrentCompositionConfig = deepcopy(
            self._override_config(cfg, overrides)
        )
        self.VALIDATOR.validate(self)
        self.stopping_config = self.cfg.stopping_config
        self.has_halting = (
            self.cfg.halting_config is not None or self.stopping_config is not None
        )
        self.input_dim = cast(int, self.cfg.input_dim)
        self.output_dim = cast(int, self.cfg.output_dim)
        hooks = cast("_CheckpointHooks", self)
        migration = hooks.register_load_state_dict_pre_hook(
            self.__load_step_checkpoint_keys
        )
        self.checkpoint_key_migration_id = migration.id
        hooks.register_state_dict_post_hook(_RecurrentCheckpointIdentity())

    def __getattr__(self, name: str):
        if name in self._STEP_OWNED_NAMES:
            return getattr(self.step, name)
        return super().__getattr__(name)

    def __setattr__(self, name: str, value: object) -> None:
        if name in self._STEP_OWNED_NAMES:
            setattr(self.step, name, value)
            return
        super().__setattr__(name, value)

    def __delattr__(self, name: str) -> None:
        if name in self._STEP_OWNED_NAMES:
            delattr(self.step, name)
            return
        super().__delattr__(name)

    def __load_step_checkpoint_keys(
        self,
        _module: nn.Module,
        state_dict: dict[str, object],
        prefix: str,
        *_args: object,
    ) -> None:
        self.prepare_checkpoint_state(state_dict, prefix)

    def prepare_checkpoint_state(
        self, state_dict: dict[str, object], prefix: str
    ) -> None:
        """Resolve legacy step paths on a local load or preflight dictionary."""
        for key in tuple(state_dict):
            if not key.startswith(prefix):
                continue
            local_key = key.removeprefix(prefix)
            owner_name = local_key.partition(".")[0]
            if owner_name not in self._STEP_OWNED_NAMES:
                continue
            step_key = f"{prefix}step.{local_key}"
            if step_key not in state_dict:
                state_dict[step_key] = state_dict.pop(key)

    def _new_recurrent_initial_buffer(self, standard_deviation: float) -> Tensor:
        return RecurrentState.new_initial_buffer(self.output_dim, standard_deviation)

    def validate_stopping_input(self, state: LayerState) -> None:
        self.VALIDATOR.validate_stopping_input(
            self.stopping_config, state, self.training
        )

    @abstractmethod
    def forward(self, state: LayerState) -> LayerState:
        pass
