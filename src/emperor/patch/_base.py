from typing import ClassVar, Generic, TypeVar

import torch
import torch.nn as nn
from torch import Tensor
from torch.nn import Parameter

from emperor.layers import LayerState
from emperor.nn import Module
from emperor.patch._config import PatchConfig
from emperor.patch._validation import PatchValidator

_ConfigT = TypeVar("_ConfigT", bound=PatchConfig, covariant=True)


class PatchBase(Module, Generic[_ConfigT]):
    VALIDATOR = PatchValidator
    CONFIG_TYPE: ClassVar[type[PatchConfig]] = PatchConfig

    def __init__(self, cfg: _ConfigT, overrides: _ConfigT | None = None) -> None:
        super().__init__()
        self._check_config_type(cfg, "cfg", self.CONFIG_TYPE)
        if overrides is not None:
            owner = type(cfg) if self.CONFIG_TYPE is PatchConfig else self.CONFIG_TYPE
            self._check_config_type(overrides, "overrides", owner)
        self.cfg = self._override_config(cfg, overrides)
        self.VALIDATOR.validate(self)

        assert self.cfg.embedding_dim is not None
        assert self.cfg.num_input_channels is not None
        assert self.cfg.patch_size is not None
        assert self.cfg.dropout_probability is not None
        self.embedding_dim = self.cfg.embedding_dim
        self.num_input_channels = self.cfg.num_input_channels
        self.patch_size = self.cfg.patch_size
        self.dropout_probability = self.cfg.dropout_probability
        self.class_token_flag = self.cfg.class_token_flag is not False
        self.geometry = (
            self.cfg.geometry() if self.CONFIG_TYPE is not PatchConfig else None
        )
        self._validate_projection()

        if self.class_token_flag:
            self.class_token = self._create_class_token()
        self.dropout = nn.Dropout(self.dropout_probability)

    @classmethod
    def _check_config_type(
        cls, value: object, field: str, expected: type[PatchConfig]
    ) -> None:
        if not isinstance(value, expected):
            raise TypeError(
                f"{field} for {cls.__name__} must be a {expected.__name__}, "
                f"got {type(value).__name__}."
            )

    def _validate_projection(self) -> None:
        """Check layout-specific requirements before parameters are initialized."""

    def forward(self, X: Tensor) -> Tensor:
        self.VALIDATOR.validate_forward_inputs(self, X)
        if self.geometry is not None:
            self.geometry.grid(X.size(2), X.size(3))
        projection = self._embed_patches(X)
        tokens = self._concatenate_class_token(projection.hidden)
        output = LayerState(hidden=self.dropout(tokens), loss=projection.loss)
        return output.tensor_output(self)

    def _embed_patches(self, X: Tensor) -> LayerState:
        raise NotImplementedError

    def _create_class_token(self, shape: tuple[int, ...] | None = None) -> Parameter:
        class_token_shape = shape
        if class_token_shape is None:
            class_token_shape = (1, 1, self.embedding_dim)
        initial_class_token_values = torch.randn(class_token_shape)
        class_token = Parameter(initial_class_token_values)
        return class_token

    def _concatenate_class_token(self, X: Tensor) -> Tensor:
        if not self.class_token_flag:
            return X
        batch_size = X.size(0)
        expanded_class_tokens = self.class_token.expand(batch_size, -1, -1)
        patches_with_class_token = torch.cat([expanded_class_tokens, X], dim=1)
        return patches_with_class_token
