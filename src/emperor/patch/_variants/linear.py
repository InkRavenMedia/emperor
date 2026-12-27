from copy import copy
from typing import TYPE_CHECKING

import torch.nn as nn
from torch import Tensor

from emperor._validation import AdaptiveGroupingTraversal
from emperor.layers import Layer, LayerStackConfig, LayerState
from emperor.nn import Module
from emperor.patch._base import PatchBase
from emperor.patch._config import LinearPatchEmbeddingConfig

if TYPE_CHECKING:
    from emperor.augmentations.adaptive_parameters import GroupingConfig


class PatchEmbeddingLinear(PatchBase[LinearPatchEmbeddingConfig]):
    CONFIG_TYPE = LinearPatchEmbeddingConfig

    def __init__(
        self,
        cfg: LinearPatchEmbeddingConfig,
        overrides: LinearPatchEmbeddingConfig | None = None,
    ) -> None:
        super().__init__(cfg, overrides)
        assert self.geometry is not None
        self.stride = self.geometry.stride
        self.padding = self.geometry.padding
        self.patch_dim = self.num_input_channels * self.patch_size**2
        self.patch_model = nn.Unfold(
            kernel_size=self.patch_size,
            padding=self.padding,
            stride=self.stride,
        )
        self.embedding_model = self.__create_embedding_model()

    def _configure_projection(self) -> None:
        traversal = AdaptiveGroupingTraversal(
            self.cfg.embedding_stack_config, root="embedding_stack_config"
        )
        groups: list[tuple[str, GroupingConfig]] = []
        for path, augmentation in traversal.configs(direct_only=True):
            from emperor.augmentations.adaptive_parameters import (
                AdaptiveParameterAugmentationConfig,
            )

            assert isinstance(augmentation, AdaptiveParameterAugmentationConfig)
            grouping = augmentation.grouping_config
            assert grouping is not None
            groups.append((path, copy(grouping)))
        patch_groups = tuple(groups)
        self.VALIDATOR.validate_patch_groups(traversal, patch_groups)
        self._patch_groups = patch_groups

    def __create_embedding_model(self) -> Module:
        stack = self.cfg.embedding_stack_config
        assert stack is not None
        overrides = LayerStackConfig(
            input_dim=self.patch_dim,
            output_dim=self.embedding_dim,
        )
        return stack.build(overrides)

    def __extract_patch_rows(self, images: Tensor) -> tuple[Tensor, int, int]:
        columns: Tensor = self.patch_model(images)
        patches = columns.transpose(1, 2)
        batch_size, patch_count, patch_dim = patches.shape
        self.VALIDATOR.validate_patch_count(self._patch_groups, patch_count)
        rows = patches.reshape(batch_size * patch_count, patch_dim)
        return rows, batch_size, patch_count

    def _embed_patches(self, X: Tensor) -> LayerState:
        rows, batch_size, patch_count = self.__extract_patch_rows(X)
        projection = Layer.run_model_from_hidden(self.embedding_model, rows)
        tokens = projection.hidden.reshape(batch_size, patch_count, self.embedding_dim)
        return LayerState(hidden=tokens, loss=projection.loss)
