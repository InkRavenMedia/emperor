from torch import Tensor

from emperor.layers import Layer, LayerStackConfig, LayerState
from emperor.nn import Module
from emperor.patch._base import PatchBase
from emperor.patch._config import ConvPatchEmbeddingConfig


class PatchEmbeddingConv(PatchBase[ConvPatchEmbeddingConfig]):
    CONFIG_TYPE = ConvPatchEmbeddingConfig

    def __init__(
        self,
        cfg: ConvPatchEmbeddingConfig,
        overrides: ConvPatchEmbeddingConfig | None = None,
    ) -> None:
        super().__init__(cfg, overrides)
        self.patch_model = self.__create_patch_extraction_model()

    def __create_patch_extraction_model(self) -> Module:
        stack = self.cfg.conv_stack_config
        assert stack is not None
        overrides = LayerStackConfig(
            input_dim=self.num_input_channels,
            output_dim=self.embedding_dim,
        )
        return stack.build(overrides)

    def _embed_patches(self, X: Tensor) -> LayerState:
        projection = Layer.run_model_from_hidden(self.patch_model, X)
        tokens = projection.hidden.flatten(2).transpose(1, 2)
        return LayerState(hidden=tokens, loss=projection.loss)
