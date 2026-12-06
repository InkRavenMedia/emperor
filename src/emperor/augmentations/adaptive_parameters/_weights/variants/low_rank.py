import torch
from torch import Tensor

from emperor.augmentations.adaptive_parameters._weights.base import (
    DynamicWeightAbstract,
)
from emperor.augmentations.adaptive_parameters._weights.config import (
    LowRankDynamicWeightConfig,
)
from emperor.augmentations.adaptive_parameters._weights.depth_mapping import (
    DepthMappingHandlerConfig,
    DepthMappingLayerStack,
)


class LowRankDynamicWeight(DynamicWeightAbstract):
    def __init__(
        self,
        cfg: LowRankDynamicWeightConfig,
        overrides: LowRankDynamicWeightConfig | None = None,
    ):
        super().__init__(cfg, overrides)
        self.share_generator_flag: bool = self.cfg.share_generator_flag
        self.__init_input_model()
        self.__maybe_init_output_model()

    def __init_input_model(self) -> None:
        overrides = DepthMappingHandlerConfig(
            input_dim=self.input_dim,
            output_dim=self.input_dim,
        )
        input_model = self._init_model(overrides)
        self.__register_input_model(input_model)

    def __register_input_model(self, input_model: DepthMappingLayerStack) -> None:
        if self.share_generator_flag:
            self.model = input_model
        else:
            self.input_model = input_model

    def __maybe_init_output_model(self) -> None:
        if self.share_generator_flag:
            return
        overrides = DepthMappingHandlerConfig(
            input_dim=self.input_dim,
            output_dim=self.output_dim,
        )
        self.output_model = self._init_model(overrides)

    def forward(
        self,
        weight_params: Tensor,
        X: Tensor,
    ) -> Tensor:
        input_lowrank_matrix, output_lowrank_matrix = self.__generate_vectors(X)
        input_matrix = self._apply_normalization_transform(input_lowrank_matrix)
        input_matrix_transposed = input_matrix.transpose(1, 2)
        output_matrix = self._apply_normalization_transform(output_lowrank_matrix)
        dynamic_params = torch.bmm(input_matrix_transposed, output_matrix)
        decayed_weight_params = self._maybe_apply_weight_decay(weight_params)
        return decayed_weight_params + dynamic_params

    def __generate_vectors(self, X: Tensor) -> tuple[Tensor, Tensor]:
        if self.share_generator_flag:
            vectors = self.model(X)
            return vectors, vectors
        return self.input_model(X), self.output_model(X)
