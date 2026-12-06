from torch import Tensor

from emperor.augmentations.adaptive_parameters._weights.base import (
    DynamicWeightAbstract,
)
from emperor.augmentations.adaptive_parameters._weights.config import (
    OuterProductDynamicWeightConfig,
)
from emperor.augmentations.adaptive_parameters._weights.depth_mapping import (
    DepthMappingHandlerConfig,
    DepthMappingLayerStack,
)


class OuterProductDynamicWeight(DynamicWeightAbstract):
    def __init__(
        self,
        cfg: OuterProductDynamicWeightConfig,
        overrides: OuterProductDynamicWeightConfig | None = None,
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

    def forward(self, weight_params: Tensor, X: Tensor) -> Tensor:
        input_vectors, output_vectors = self.__generate_vectors(X)
        outer_product = self._compute_outer_product(input_vectors, output_vectors)
        dynamic_params = self._compute_dynamic_weights(outer_product)
        decayed_weight_params = self._maybe_apply_weight_decay(weight_params)
        return decayed_weight_params + dynamic_params

    def __generate_vectors(self, X: Tensor) -> tuple[Tensor, Tensor]:
        if self.share_generator_flag:
            vectors = self.model(X)
            return vectors, vectors
        return self.input_model(X), self.output_model(X)
