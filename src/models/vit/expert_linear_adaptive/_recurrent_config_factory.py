from dataclasses import replace

from emperor.layers import AttentionResidualConfig, LayerStackConfig, ResidualConfig
from emperor.linears import LinearLayerConfig
from models._adaptive_augmentation import AdaptiveAugmentationFactory
from models._projection_model import ProjectionModelOptions
from models._recurrent_block import (
    ProjectedResidualRecurrentFactory,
)
from models.vit.expert_linear_adaptive._adaptive_generator_stack_config_factory import (
    AdaptiveGeneratorStackConfigFactory,
)
from models.vit.expert_linear_adaptive._adaptive_linear_template import (
    AdaptiveLinearLayerTemplateConfig,
)
from models.vit.expert_linear_adaptive._gate_config_factory import GateConfigFactory
from models.vit.expert_linear_adaptive._halting_config_factory import (
    HaltingConfigFactory,
)
from models.vit.expert_linear_adaptive.runtime_options import RecurrentControllerOptions


class RecurrentConfigFactory(
    ProjectedResidualRecurrentFactory[
        RecurrentControllerOptions, GateConfigFactory, HaltingConfigFactory
    ]
):
    def _build_residual_config(self) -> ResidualConfig | None:
        residual = super()._build_residual_config()
        if not isinstance(residual, AttentionResidualConfig):
            return residual
        controller = self.recurrent_controller_options
        query = residual.model_config
        if isinstance(query, LayerStackConfig):
            query = self.__query_projection(query)
        return replace(
            residual,
            model_config=query,
            share_model_flag=controller.recurrent_residual_share_model_flag,
        )

    def __query_projection(
        self, stack: LayerStackConfig
    ) -> LayerStackConfig | LinearLayerConfig:
        controller = self.recurrent_controller_options
        option = controller.residual_query_model_option
        if option is None or option is ProjectionModelOptions.LINEAR_STACK:
            return stack
        layer = stack.layer_config
        if layer is None or not isinstance(layer.layer_model_config, LinearLayerConfig):
            raise TypeError(
                "The residual query stack requires a linear layer template."
            )
        linear = layer.layer_model_config
        if option is ProjectionModelOptions.LINEAR:
            return linear
        adaptive = controller.residual_query_adaptive_options
        if adaptive is None:
            raise ValueError("ADAPTIVE_LINEAR requires adaptive query options.")
        factory = AdaptiveAugmentationFactory(
            AdaptiveGeneratorStackConfigFactory(adaptive.generator)
        )
        augmentation = factory.build(
            weight=adaptive.weight,
            bias=adaptive.bias,
            diagonal=adaptive.diagonal,
            mask=adaptive.mask,
            grouping=adaptive.grouping,
        )
        projection = AdaptiveLinearLayerTemplateConfig(
            bias_flag=linear.bias_flag, adaptive_augmentation_config=augmentation
        )
        return replace(
            stack, layer_config=replace(layer, layer_model_config=projection)
        )
