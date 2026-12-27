from emperor.layers import (
    LayerConfig,
    LayerStackConfig,
    RecurrentLayerConfig,
)
from models.linears.linear_adaptive._adaptive_linear_template import (
    AdaptiveLinearLayerTemplateConfig,
)
from models.linears.linear_adaptive._adaptive_parameter_config_factory import (
    AdaptiveParameterConfigFactory,
)
from models.linears.linear_adaptive._control_config_factory import (
    ControlConfigFactory,
)
from models.linears.linear_adaptive._residual import build_residual_config
from models.linears.linear_adaptive.runtime_options import RuntimeOptions


class HiddenModelConfigFactory:
    def __init__(self, runtime: RuntimeOptions) -> None:
        self._runtime = runtime
        self._control_factory = ControlConfigFactory(runtime)
        self._adaptive_factory = AdaptiveParameterConfigFactory(runtime)

    def build_hidden_model_config(
        self,
    ) -> LayerStackConfig | RecurrentLayerConfig:
        runtime = self._runtime
        memory_config = self._control_factory.build_memory_config()
        residual_config = build_residual_config(
            runtime.stack.residual_connection_option,
            runtime.stack.residual_model_flag,
            runtime.residual_stack,
            residual_block_size=runtime.stack.residual_block_size,
            residual_rms_norm_epsilon=runtime.stack.residual_rms_norm_epsilon,
            selector_field="STACK_RESIDUAL_CONNECTION_OPTION",
            model_flag_field="STACK_RESIDUAL_MODEL_FLAG",
        )
        gate_config = self._control_factory.build_gate_config()
        halting_config = self._control_factory.build_halting_config()
        augmentation_config = self._adaptive_factory.build_hidden_config()
        adaptive_linear_config = AdaptiveLinearLayerTemplateConfig(
            bias_flag=runtime.stack.bias_flag,
            adaptive_augmentation_config=augmentation_config,
        )
        layer_config = LayerConfig(
            activation=runtime.stack.activation,
            layer_norm_position=runtime.stack.layer_norm_position,
            normalization=runtime.stack.normalization,
            residual_config=residual_config,
            dropout_probability=runtime.stack.dropout_probability,
            gate_config=gate_config,
            halting_config=halting_config,
            layer_model_config=adaptive_linear_config,
        ).use_gate_defaults()
        block_config = LayerStackConfig(
            hidden_dim=runtime.hidden_dim,
            num_layers=runtime.stack.num_layers,
            last_layer_bias_option=runtime.stack.last_layer_bias_option,
            apply_output_postprocessing_flag=(
                runtime.stack.apply_output_postprocessing_flag
            ),
            shared_gate_config=runtime.gate.shared_config,
            shared_memory_config=memory_config,
            layer_config=layer_config,
        )
        return self._control_factory.apply_recurrence(block_config)
