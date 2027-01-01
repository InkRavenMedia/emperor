from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from emperor.attention import (
    AttentionVariants,
)
from emperor.embedding.absolute import AbsolutePositionalEmbeddingConfig
from emperor.layers import (
    ActivationOptions,
    AdditiveResidualConfig,
    LastLayerBiasOptions,
    LayerConfig,
    LayerNormPositionOptions,
    LayerStackConfig,
    NormalizationOptions,
    RecurrentCompositionConfig,
    RecurrentLayerConfig,
    ResidualConfig,
)
from emperor.linears import LinearLayerConfig
from emperor.transformer import (
    FeedForwardConfig,
    TransformerEncoderBlockLayerConfig,
    TransformerEncoderLayerConfig,
)
from models import _sequence_expansion, _transformer_stack
from models._attention_options import disabled_self_attention
from models._model_config import sequence_model_config
from models._positional_embedding import build_position_config
from models.bert.expert_linear_adaptive._boundary_config_factory import (
    BoundaryConfigDependencies,
    BoundaryConfigFactory,
)
from models.bert.expert_linear_adaptive._control_support import (
    ExpertsGateConfigFactory as BertGateConfigFactory,
)
from models.bert.expert_linear_adaptive._control_support import (
    ExpertsHaltingConfigFactory as BertHaltingConfigFactory,
)
from models.bert.expert_linear_adaptive._control_support import (
    ExpertsMemoryConfigFactory as BertMemoryConfigFactory,
)
from models.bert.expert_linear_adaptive._control_support import (
    ExpertsRecurrentConfigFactory as BertRecurrentConfigFactory,
)
from models.bert.expert_linear_adaptive._masked_word import (
    build_masked_word_decoder,
    validate_masked_word_attention,
)
from models.bert.expert_linear_adaptive.runtime_options import (
    ConstructionOptions,
    ExpertsStackOptions,
    ExpertsSubmoduleStackOptions,
)

from . import config
from ._residual import build_residual_config

if TYPE_CHECKING:
    from emperor.config import ConfigBase, ModelConfig

    from .experiment_config import ExperimentConfig


class BertBackendConfigBuilder(ABC):
    def __init__(
        self,
        options: ConstructionOptions,
        *,
        experiment_config_type: type["ExperimentConfig"],
    ) -> None:
        self.batch_size = options.batch_size
        self.learning_rate = options.learning_rate
        self.input_dim = options.input_dim
        self.output_dim = options.output_dim
        self.sequence_length = options.sequence_length
        self.embedding_options = options.embedding_options
        self.mlm_head_options = options.mlm_head_options
        self.nsp_head_options = options.nsp_head_options
        self.encoder_options = options.encoder_options
        self.hidden_dim = self.encoder_options.hidden_dim
        self.stack_num_layers = self.encoder_options.num_layers
        self.stack_activation = self.encoder_options.activation
        self.stack_dropout_probability = self.encoder_options.dropout_probability
        self.layer_norm_position = self.encoder_options.layer_norm_position
        self.normalization = self.encoder_options.normalization
        self.causal_attention_mask_flag = (
            self.encoder_options.causal_attention_mask_flag
        )
        self.positional_embedding_options = options.positional_embedding_options
        self.positional_embedding_option = self.positional_embedding_options.option
        self.positional_embedding_padding_idx = (
            self.positional_embedding_options.padding_idx
        )
        self.positional_embedding_auto_expand_flag = (
            self.positional_embedding_options.auto_expand_flag
        )
        self.attention_options = options.attention_options
        self.expert_attention_use_kv_expert_models_flag = (
            options.expert_attention_use_kv_expert_models_flag
        )
        self.attn_num_heads = self.attention_options.num_heads
        self.attn_num_layers = self.attention_options.num_layers
        self.attn_bias_flag = self.attention_options.bias_flag
        self.attn_add_key_value_bias_flag = (
            self.attention_options.add_key_value_bias_flag
        )
        self.attention_projection_stack_options = (
            options.attention_projection_stack_options
        )
        self.attention_projection_layer_controller_options = (
            options.attention_projection_layer_controller_options
        )
        self.attention_projection_dynamic_memory_options = (
            options.attention_projection_dynamic_memory_options
        )
        self.attention_projection_recurrent_controller_options = (
            options.attention_projection_recurrent_controller_options
        )
        self.feed_forward_options = options.feed_forward_options
        self.ff_num_layers = self.feed_forward_options.num_layers
        self.ff_bias_flag = self.feed_forward_options.bias_flag
        self.feed_forward_stack_options = options.feed_forward_stack_options
        self.feed_forward_layer_controller_options = (
            options.feed_forward_layer_controller_options
        )
        self.feed_forward_dynamic_memory_options = (
            options.feed_forward_dynamic_memory_options
        )
        self.feed_forward_recurrent_controller_options = (
            options.feed_forward_recurrent_controller_options
        )
        self.submodule_stack_options = options.submodule_stack_options
        self.layer_controller_options = options.layer_controller_options
        self.dynamic_memory_options = options.dynamic_memory_options
        self.recurrent_controller_options = options.recurrent_controller_options
        self.experiment_config_type = experiment_config_type

    def build(self) -> "ModelConfig":
        positional_embedding_config = self._build_positional_embedding_config()
        boundary_config = self._build_boundary_config()
        resolved_encoder_config = self._build_encoder_config()
        encoder_config = _sequence_expansion.with_expansion_attention_capacity(
            self.runtime.configure_stack(resolved_encoder_config), self.sequence_length
        )
        if not isinstance(
            encoder_config, (LayerStackConfig, RecurrentCompositionConfig)
        ):
            raise TypeError(
                "Predictive encoder must use an encoder stack or recurrent composition."
            )
        masked_word_decoder_config = self._build_masked_word_decoder()
        encoder_output_normalization = config.ENCODER_OUTPUT_NORMALIZATION
        if self.encoder_options is not None:
            encoder_output_normalization = self.encoder_options.output_normalization
        experiment_config = self.experiment_config_type(
            continuation_length=self.embedding_options.continuation_length,
            context_mask_probability=self.embedding_options.context_mask_probability,
            masked_word_weight=self.embedding_options.masked_word_weight,
            continuation_weight=self.embedding_options.continuation_weight,
            count_loss_weight=self.embedding_options.count_loss_weight,
            count_cost=self.embedding_options.count_cost,
            positional_embedding_config=positional_embedding_config,
            boundary_config=boundary_config,
            encoder_config=encoder_config,
            masked_word_decoder_config=masked_word_decoder_config,
            encoder_output_normalization=encoder_output_normalization,
            encoder_layer_norm_position=(
                self.encoder_options.layer_norm_position
                if self.encoder_options is not None
                else config.LAYER_NORM_POSITION
            ),
        )
        experiment_config.validate_prediction(
            pending_cluster=True, sequence_length=self.sequence_length
        )
        return sequence_model_config(self, experiment_config)

    def _build_masked_word_decoder(self):
        if not self.embedding_options.hierarchical_masked_word_flag:
            return None
        embedding = self.embedding_options.hierarchical_embedding_config
        if (
            embedding is None
            or self.embedding_options.contextual_embedding_config is not None
        ):
            raise ValueError("Masked-word BERT requires a hierarchical byte encoder.")
        validate_masked_word_attention(
            masked_words=True, causal=self.causal_attention_mask_flag
        )
        if self.mlm_head_options.decoder_weight_tying_flag:
            raise ValueError(
                "Masked-word BERT requires disabling vocabulary-head weight tying."
            )
        return build_masked_word_decoder(
            embedding, self.batch_size * self.embedding_options.continuation_length
        )

    def _build_boundary_config(self):
        boundary_config_dependencies = BoundaryConfigDependencies(
            input_dim=self.input_dim,
            output_dim=self.output_dim,
            sequence_length=self.sequence_length,
            embedding_options=self.embedding_options,
            mlm_head_options=self.mlm_head_options,
            nsp_head_options=self.nsp_head_options,
        )
        boundary_config = BoundaryConfigFactory(
            boundary_config_dependencies
        ).build_boundary_config()
        return boundary_config

    def _build_positional_embedding_config(
        self,
    ) -> AbsolutePositionalEmbeddingConfig:
        options = self.positional_embedding_options
        return build_position_config(
            options.option,
            num_embeddings=self.sequence_length,
            embedding_dim=self.hidden_dim,
            padding_idx=options.padding_idx,
            auto_expand_flag=options.auto_expand_flag,
        )

    def _build_encoder_config(self) -> "ConfigBase":
        layer_model_config = self._build_encoder_layer_config()
        gate_factory = self._gate_config_factory()
        halting_factory = self._halting_config_factory()
        memory_factory = self._memory_config_factory()
        halting_config = halting_factory.build_halting_config()
        gate_config = gate_factory.build_gate_config()
        sequence_expansion_config = _sequence_expansion.build_sequence_expansion_config(
            self.encoder_options, self.hidden_dim
        )
        layer_config = TransformerEncoderBlockLayerConfig(
            activation=ActivationOptions.DISABLED,
            layer_norm_position=LayerNormPositionOptions.DISABLED,
            normalization=NormalizationOptions.RMS_NORM,
            residual_config=None,
            dropout_probability=0.0,
            gate_config=gate_config,
            halting_config=None,
            layer_model_config=layer_model_config,
            sequence_expansion_config=sequence_expansion_config,
        ).use_gate_defaults()
        shared_memory_config = memory_factory.build_memory_config()
        stack_config = LayerStackConfig(
            input_dim=self.hidden_dim,
            hidden_dim=self.hidden_dim,
            output_dim=self.hidden_dim,
            num_layers=self.encoder_options.num_layers,
            last_layer_bias_option=LastLayerBiasOptions.DEFAULT,
            apply_output_postprocessing_flag=True,
            shared_gate_config=self.layer_controller_options.shared_gate_config,
            shared_halting_config=halting_config,
            shared_memory_config=shared_memory_config,
            layer_config=layer_config,
        )
        recurrent_factory = BertRecurrentConfigFactory(
            recurrent_controller_options=self.recurrent_controller_options,
            gate_config_factory=gate_factory,
            halting_config_factory=halting_factory,
        )
        encoder_config = recurrent_factory.build_config(stack_config)
        if isinstance(encoder_config, RecurrentLayerConfig):
            encoder_config.input_dim = self.hidden_dim
            encoder_config.output_dim = self.hidden_dim
        return encoder_config

    def _build_encoder_layer_config(self) -> TransformerEncoderLayerConfig:
        options = self.encoder_options
        attention_config = (
            disabled_self_attention(
                self.attention_options,
                projection_controls=self,
                causal=options.causal_attention_mask_flag,
                expert_kv=self.expert_attention_use_kv_expert_models_flag,
            )
            or self._build_attention_config()
        )
        feed_forward_config = self._build_feed_forward_config()
        residual_config = AdditiveResidualConfig()
        return TransformerEncoderLayerConfig(
            embedding_dim=self.hidden_dim,
            layer_norm_position=options.layer_norm_position,
            normalization=options.normalization,
            dropout_probability=options.dropout_probability,
            residual_config=residual_config,
            attention_config=attention_config,
            feed_forward_config=feed_forward_config,
        )

    @abstractmethod
    def _build_attention_config(
        self,
    ) -> AttentionVariants.SelfProcessing: ...

    def _build_feed_forward_config(self) -> FeedForwardConfig:
        stack_config = self._build_feed_forward_stack_config()
        return _transformer_stack.feed_forward_config(
            stack_config, self.feed_forward_options.soft_moe_config, self.hidden_dim
        )

    def _build_attention_projection_stack_config(
        self,
    ) -> LayerStackConfig | RecurrentLayerConfig:
        stack_config = self._build_attention_projection_base_stack_config()
        self._apply_attention_projection_controls(stack_config)
        recurrent_factory = self._attention_projection_recurrent_config_factory()
        if recurrent_factory is None:
            return stack_config
        recurrent_config = recurrent_factory.build_config(stack_config)
        if isinstance(recurrent_config, RecurrentLayerConfig):
            recurrent_config.input_dim = self.hidden_dim
            recurrent_config.output_dim = self.hidden_dim
        return recurrent_config

    def _build_attention_projection_base_stack_config(self) -> LayerStackConfig:
        options = self._effective_attention_projection_stack_options()
        attention_projection_base_stack_config = self._build_linear_stack_config(
            hidden_dim=options.hidden_dim,
            num_layers=options.num_layers,
            bias_flag=options.bias_flag,
            activation=options.activation,
            residual_connection_option=options.residual_connection_option,
            residual_block_size=options.residual_block_size,
            residual_rms_norm_epsilon=options.residual_rms_norm_epsilon,
            residual_model_flag=options.residual_model_flag,
            residual_stack_options=options.residual_stack_options,
            layer_norm_position=options.layer_norm_position,
            normalization=options.normalization,
            dropout_probability=options.dropout_probability,
            last_layer_bias_option=options.last_layer_bias_option,
            apply_output_postprocessing_flag=options.apply_output_postprocessing_flag,
        )
        return attention_projection_base_stack_config

    def _apply_attention_projection_controls(
        self,
        stack_config: LayerStackConfig,
    ) -> None:
        gate_factory = self._attention_projection_gate_config_factory()
        halting_factory = self._attention_projection_halting_config_factory()
        memory_factory = self._attention_projection_memory_config_factory()
        _transformer_stack.apply_enabled_controls(
            stack_config,
            self.attention_projection_layer_controller_options,
            self.attention_projection_dynamic_memory_options,
            gate_factory,
            halting_factory,
            memory_factory,
        )

    def _build_feed_forward_stack_config(self) -> "ConfigBase":
        stack_config = self._build_feed_forward_base_stack_config()
        self._apply_feed_forward_controls(stack_config)
        recurrent_factory = self._feed_forward_recurrent_config_factory()
        if recurrent_factory is None:
            return stack_config
        recurrent_config = recurrent_factory.build_config(stack_config)
        if isinstance(recurrent_config, RecurrentLayerConfig):
            recurrent_config.input_dim = self.hidden_dim
            recurrent_config.output_dim = self.hidden_dim
        return recurrent_config

    def _build_feed_forward_base_stack_config(self) -> "ConfigBase":
        options = self._effective_feed_forward_stack_options()
        feed_forward_base_stack_config = self._build_linear_stack_config(
            hidden_dim=options.hidden_dim,
            num_layers=options.num_layers,
            bias_flag=options.bias_flag,
            activation=options.activation,
            residual_connection_option=options.residual_connection_option,
            residual_block_size=options.residual_block_size,
            residual_rms_norm_epsilon=options.residual_rms_norm_epsilon,
            residual_model_flag=options.residual_model_flag,
            residual_stack_options=options.residual_stack_options,
            layer_norm_position=options.layer_norm_position,
            normalization=options.normalization,
            dropout_probability=options.dropout_probability,
            last_layer_bias_option=options.last_layer_bias_option,
            apply_output_postprocessing_flag=options.apply_output_postprocessing_flag,
        )
        return feed_forward_base_stack_config

    def _apply_feed_forward_controls(self, stack_config: "ConfigBase") -> None:
        target_stack = self._feed_forward_control_target_stack(stack_config)
        gate_factory = self._feed_forward_gate_config_factory()
        halting_factory = self._feed_forward_halting_config_factory()
        memory_factory = self._feed_forward_memory_config_factory()
        _transformer_stack.apply_enabled_controls(
            target_stack,
            self.feed_forward_layer_controller_options,
            self.feed_forward_dynamic_memory_options,
            gate_factory,
            halting_factory,
            memory_factory,
        )

    def _feed_forward_control_target_stack(
        self,
        stack_config: "ConfigBase",
    ) -> LayerStackConfig:
        return _transformer_stack.feed_forward_control_stack(stack_config)

    def _build_linear_layer_config(self, *, bias_flag: bool) -> LinearLayerConfig:
        return LinearLayerConfig(
            bias_flag=bias_flag,
        )

    def _build_linear_stack_config(
        self,
        *,
        num_layers: int,
        bias_flag: bool,
        layer_norm_position: LayerNormPositionOptions,
        normalization: NormalizationOptions = NormalizationOptions.RMS_NORM,
        dropout_probability: float,
        input_dim: int | None = None,
        hidden_dim: int | None = None,
        output_dim: int | None = None,
        activation: ActivationOptions | None = None,
        residual_connection_option: type[ResidualConfig] | None = None,
        residual_model_flag: bool = False,
        residual_block_size: int | None = None,
        residual_rms_norm_epsilon: float | None = None,
        residual_stack_options=None,
        last_layer_bias_option: LastLayerBiasOptions = LastLayerBiasOptions.DEFAULT,
        apply_output_postprocessing_flag: bool = True,
    ) -> LayerStackConfig:
        layer_model_config = self._build_linear_layer_config(bias_flag=bias_flag)
        residual_config = build_residual_config(
            residual_connection_option,
            residual_model_flag,
            residual_stack_options,
            residual_block_size=residual_block_size,
            residual_rms_norm_epsilon=residual_rms_norm_epsilon,
        )
        if activation is None:
            activation = self.encoder_options.activation
        layer_config = LayerConfig(
            activation=activation,
            layer_norm_position=layer_norm_position,
            normalization=normalization,
            residual_config=residual_config,
            dropout_probability=dropout_probability,
            gate_config=None,
            halting_config=None,
            layer_model_config=layer_model_config,
        )
        if hidden_dim is None:
            hidden_dim = self.hidden_dim
        return LayerStackConfig(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            num_layers=num_layers,
            last_layer_bias_option=last_layer_bias_option,
            apply_output_postprocessing_flag=apply_output_postprocessing_flag,
            layer_config=layer_config,
        )

    def _gate_config_factory(self) -> BertGateConfigFactory:
        return BertGateConfigFactory(
            layer_controller_options=self.layer_controller_options,
            recurrent_controller_options=self.recurrent_controller_options,
            submodule_stack_options=self.submodule_stack_options,
        )

    def _halting_config_factory(self) -> BertHaltingConfigFactory:
        return BertHaltingConfigFactory(
            layer_controller_options=self.layer_controller_options,
            recurrent_controller_options=self.recurrent_controller_options,
            submodule_stack_options=self.submodule_stack_options,
            output_dim=self.hidden_dim,
        )

    def _memory_config_factory(self) -> BertMemoryConfigFactory:
        stack_options = ExpertsStackOptions(
            hidden_dim=self.hidden_dim,
            bias_flag=True,
            layer_norm_position=self.encoder_options.layer_norm_position,
            normalization=self.encoder_options.normalization,
            num_layers=self.encoder_options.num_layers,
            activation=self.encoder_options.activation,
            residual_connection_option=None,
            residual_block_size=None,
            residual_rms_norm_epsilon=None,
            residual_model_flag=False,
            residual_stack_options=self.submodule_stack_options.residual_stack_options,
            dropout_probability=self.encoder_options.dropout_probability,
            last_layer_bias_option=LastLayerBiasOptions.DEFAULT,
            apply_output_postprocessing_flag=True,
        )
        return BertMemoryConfigFactory(
            stack_options=stack_options,
            dynamic_memory_options=self.dynamic_memory_options,
            submodule_stack_options=self.submodule_stack_options,
        )

    def _effective_attention_projection_stack_options(
        self,
    ) -> ExpertsSubmoduleStackOptions:
        if self.attention_projection_stack_options is not None:
            return self.attention_projection_stack_options
        return ExpertsSubmoduleStackOptions(
            hidden_dim=self.hidden_dim,
            num_layers=self.attention_options.num_layers,
            last_layer_bias_option=LastLayerBiasOptions.DEFAULT,
            apply_output_postprocessing_flag=True,
            activation=self.encoder_options.activation,
            layer_norm_position=LayerNormPositionOptions.DISABLED,
            normalization=NormalizationOptions.RMS_NORM,
            residual_connection_option=None,
            residual_block_size=None,
            residual_rms_norm_epsilon=None,
            residual_model_flag=False,
            residual_stack_options=self.submodule_stack_options.residual_stack_options,
            dropout_probability=0.0,
            bias_flag=self.attention_options.bias_flag,
        )

    def _effective_feed_forward_stack_options(self) -> ExpertsSubmoduleStackOptions:
        if self.feed_forward_stack_options is not None:
            return self.feed_forward_stack_options
        return ExpertsSubmoduleStackOptions(
            hidden_dim=self.hidden_dim,
            num_layers=self.feed_forward_options.num_layers,
            last_layer_bias_option=LastLayerBiasOptions.DEFAULT,
            apply_output_postprocessing_flag=True,
            activation=self.encoder_options.activation,
            layer_norm_position=LayerNormPositionOptions.BEFORE,
            normalization=NormalizationOptions.RMS_NORM,
            residual_connection_option=None,
            residual_block_size=None,
            residual_rms_norm_epsilon=None,
            residual_model_flag=False,
            residual_stack_options=self.submodule_stack_options.residual_stack_options,
            dropout_probability=self.encoder_options.dropout_probability,
            bias_flag=self.feed_forward_options.bias_flag,
        )

    def _attention_projection_gate_config_factory(
        self,
    ) -> BertGateConfigFactory | None:
        if (
            self.attention_projection_layer_controller_options is None
            or self.attention_projection_recurrent_controller_options is None
        ):
            return None
        return BertGateConfigFactory(
            layer_controller_options=(
                self.attention_projection_layer_controller_options
            ),
            recurrent_controller_options=(
                self.attention_projection_recurrent_controller_options
            ),
            submodule_stack_options=(
                self._effective_attention_projection_stack_options()
            ),
            recurrent_stack_inherits_gate_stack=False,
        )

    def _attention_projection_halting_config_factory(
        self,
    ) -> BertHaltingConfigFactory | None:
        if (
            self.attention_projection_layer_controller_options is None
            or self.attention_projection_recurrent_controller_options is None
        ):
            return None
        attention_stack_options = self._effective_attention_projection_stack_options()
        return BertHaltingConfigFactory(
            layer_controller_options=(
                self.attention_projection_layer_controller_options
            ),
            recurrent_controller_options=(
                self.attention_projection_recurrent_controller_options
            ),
            submodule_stack_options=attention_stack_options,
            output_dim=attention_stack_options.hidden_dim,
            halting_stack_defaults=attention_stack_options,
            recurrent_stack_inherits_halting_stack=False,
        )

    def _attention_projection_memory_config_factory(
        self,
    ) -> BertMemoryConfigFactory | None:
        if self.attention_projection_dynamic_memory_options is None:
            return None
        attention_stack_options = self._effective_attention_projection_stack_options()
        return BertMemoryConfigFactory(
            stack_options=attention_stack_options,
            dynamic_memory_options=(self.attention_projection_dynamic_memory_options),
            submodule_stack_options=attention_stack_options,
        )

    def _attention_projection_recurrent_config_factory(
        self,
    ) -> BertRecurrentConfigFactory | None:
        gate_factory = self._attention_projection_gate_config_factory()
        halting_factory = self._attention_projection_halting_config_factory()
        if (
            self.attention_projection_recurrent_controller_options is None
            or gate_factory is None
            or halting_factory is None
        ):
            return None
        return BertRecurrentConfigFactory(
            recurrent_controller_options=(
                self.attention_projection_recurrent_controller_options
            ),
            gate_config_factory=gate_factory,
            halting_config_factory=halting_factory,
        )

    def _feed_forward_gate_config_factory(self) -> BertGateConfigFactory | None:
        if (
            self.feed_forward_layer_controller_options is None
            or self.feed_forward_recurrent_controller_options is None
        ):
            return None
        return BertGateConfigFactory(
            layer_controller_options=self.feed_forward_layer_controller_options,
            recurrent_controller_options=(
                self.feed_forward_recurrent_controller_options
            ),
            submodule_stack_options=self._effective_feed_forward_stack_options(),
            recurrent_stack_inherits_gate_stack=False,
        )

    def _feed_forward_halting_config_factory(
        self,
    ) -> BertHaltingConfigFactory | None:
        if (
            self.feed_forward_layer_controller_options is None
            or self.feed_forward_recurrent_controller_options is None
        ):
            return None
        feed_forward_stack_options = self._effective_feed_forward_stack_options()
        return BertHaltingConfigFactory(
            layer_controller_options=self.feed_forward_layer_controller_options,
            recurrent_controller_options=(
                self.feed_forward_recurrent_controller_options
            ),
            submodule_stack_options=feed_forward_stack_options,
            output_dim=feed_forward_stack_options.hidden_dim,
            halting_stack_defaults=feed_forward_stack_options,
            recurrent_stack_inherits_halting_stack=False,
        )

    def _feed_forward_memory_config_factory(self) -> BertMemoryConfigFactory | None:
        if self.feed_forward_dynamic_memory_options is None:
            return None
        feed_forward_stack_options = self._effective_feed_forward_stack_options()
        return BertMemoryConfigFactory(
            stack_options=feed_forward_stack_options,
            dynamic_memory_options=self.feed_forward_dynamic_memory_options,
            submodule_stack_options=feed_forward_stack_options,
        )

    def _feed_forward_recurrent_config_factory(
        self,
    ) -> BertRecurrentConfigFactory | None:
        gate_factory = self._feed_forward_gate_config_factory()
        halting_factory = self._feed_forward_halting_config_factory()
        if (
            self.feed_forward_recurrent_controller_options is None
            or gate_factory is None
            or halting_factory is None
        ):
            return None
        return BertRecurrentConfigFactory(
            recurrent_controller_options=(
                self.feed_forward_recurrent_controller_options
            ),
            gate_config_factory=gate_factory,
            halting_config_factory=halting_factory,
        )
