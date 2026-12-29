import math
from dataclasses import dataclass, field

from emperor.config import ConfigBase, optional_field
from emperor.embedding.absolute import AbsolutePositionalEmbeddingConfig
from emperor.embedding.hierarchical import HierarchicalByteDecoderConfig
from emperor.layers import (
    LayerNormPositionOptions,
    LayerStackConfig,
    NormalizationOptions,
    RecurrentCompositionConfig,
)
from emperor.neuron import NeuronClusterConfig
from models._supervision import EncoderSupervisionConfig
from models.bert.expert_linear_adaptive._boundary_config_factory import (
    BertBoundaryConfig,
)


@dataclass
class ExperimentConfig(ConfigBase):
    continuation_length: int = field(default=0, kw_only=True)
    context_mask_probability: float = field(default=0.15, kw_only=True)
    masked_word_weight: float = field(default=0.5, kw_only=True)
    continuation_weight: float = field(default=0.5, kw_only=True)
    count_loss_weight: float = field(default=1.0, kw_only=True)
    count_cost: float = field(default=0.1, kw_only=True)
    supervision: EncoderSupervisionConfig | None = field(
        default=None,
        kw_only=True,
        metadata={"help": "Training-only supervision by encoder site."},
    )
    encoder_layer_norm_position: LayerNormPositionOptions | None = field(
        default=None, kw_only=True
    )
    encoder_output_normalization: NormalizationOptions = field(
        default=NormalizationOptions.LAYER_NORM, kw_only=True
    )
    positional_embedding_config: AbsolutePositionalEmbeddingConfig | None = (
        optional_field(
            "Config for the absolute positional embedding added to token embeddings."
        )
    )
    boundary_config: BertBoundaryConfig | None = optional_field(
        "Resolved configuration for BERT token embeddings and MLM/NSP heads."
    )
    masked_word_decoder_config: HierarchicalByteDecoderConfig | None = optional_field(
        "Byte decoder for reconstructing masked words."
    )
    encoder_config: (
        LayerStackConfig | RecurrentCompositionConfig | NeuronClusterConfig | None
    ) = optional_field(
        "Config for the transformer encoder block (a stack of encoder-layer blocks), "
        "optionally wrapped in a recurrent layer."
    )

    def validate_prediction(
        self, *, pending_cluster: bool = False, sequence_length: int | None = None
    ) -> None:
        from models._sequence_expansion import expansion_config

        if type(self.continuation_length) is not int or self.continuation_length < 0:
            raise ValueError("continuation_length must be a nonnegative integer.")
        if not self.continuation_length:
            return
        from emperor.layers import FlowReasoningRecurrentConfig

        if isinstance(self.encoder_config, FlowReasoningRecurrentConfig):
            raise ValueError(
                "Whole-answer flow requires the categorical BERT MLM decoder."
            )
        if self.masked_word_decoder_config is None:
            raise ValueError(
                "Predictive BERT requires a hierarchical masked-word dataset."
            )
        if not 0 <= self.context_mask_probability <= 1:
            raise ValueError("context_mask_probability must be in [0,1].")
        for weight in (
            self.masked_word_weight,
            self.continuation_weight,
            self.count_loss_weight,
            self.count_cost,
        ):
            if (
                type(weight) not in (int, float)
                or not math.isfinite(weight)
                or weight < 0
            ):
                raise ValueError(
                    "Predictive weights and count cost must be finite and nonnegative."
                )
        from emperor.transformer.sequence_expansion import SequenceExpansion

        if self.encoder_config is None:
            raise ValueError("Predictive BERT requires an encoder.")
        expansion = expansion_config(self.encoder_config)
        if expansion is None or expansion.policy is None:
            raise ValueError(
                "Predictive BERT requires a scheduled sequence expansion owner."
            )
        from emperor.transformer.sequence_expansion import ExpansionOwner

        policy = expansion.policy
        if not pending_cluster or policy.owner is not ExpansionOwner.NEURON:
            SequenceExpansion.VALIDATOR.validate_hierarchy(self.encoder_config)
        if policy.budget is None or policy.budget > self.continuation_length:
            raise ValueError(
                "Set sequence_expansion_budget within the continuation_length."
            )
        can_mask = self.masked_word_weight > 0 and self.context_mask_probability > 0
        can_forecast = (
            self.continuation_weight > 0
            and policy.budget > 0
            and (
                policy.max_length is None
                or sequence_length is None
                or policy.max_length > sequence_length
            )
        )
        if not can_mask and not can_forecast:
            raise ValueError(
                "No word prediction signal. Enable masking with positive weight or allow a weighted continuation beyond the context."
            )
        if not policy.enabled:
            raise ValueError("Predictive BERT needs an enabled expansion owner.")
        if policy.fixed_count is None and (
            policy.budget == 0
            or (
                not policy.allow_stop
                and (expansion.max_new_tokens == 1 or policy.budget <= 1)
            )
        ):
            raise ValueError(
                "A single feasible count has no count gradient. Use fixed_count or allow_stop."
            )
        if policy.fixed_count is None and (
            not policy.exploration or not self.count_loss_weight
        ):
            raise ValueError(
                "Adaptive horizons require positive exploration and count_loss_weight."
            )
