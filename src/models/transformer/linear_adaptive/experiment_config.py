from dataclasses import dataclass, field

from emperor.config import ConfigBase, optional_field
from emperor.embedding.absolute import AbsolutePositionalEmbeddingConfig
from emperor.layers import (
    LayerStackConfig,
    NormalizationOptions,
    RecurrentCompositionConfig,
)
from emperor.neuron import NeuronClusterConfig


@dataclass
class ExperimentConfig(ConfigBase):
    encoder_output_normalization: NormalizationOptions = field(
        default=NormalizationOptions.LAYER_NORM, kw_only=True
    )
    decoder_output_normalization: NormalizationOptions = field(
        default=NormalizationOptions.LAYER_NORM, kw_only=True
    )
    source_positional_embedding_config: AbsolutePositionalEmbeddingConfig | None = (
        optional_field("Source positions.")
    )
    target_positional_embedding_config: AbsolutePositionalEmbeddingConfig | None = (
        optional_field("Target positions.")
    )
    encoder_config: (
        LayerStackConfig | RecurrentCompositionConfig | NeuronClusterConfig | None
    ) = optional_field("Encoder stack.")
    decoder_config: LayerStackConfig | RecurrentCompositionConfig | None = (
        optional_field("Decoder stack.")
    )
    vocab_size: int | None = optional_field("Shared vocabulary size.")
    model_dim: int | None = optional_field("Transformer width.")
    source_sequence_length: int | None = optional_field("Maximum source length.")
    target_sequence_length: int | None = optional_field("Maximum target length.")
    dropout_probability: float | None = optional_field("Embedding dropout.")
    pad_token_id: int | None = optional_field("PAD ID.")
    bos_token_id: int | None = optional_field("BOS ID.")
    eos_token_id: int | None = optional_field("EOS ID.")
    label_smoothing: float | None = optional_field("Label smoothing.")
    warmup_steps: int | None = optional_field("Scheduler warmup.")
    generation_metrics_flag: bool | None = optional_field("Enable BLEU.")
