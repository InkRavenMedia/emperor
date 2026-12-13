"""Follow the configured stack transitions, stopping at each Transformer layer."""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, cast

from emperor._validation import AdaptiveGroupingTraversal, ValidatorBase
from emperor.attention import MultiHeadAttentionConfig, SelfAttentionConfig
from emperor.layers import (
    LayerConfig,
    LayerStackConfig,
    NormalizationOptions,
    RecurrentCompositionConfig,
)
from emperor.transformer._config import (
    TransformerDecoderBlockLayerConfig,
    TransformerDecoderLayerConfig,
    TransformerEncoderBlockLayerConfig,
    TransformerEncoderLayerConfig,
)

if TYPE_CHECKING:
    from emperor.transformer._model import Transformer

    class _AttentionChecks(Protocol):
        def validate_head_divisibility(
            self, config: MultiHeadAttentionConfig
        ) -> None: ...
        def validate_rotary_config(
            self, config: SelfAttentionConfig, head_dim: int
        ) -> None: ...

    class _AttentionOwner(Protocol):
        VALIDATOR: _AttentionChecks


StackConfig = LayerStackConfig | RecurrentCompositionConfig
TransformerLayerConfig = TransformerEncoderLayerConfig | TransformerDecoderLayerConfig
_StackLayers = tuple[TransformerLayerConfig, ...]


@dataclass(frozen=True)
class TransformerStackView:
    """Follow transition paths up to the Transformer layer, excluding expert bodies."""

    stack: object
    path: str = ""

    def entries(self) -> Iterator[tuple[str, object]]:
        yield self.path, self.stack
        if isinstance(self.stack, RecurrentCompositionConfig):
            for name, transition in self.stack.transition_config_items():
                yield from TransformerStackView(
                    transition, f"{self.path}.{name}"
                ).entries()
        elif isinstance(self.stack, LayerStackConfig):
            yield from TransformerStackView(
                self.stack.layer_config, f"{self.path}.layer_config"
            ).entries()
        elif isinstance(self.stack, LayerConfig):
            yield from TransformerStackView(
                self.stack.layer_model_config, f"{self.path}.layer_model_config"
            ).entries()

    def layers(self) -> Iterator[TransformerLayerConfig]:
        for _, config in self.entries():
            if isinstance(config, TransformerLayerConfig):
                yield config


@dataclass(frozen=True)
class TransformerLayout:
    uses_cross_attention: bool
    ignores_cross_masks: bool
    source_context_axis: bool | None
    target_context_axis: bool | None

    @classmethod
    def from_layers(
        cls,
        encoder: _StackLayers,
        decoder: _StackLayers,
        *,
        uses_cross_attention: bool,
        ignores_cross_masks: bool,
    ) -> "TransformerLayout":
        source_axes = cls.__batch_axes(encoder)
        target_axes = cls.__batch_axes(decoder)
        if uses_cross_attention:
            target_axes.update(source_axes)
        return cls(
            uses_cross_attention=uses_cross_attention,
            ignores_cross_masks=ignores_cross_masks,
            source_context_axis=cls.__required_context_axis(source_axes),
            target_context_axis=cls.__required_context_axis(target_axes),
        )

    @staticmethod
    def cross_attention_enabled(layers: _StackLayers) -> bool:
        return any(
            isinstance(layer, TransformerDecoderLayerConfig)
            and layer.cross_attention_config is not None
            for layer in layers
        )

    @staticmethod
    def __batch_axes(layers: _StackLayers) -> set[bool | None]:
        axes: set[bool | None] = set()
        for layer in layers:
            if isinstance(layer, TransformerEncoderLayerConfig):
                attention_configs = (layer.attention_config,)
            else:
                attention_configs = (
                    layer.self_attention_config,
                    layer.cross_attention_config,
                )
            for attention in attention_configs:
                if attention is not None:
                    axes.add(attention.batch_first_flag)
        return axes

    @staticmethod
    def __required_context_axis(axes: set[bool | None]) -> bool | None:
        """Only mixed explicit and deferred layouts constrain a recurrent context."""
        if True in axes and False in axes:
            raise ValueError(
                "Connected Transformer attention layers must agree on batch_first_flag."
            )
        if None in axes and len(axes) > 1:
            return True in axes
        return None


class TransformerTopologyValidator(ValidatorBase):
    @classmethod
    def _validate_stacks(
        cls, model: "Transformer"
    ) -> tuple[_StackLayers, _StackLayers]:
        cls._validate_normalization(getattr(model.cfg, "final_normalization", None))
        encoder = model.cfg.encoder_stack_config
        decoder = model.cfg.decoder_stack_config
        if encoder is None and decoder is None:
            raise ValueError(
                "TransformerConfig requires at least one of "
                "encoder_stack_config or decoder_stack_config to be set; "
                "both are None."
            )
        cls._validate_stack_config_types(encoder, decoder)
        encoder_layers = cls._inspect_stack(
            encoder, "TransformerConfig.encoder_stack_config"
        )
        decoder_layers = cls._inspect_stack(
            decoder, "TransformerConfig.decoder_stack_config"
        )
        cls._validate_decoder_cross_attention_has_encoder(encoder, decoder)
        return encoder_layers, decoder_layers

    @staticmethod
    def _resolve_layout(
        encoder: _StackLayers, decoder: _StackLayers
    ) -> TransformerLayout:
        cross_attention = TransformerLayout.cross_attention_enabled(decoder)
        # A generic stack may define its own use for the supplied masks.
        ignores_cross_masks = not cross_attention and any(
            isinstance(layer, TransformerDecoderLayerConfig) for layer in decoder
        )
        return TransformerLayout.from_layers(
            encoder,
            decoder,
            uses_cross_attention=cross_attention,
            ignores_cross_masks=ignores_cross_masks,
        )

    @staticmethod
    def _validate_normalization(normalization: object) -> None:
        if normalization is not None and not isinstance(
            normalization, NormalizationOptions
        ):
            raise TypeError(
                "final_normalization must be a NormalizationOptions value or None"
            )

    @staticmethod
    def _validate_stack_config_types(*stacks: object) -> None:
        for stack in stacks:
            if stack is not None and not isinstance(stack, StackConfig):
                raise TypeError(
                    "Transformer stack configurations must be LayerStackConfig or "
                    f"RecurrentCompositionConfig, got {type(stack).__name__}."
                )

    @staticmethod
    def validate_attention_geometry(attention: MultiHeadAttentionConfig) -> None:
        """Ask the selected attention owner before allocating earlier layers."""
        validator = cast("_AttentionOwner", attention.registry_owner()).VALIDATOR
        validator.validate_head_divisibility(attention)
        if isinstance(attention, SelfAttentionConfig):
            assert (
                attention.embedding_dim is not None and attention.num_heads is not None
            )
            validator.validate_rotary_config(
                attention, attention.embedding_dim // attention.num_heads
            )

    @staticmethod
    def _inspect_stack(stack: StackConfig | None, path: str) -> _StackLayers:
        layers: list[TransformerLayerConfig] = []
        for location, config in TransformerStackView(stack, path).entries():
            if isinstance(config, TransformerLayerConfig):
                layers.append(config)
                continue
            if isinstance(
                config,
                (
                    TransformerEncoderBlockLayerConfig,
                    TransformerDecoderBlockLayerConfig,
                ),
            ):
                from emperor.transformer.sequence_expansion import SequenceExpansion

                if config.sequence_expansion_config is not None:
                    SequenceExpansion.VALIDATOR.validate_template(
                        config.sequence_expansion_config
                    )
            if isinstance(config, LayerStackConfig):
                gate = config.shared_gate_config
                gate_path = f"{location}.shared_gate_config"
            elif isinstance(config, (RecurrentCompositionConfig, LayerConfig)):
                gate = config.gate_config
                gate_path = f"{location}.gate_config"
            else:
                continue
            grouping_path = AdaptiveGroupingTraversal(gate, root=gate_path).first_path()
            if grouping_path is not None:
                raise ValueError(
                    "Enabled adaptive parameter grouping is not supported in an "
                    "outer Transformer gate because that gate receives rank-three "
                    f"token tensors. Found grouping at {grouping_path}."
                )

        return tuple(layers)

    @staticmethod
    def _validate_decoder_cross_attention_has_encoder(
        encoder_stack_config: StackConfig | None,
        decoder_stack_config: StackConfig | None,
    ) -> None:
        if encoder_stack_config is None and TransformerLayout.cross_attention_enabled(
            tuple(TransformerStackView(decoder_stack_config).layers())
        ):
            raise ValueError(
                "A decoder-only Transformer (no encoder_stack_config) must "
                "configure the decoder layer with cross_attention_config=None; "
                "cross-attention requires encoder output."
            )
