from collections.abc import Iterator
from dataclasses import dataclass

from emperor.layers import (
    LayerConfig,
    LayerStackConfig,
    RecurrentCompositionConfig,
)
from emperor.transformer._config import (
    DisabledSelfAttentionConfig,
    TransformerDecoderLayerConfig,
    TransformerEncoderLayerConfig,
)

StackConfig = LayerStackConfig | RecurrentCompositionConfig
TransformerLayerConfig = TransformerEncoderLayerConfig | TransformerDecoderLayerConfig
StackLayers = tuple[TransformerLayerConfig, ...]


@dataclass(frozen=True)
class TransformerStackView:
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
    source_self_disabled: bool
    target_self_disabled: bool

    @staticmethod
    def has_disabled_self(layers: StackLayers) -> bool:
        return any(
            isinstance(
                layer.attention_config
                if isinstance(layer, TransformerEncoderLayerConfig)
                else layer.self_attention_config,
                DisabledSelfAttentionConfig,
            )
            for layer in layers
        )

    @staticmethod
    def requires_causal_prefix(layer: TransformerLayerConfig) -> bool:
        if isinstance(layer, TransformerEncoderLayerConfig):
            return getattr(layer.attention_config, "causal_attention_mask_flag", False)
        return any(
            getattr(attention, "causal_attention_mask_flag", False)
            for attention in (layer.self_attention_config, layer.cross_attention_config)
        )

    @classmethod
    def from_axes(
        cls,
        source_axes: set[bool | None],
        target_axes: set[bool | None],
        *,
        uses_cross_attention: bool,
        ignores_cross_masks: bool,
        source_self_disabled: bool,
        target_self_disabled: bool,
    ) -> "TransformerLayout":
        return cls(
            uses_cross_attention=uses_cross_attention,
            ignores_cross_masks=ignores_cross_masks,
            source_context_axis=cls.__required_context_axis(source_axes),
            target_context_axis=cls.__required_context_axis(target_axes),
            source_self_disabled=source_self_disabled,
            target_self_disabled=target_self_disabled,
        )

    @staticmethod
    def batch_axes(layers: StackLayers) -> set[bool | None]:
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
        if None in axes and len(axes) > 1:
            return True in axes
        return None
