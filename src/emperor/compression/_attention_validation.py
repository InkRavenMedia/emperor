"""Compatibility checks for asymmetric reads and writes over compressed sequences."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Protocol, cast, runtime_checkable

from torch import Tensor

from emperor._validation import AdaptiveGroupingTraversal
from emperor.compression._config import CompressionConfig
from emperor.compression._decoder_validation import DecoderValidator
from emperor.compression._methods import (
    CrossAttentionDecoderConfig,
    LatentResamplerConfig,
)
from emperor.compression._options import DecoderQueryOptions
from emperor.compression._projection_validation import TokenProjectionValidator
from emperor.compression._validation import CompressionValidator
from emperor.nn import TokenAxisModel

if TYPE_CHECKING:
    from emperor.attention import MultiHeadAttentionConfig
    from emperor.experts import SparseTopKMixtureOfExpertsConfig

    class _AttentionChecks(Protocol):
        def validate_required_fields(self, cfg: MultiHeadAttentionConfig) -> None: ...
        def validate_field_types(self, cfg: MultiHeadAttentionConfig) -> None: ...
        def validate(self, model: SimpleNamespace) -> None: ...
        def validate_independent_rows(self, child: object, path: str) -> None: ...

    class _AttentionOwner(Protocol):
        VALIDATOR: _AttentionChecks


@runtime_checkable
class _AttentionProjections(Protocol):
    # Token mixers also expose projection models, but have no independent
    # query and source capacities.
    embedding_dim: int | None
    num_heads: int | None
    source_sequence_length: int | None
    target_sequence_length: int | None

    def projection_shapes(self) -> dict[str, tuple[int, int]]: ...
    def projection_roots(self) -> dict[str, object]: ...


@runtime_checkable
class _RoutedQueries(Protocol):
    use_kv_expert_models_flag: bool | None
    experts_config: SparseTopKMixtureOfExpertsConfig | None


class CrossAttentionValidator:
    PROJECTION_VALIDATOR = TokenProjectionValidator

    @classmethod
    def validate_attention(
        cls,
        config: LatentResamplerConfig | CrossAttentionDecoderConfig,
        input_dim: int,
        max_slots: int,
    ) -> None:
        heads = config.num_heads
        if heads is not None and (
            type(heads) is not int or heads < 1 or input_dim % heads
        ):
            raise ValueError("num_heads must be a positive divisor of input_dim.")
        template = config.attention_config
        if template is None:
            return

        if not isinstance(cast(object, template), _AttentionProjections):
            raise TypeError(
                "attention_config requires a projected attention model with "
                "independent queries, such as IndependentAttentionConfig."
            )
        if template.embedding_dim is not None and (
            type(template.embedding_dim) is not int
            or template.embedding_dim != input_dim
        ):
            raise ValueError("attention_config.embedding_dim must match input_dim.")
        if template.num_heads is not None and (
            type(template.num_heads) is not int
            or template.num_heads < 1
            or (heads is not None and heads != template.num_heads)
        ):
            raise ValueError(
                "attention_config.num_heads must be positive and match num_heads."
            )

        bound = CompressionConfig.bind_attention(config, input_dim, max_slots)
        assert bound is not None
        cls.validate_child(bound)

    @classmethod
    def validate_child(cls, bound: MultiHeadAttentionConfig) -> None:
        try:
            validator = cast("_AttentionOwner", bound.registry_owner()).VALIDATOR
        except NotImplementedError as error:
            raise TypeError(
                "attention_config requires a concrete attention model."
            ) from error
        validator.validate_required_fields(bound)
        validator.validate_field_types(bound)
        cls.validate_cross_attention_template(bound)
        # Run the selected owner's full preflight with the same configuration
        # fields its constructor exposes, before allocating either attention.
        validator.validate(SimpleNamespace(cfg=bound, **vars(bound)))
        cls.validate_projection_rows(bound, validator)
        shapes: set[tuple[int, int, int]] = set()
        for role, (inputs, outputs) in bound.projection_shapes().items():
            template = bound.projection_template(role)
            key = id(template), inputs, outputs
            if template is not None and key not in shapes:
                shapes.add(key)
                dimensions = TokenAxisModel(inputs, outputs)
                cls.PROJECTION_VALIDATOR.validate_bound_model(
                    dimensions.prepare(template)
                )

    @staticmethod
    def validate_cross_attention_template(template: MultiHeadAttentionConfig) -> None:
        if template.causal_attention_mask_flag:
            raise ValueError(
                "Cross-attention requires causal_attention_mask_flag=False."
            )
        if template.source_memory_flag:
            raise ValueError("source_memory_flag requires self-attention.")
        for field in ("rotary_base", "window_radius", "global_positions"):
            if getattr(template, field, None) is not None:
                raise ValueError(f"{field} requires self-attention.")
        roles = template.projection_shapes()
        if "qkv" in roles:
            raise ValueError(
                "FUSED cannot cross-attend. Use SEPARATE or FUSED_KEY_VALUE."
            )
        for field in ("query_key_projection_dim", "value_projection_dim"):
            width = getattr(template, field)
            if width < 0:
                raise ValueError(f"{field} must be nonnegative.")
            if hasattr(template, "projection_strategy") and width not in (
                0,
                template.embedding_dim,
            ):
                raise ValueError(f"{field} must resolve to input_dim.")
        if "key_value" in roles:
            projection = template.projection_template("key_value")
            if callable(getattr(projection, "transition_configs", None)):
                raise ValueError(
                    "Recurrent cross-attention projections require SEPARATE."
                )
        if isinstance(template, _RoutedQueries):
            if template.use_kv_expert_models_flag:
                raise ValueError(
                    "Cross-attention requires shared key/value projections."
                )
            if getattr(template.experts_config, "sampler_config", None) is None:
                raise TypeError(
                    "Sparse cross-attention requires experts_config and a SamplerConfig."
                )
        elif "query" not in roles:
            raise ValueError("Cross-attention requires independent input queries.")

    @staticmethod
    def validate_projection_rows(
        template: MultiHeadAttentionConfig, validator: _AttentionChecks
    ) -> None:
        roots = template.projection_roots()
        if isinstance(template, _RoutedQueries):
            roots["experts_config"] = template.experts_config
        path = AdaptiveGroupingTraversal(roots, root="attention_config").first_path()
        if path is not None:
            raise ValueError(f"{path} adaptive grouping requires self-attention.")
        validator.validate_independent_rows(roots, "attention_config")


class LatentResamplerValidator(CompressionValidator, CrossAttentionValidator):
    @classmethod
    def validate_method(cls, config: CompressionConfig) -> None:
        method = config.method_or_default(LatentResamplerConfig)
        if method.read_iterations is not None and (
            type(method.read_iterations) is not int or method.read_iterations < 1
        ):
            raise ValueError("read_iterations must be a positive integer.")
        cls.validate_attention(method, config.feature_width, config.slot_budget)
        reader = method.attention_config
        if reader is not None and reader.target_sequence_length is not None:
            length = config.sequence_length or reader.source_sequence_length
            count = min(config.slot_budget, length or config.slot_budget)
            if reader.target_sequence_length < count:
                raise ValueError(
                    "target_sequence_length cannot hold all latent queries."
                )


class CrossAttentionDecoderValidator(CrossAttentionValidator, DecoderValidator):
    CONFIG = CrossAttentionDecoderConfig

    @classmethod
    def validate(cls, config: CrossAttentionDecoderConfig) -> None:
        if type(config.input_dim) is not int or config.input_dim < 1:
            raise ValueError("Cross-attention input_dim must be a positive integer.")
        if type(config.max_slots) is not int or config.max_slots < 1:
            raise ValueError("Cross-attention max_slots must be a positive integer.")
        if config.query_option is not None and not isinstance(
            cast(object, config.query_option), DecoderQueryOptions
        ):
            raise TypeError("query_option must be a DecoderQueryOptions member.")
        if config.query_option is DecoderQueryOptions.LEARNED:
            if type(config.max_positions) is not int or config.max_positions < 1:
                raise ValueError(
                    "LEARNED queries require a positive integer max_positions."
                )
        elif config.max_positions is not None:
            raise ValueError("max_positions is only used for LEARNED queries.")
        cls.validate_attention(config, config.input_dim, config.max_slots)

    @staticmethod
    def validate_length(
        config: CrossAttentionDecoderConfig, length: int, slots: int | None = None
    ) -> None:
        if config.max_positions is not None and length > config.max_positions:
            raise ValueError("Original sequence length exceeds LEARNED max_positions.")
        template = config.attention_config
        if template is None:
            return
        target = template.target_sequence_length
        source = template.source_sequence_length
        if target is not None and target < length:
            raise ValueError("target_sequence_length cannot hold all output queries.")
        if slots is not None and source is not None and source < slots:
            raise ValueError("source_sequence_length cannot hold all processed slots.")

    @classmethod
    def validate_inputs(
        cls,
        config: CrossAttentionDecoderConfig,
        original: Tensor,
        processed: Tensor,
        positions: Tensor | None,
    ) -> None:
        cls.validate_slot_inputs(config, original, processed, positions)
        cls.validate_length(config, original.size(1), processed.size(1))
