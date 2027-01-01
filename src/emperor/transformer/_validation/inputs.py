from typing import TYPE_CHECKING, Protocol, cast

import torch
from torch import Tensor

from emperor._validation import RecurrentSlotLayout
from emperor.nn import Module
from emperor.transformer._topology import TransformerLayout

if TYPE_CHECKING:
    from emperor.transformer._layers.decoder import TransformerDecoderLayer
    from emperor.transformer._layers.encoder import TransformerEncoderLayer
    from emperor.transformer._model import Transformer

    class _AttentionInputs(Protocol):
        batch_first_flag: bool | None

        def validate_attention_masks(
            self,
            query: Tensor,
            source: Tensor,
            key_padding_mask: Tensor | None,
            attention_mask: Tensor | None,
            *,
            query_padding_mask: Tensor | None = None,
            query_attention_mask: Tensor | None = None,
        ) -> None: ...


class TransformerInputValidator:
    @staticmethod
    def validate_disabled_self_inputs(hidden: object, padding: object) -> None:
        if not isinstance(hidden, Tensor) or not hidden.is_floating_point():
            raise TypeError("Transformer inputs must be floating point tensors.")
        if hidden.ndim not in (2, 3) or min(hidden.shape) < 1:
            raise ValueError(
                "Transformer inputs must be nonempty rank two or three tensors."
            )
        if padding is None:
            return
        if not isinstance(padding, Tensor) or padding.device != hidden.device:
            raise ValueError("key_padding_mask must be a tensor on the input device.")
        if padding.dtype != torch.bool and (
            not padding.is_floating_point()
            or (not padding.is_meta and not ((padding == 0) | padding.isneginf()).all())
        ):
            raise ValueError(
                "key_padding_mask must use Boolean exclusions or additive 0/-inf values."
            )

    @staticmethod
    def validate_disabled_self_mask(attention_mask: Tensor | None) -> None:
        if attention_mask is not None:
            raise ValueError(
                "A pairwise attention_mask requires an active self-attention sublayer."
            )

    @staticmethod
    def __batch_first(hidden: Tensor, explicit: bool | None) -> bool | None:
        if explicit is not None:
            return explicit
        if hidden.ndim != 3:
            return False
        return RecurrentSlotLayout.current_batch_first()

    @staticmethod
    def validate_batch_layout(layout: bool | None) -> None:
        if layout is None:
            raise ValueError(
                "Batched attention requires batch_first_flag or an explicit "
                "enclosing recurrent layout."
            )

    @classmethod
    def validate_grouped_consumers(
        cls,
        model: "TransformerEncoderLayer | TransformerDecoderLayer",
        hidden: Tensor,
        padding_mask: Tensor | None,
        attention_mask: Tensor | None,
        *,
        cross_model: Module | None = None,
        cross_attention_mask: Tensor | None = None,
        encoder_output: Tensor | None = None,
        encoder_padding_mask: Tensor | None = None,
    ) -> None:
        attention = cast("_AttentionInputs | None", model.self_attention_model)
        if attention is None:
            cls.validate_disabled_self_mask(attention_mask)
            if model.feed_forward_layer.uses_soft_moe and hidden.ndim != 3:
                raise ValueError(
                    "Soft MoE FeedForward requires rank-three sequence input."
                )
        explicit_mask = attention_mask is not None or (
            cross_model is not None and cross_attention_mask is not None
        )
        if model.feed_forward_layer.uses_soft_moe and explicit_mask:
            raise ValueError(
                "Soft MoE does not support explicit pairwise attention masks."
            )
        grouping = model.grouping
        if attention is not None and (
            (
                grouping.enabled
                and (padding_mask is not None or attention_mask is not None)
            )
            or (cross_model is not None and attention_mask is not None)
        ):
            attention.validate_attention_masks(
                hidden, hidden, padding_mask, attention_mask
            )
        if (
            cross_model is not None
            and encoder_output is not None
            and (
                attention is None
                or encoder_padding_mask is not None
                or cross_attention_mask is not None
                or padding_mask is not None
                or attention_mask is not None
            )
        ):
            cross = cast("_AttentionInputs", cross_model)
            cross.validate_attention_masks(
                hidden,
                encoder_output,
                encoder_padding_mask,
                cross_attention_mask,
                query_padding_mask=padding_mask,
                query_attention_mask=attention_mask,
            )
        if not grouping.enabled:
            return
        batch_first = cls.__batch_first(
            hidden,
            attention.batch_first_flag
            if attention is not None
            else model.feed_forward_layer.batch_first,
        )
        cls.validate_batch_layout(batch_first)
        grouping.validate_sequence(hidden, batch_first=cast(bool, batch_first))
        grouping.validate_padding(padding_mask)
        if explicit_mask or model.feed_forward_layer.causal_prefix_flag:
            raise ValueError(
                "Adaptive grouping context sharing is restricted after causal or explicitly masked attention."
            )

    @classmethod
    def validate_encoder_layer_forward_inputs(
        cls,
        model: "TransformerEncoderLayer",
        source_token_embeddings: "Tensor",
        source_key_padding_mask: "Tensor | None" = None,
    ) -> None:
        if model.self_attention_layer is None:
            cls.validate_disabled_self_inputs(
                source_token_embeddings, source_key_padding_mask
            )
        cls._validate_last_dim(
            source_token_embeddings, model.embedding_dim, "source_token_embeddings"
        )
        cls._validate_transformer_key_padding_mask_shape(
            source_token_embeddings,
            source_key_padding_mask,
            model.feed_forward_layer.batch_first,
        )

    @classmethod
    def validate_decoder_layer_forward_inputs(
        cls,
        model: "TransformerDecoderLayer",
        target_token_embeddings: "Tensor",
        encoder_output: "Tensor | None",
        target_key_padding_mask: "Tensor | None" = None,
    ) -> None:
        if model.self_attention_layer is None:
            cls.validate_disabled_self_inputs(
                target_token_embeddings, target_key_padding_mask
            )
        cls._validate_last_dim(
            target_token_embeddings, model.embedding_dim, "target_token_embeddings"
        )
        cls._validate_transformer_key_padding_mask_shape(
            target_token_embeddings,
            target_key_padding_mask,
            model.feed_forward_layer.batch_first,
        )
        if model.cross_attention_model is None:
            return
        if encoder_output is None:
            raise ValueError(
                "TransformerDecoderLayer with cross-attention requires "
                "encoder_output, received None."
            )
        if model.self_attention_layer is None:
            cls.validate_disabled_self_inputs(encoder_output, None)
        if target_token_embeddings.ndim == 3:
            target_layout = cls.__batch_first(
                target_token_embeddings, model.feed_forward_layer.batch_first
            )
            cls.validate_batch_layout(target_layout)
            cross_layout = cls.__batch_first(
                target_token_embeddings,
                cast("_AttentionInputs", model.cross_attention_model).batch_first_flag,
            )
            cls.validate_batch_layout(cross_layout)
            cls._validate_decoder_layouts(target_layout, cross_layout)
        cls._validate_last_dim(encoder_output, model.embedding_dim, "encoder_output")

    @staticmethod
    def _validate_decoder_layouts(target: bool | None, cross: bool | None) -> None:
        if target is not None and cross is not None and target != cross:
            raise ValueError(
                "Decoder self-attention and cross-attention must agree on batch_first_flag."
            )

    @staticmethod
    def validate_transformer_forward_inputs(
        model: "Transformer",
        source_token_embeddings: "Tensor | None",
        target_token_embeddings: "Tensor | None",
    ) -> None:
        if model.encoder_model is not None and source_token_embeddings is None:
            raise ValueError(
                "Transformer with an encoder requires source_token_embeddings, "
                "received None."
            )
        if model.decoder_model is not None and target_token_embeddings is None:
            raise ValueError(
                "Transformer with a decoder requires target_token_embeddings, "
                "received None."
            )

    @staticmethod
    def _validate_last_dim(
        tensor: "Tensor | None",
        expected_dim: int,
        name: str,
    ) -> None:
        if tensor is None:
            raise ValueError(f"{name} is required, received None.")
        if tensor.size(-1) != expected_dim:
            raise ValueError(
                f"{name} last dimension must be {expected_dim}, received "
                f"{tensor.size(-1)}."
            )

    @classmethod
    def _validate_transformer_key_padding_mask_shape(
        cls,
        hidden: "Tensor",
        key_padding_mask: "Tensor | None",
        batch_first: bool | None,
    ) -> None:
        if key_padding_mask is None:
            return
        if hidden.dim() != 3:
            expected_shape = (hidden.size(0),)
        else:
            batch_first_flag = cls.__batch_first(hidden, batch_first)
            cls.validate_batch_layout(batch_first_flag)
            batch_axis = 0 if batch_first_flag else 1
            sequence_axis = 1 if batch_first_flag else 0
            expected_shape = (
                hidden.size(batch_axis),
                hidden.size(sequence_axis),
            )
        if tuple(key_padding_mask.shape) != expected_shape:
            raise RuntimeError(
                f"key_padding_mask must have shape {expected_shape}, got "
                f"{tuple(key_padding_mask.shape)}."
            )

    @staticmethod
    def validate_recurrent_layout(
        layout: TransformerLayout,
        source: "Tensor | None",
        target: "Tensor | None",
    ) -> None:
        context_axis = RecurrentSlotLayout.current_batch_first()
        for tokens, required_axis in (
            (source, layout.source_context_axis),
            (target, layout.target_context_axis),
        ):
            if (
                required_axis is not None
                and tokens is not None
                and tokens.ndim == 3
                and context_axis != required_axis
            ):
                raise ValueError(
                    "The recurrent layout must match batch_first_flag across connected Transformer layers."
                )

    @staticmethod
    def validate_expanded_memory_mask(mask: "Tensor", memory_length: int) -> None:
        if mask.ndim < 2 or mask.size(-1) != memory_length:
            raise ValueError(
                "encoder_attention_mask columns must match the expanded encoder "
                f"memory including generated tokens (expected {memory_length})."
            )

    @staticmethod
    def validate_expanded_encoder_padding_mask(
        padding: Tensor, hidden: Tensor, original_length: int
    ) -> None:
        if (
            padding.ndim != 2
            or padding.size(0) != hidden.size(0)
            or padding.size(1) not in (original_length, hidden.size(1))
        ):
            raise ValueError(
                "encoder_key_padding_mask must match the original or expanded encoder sequence."
            )
        if padding.dtype != torch.bool and not padding.is_floating_point():
            raise ValueError(
                "encoder_key_padding_mask must be Boolean or floating point."
            )
