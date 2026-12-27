from typing import TYPE_CHECKING

import torch
from torch import Tensor

if TYPE_CHECKING:
    from emperor.attention._base import AttentionSettings, MultiHeadAttentionAbstract
    from emperor.attention._config import MultiHeadAttentionConfig
    from emperor.attention._ops.reshaping import ReshaperBase
    from emperor.attention._runtime import (
        AttentionRuntimeLayout,
    )


class AttentionValidatorBase:
    @staticmethod
    def validate_finite_bias(mask: Tensor | None) -> None:
        if (
            mask is not None
            and not mask.is_meta
            and (mask.isnan() | mask.isposinf()).any()
        ):
            raise ValueError(
                "Attention bias must be finite or negative infinity for hard exclusions."
            )

    @staticmethod
    def validate_bias_conversion(mask: Tensor, dtype: torch.dtype) -> None:
        if mask.is_meta or torch.finfo(mask.dtype).max <= torch.finfo(dtype).max:
            return
        finite = mask.masked_fill(mask.isneginf(), 0)
        if (finite < torch.finfo(dtype).min).any():
            raise ValueError(
                "A finite attention bias cannot become a hard exclusion in the query dtype."
            )

    @staticmethod
    def validate_bias_sum(padding: Tensor, pair: Tensor) -> None:
        if padding.is_meta:
            return
        # The padding bias is constant across queries. Per-source extrema avoid
        # broadcasting a shared pair mask into another dense batch-by-head tensor.
        batch = padding.size(0) if pair.ndim == 3 and pair.size(0) > 1 else 1
        values = (
            pair.detach()
            .masked_fill(pair.isneginf(), 0)
            .reshape(batch, -1, pair.size(-1))
        )
        low, high = torch.aminmax(values, dim=1)
        bias = padding.detach().masked_fill(padding.isneginf(), 0)
        if ((low + bias).isinf() | (high + bias).isinf()).any():
            raise ValueError("Combined attention bias exceeds the query dtype range.")

    @staticmethod
    def validate_hard_padding(mask: Tensor | None) -> None:
        if mask is None or mask.dtype == torch.bool:
            return
        if not mask.is_floating_point() or (
            not mask.is_meta and not ((mask == 0) | mask.isneginf()).all()
        ):
            raise ValueError(
                "key_padding_mask must use Boolean exclusions or additive 0/-inf values."
            )

    @staticmethod
    def validate_attention_mask_preparation_runtime_layout(
        runtime_layout: "AttentionRuntimeLayout | None",
    ) -> None:
        if runtime_layout is None:
            raise RuntimeError(
                "Attention mask preparation requires resolved runtime layout."
            )

    @staticmethod
    def validate_output_layout_restoration_runtime_layout(
        runtime_layout: "AttentionRuntimeLayout | None",
    ) -> None:
        if runtime_layout is None:
            raise RuntimeError(
                "Output layout restoration requires resolved attention runtime layout."
            )

    @staticmethod
    def validate_standard_relative_position_query_shape(
        query: Tensor,
        num_heads: int,
    ) -> None:
        if query.dim() not in (3, 4):
            raise RuntimeError(
                f"relative-position query must be rank 3 or 4, got rank {query.dim()}."
            )
        if query.dim() == 4 and query.size(1) != num_heads:
            raise RuntimeError(
                "relative-position rank-4 query head dimension must equal "
                f"num_heads ({num_heads}), got {query.size(1)}."
            )

    @staticmethod
    def validate_attention_mask_merging_runtime_layout(
        runtime_layout: "AttentionRuntimeLayout | None",
    ) -> None:
        if runtime_layout is None:
            raise RuntimeError(
                "Attention mask merging requires resolved runtime layout."
            )

    @staticmethod
    def validate_relative_position_query_branch_count(
        branch_count: int,
        expected_branch_count: int,
    ) -> None:
        if branch_count != expected_branch_count:
            raise RuntimeError(
                "relative-position rank-3 query leading dimension must equal "
                "batch_size * num_heads "
                f"({expected_branch_count}), got {branch_count}."
            )

    @classmethod
    def validate_head_divisibility(
        cls,
        model: "AttentionSettings | MultiHeadAttentionConfig",
    ) -> None:
        embedding_dim, num_heads = model.embedding_dim, model.num_heads
        if embedding_dim is None or num_heads is None or num_heads <= 0:
            raise ValueError(
                "Head geometry requires embedding_dim and positive num_heads"
            )
        if embedding_dim % num_heads != 0:
            raise ValueError(
                f"embedding_dim ({model.embedding_dim}) must be perfectly divisible "
                f"by num_heads ({model.num_heads})."
            )
        if (
            model.query_key_projection_dim
            and model.query_key_projection_dim % num_heads != 0
        ):
            raise ValueError(
                f"query_key_projection_dim ({model.query_key_projection_dim}) must be "
                f"perfectly divisible by num_heads ({model.num_heads})."
            )
        if model.value_projection_dim and model.value_projection_dim % num_heads != 0:
            raise ValueError(
                f"value_projection_dim ({model.value_projection_dim}) must be "
                f"perfectly divisible by num_heads ({model.num_heads})."
            )

    @staticmethod
    def validate_input_shapes(
        query: Tensor,
        key: Tensor,
        value: Tensor,
        key_padding_mask: Tensor | None = None,
        attention_mask: Tensor | None = None,
    ) -> None:
        if query.dim() not in (2, 3):
            raise RuntimeError(
                f"Query should be an unbatched 2D or batched 3D tensor but received "
                f"a {query.dim()}-D tensor."
            )
        batched = query.dim() == 3
        expected_dims = 3 if batched else 2
        if key.dim() != expected_dims or value.dim() != expected_dims:
            raise RuntimeError(
                f"For a {'batched (3-D)' if batched else 'unbatched (2-D)'} query, "
                f"expected key and value to be {expected_dims}-D but found "
                f"{key.dim()}-D and {value.dim()}-D tensors respectively."
            )
        if key_padding_mask is not None:
            expected_mask_dim = 2 if batched else 1
            if key_padding_mask.dim() != expected_mask_dim:
                raise RuntimeError(
                    f"For a {'batched (3-D)' if batched else 'unbatched (2-D)'} query, "
                    "expected key_padding_mask to be None or "
                    f"{expected_mask_dim}-D but "
                    f"found a {key_padding_mask.dim()}-D tensor instead."
                )
        if attention_mask is not None and attention_mask.dim() not in (2, 3):
            raise RuntimeError(
                f"Expected attention_mask to be None, 2-D, or 3-D but found a "
                f"{attention_mask.dim()}-D tensor instead."
            )

    @staticmethod
    def validate_key_value_projection_shapes(key: Tensor, value: Tensor) -> None:
        if key.shape[:-1] != value.shape[:-1]:
            raise RuntimeError(
                f"key shape {tuple(key.shape)} does not match value shape "
                f"{tuple(value.shape)} on the sequence and batch dimensions."
            )

    @staticmethod
    def validate_attention_ready_projection_branch_count(
        branch_count: int,
        expected_branch_count: int,
    ) -> None:
        if branch_count != expected_branch_count:
            raise RuntimeError(
                "Attention-ready key/value projections must have a leading "
                "dimension equal to batch_size * num_heads "
                f"({expected_branch_count}), got {branch_count}."
            )

    @classmethod
    def validate_static_projection_shapes(
        cls,
        model: "MultiHeadAttentionAbstract | ReshaperBase",
        static_keys: Tensor | None = None,
        static_values: Tensor | None = None,
        runtime_layout: "AttentionRuntimeLayout | None" = None,
    ) -> None:
        cls._validate_static_projection_shape(
            model, static_keys, "static_keys", runtime_layout
        )
        cls._validate_static_projection_shape(
            model, static_values, "static_values", runtime_layout
        )

    @staticmethod
    def _validate_static_projection_shape(
        model: "MultiHeadAttentionAbstract | ReshaperBase",
        static_tensor: Tensor | None,
        tensor_name: str,
        runtime_layout: "AttentionRuntimeLayout | None" = None,
    ) -> None:
        if static_tensor is None:
            return
        if static_tensor.dim() != 3:
            raise RuntimeError(
                f"{tensor_name} must be rank 3 with shape "
                "[batch * heads, source, head_width], got "
                f"rank {static_tensor.dim()}."
            )
        batch_size = (
            runtime_layout.batch_size
            if runtime_layout is not None
            else model.batch_size
        )
        expected_first_dim = batch_size * model.num_heads
        if static_tensor.size(0) != expected_first_dim:
            raise RuntimeError(
                f"expecting {tensor_name}.size(0) of {expected_first_dim}, but got "
                f"{static_tensor.size(0)}."
            )
        projection_dim = (
            model.value_projection_dim
            if tensor_name == "static_values"
            else model.query_key_projection_dim
        )
        expected_head_dim = (projection_dim or model.embedding_dim) // model.num_heads
        if static_tensor.size(2) != expected_head_dim:
            raise RuntimeError(
                f"expecting {tensor_name}.size(2) of {expected_head_dim}, but got "
                f"{static_tensor.size(2)}."
            )

    @classmethod
    def validate_mask_shapes(
        cls,
        key_padding_mask: Tensor | None,
        attention_mask: Tensor | None,
        *,
        expected_key_padding_shape: tuple[int, int],
        expected_attention_sequence_shape: tuple[int, int],
        standard_branch_count: int,
    ) -> None:
        cls.validate_key_padding_mask_shape(
            key_padding_mask,
            expected_key_padding_shape,
        )
        if attention_mask is None:
            return
        cls.validate_attention_mask_rank(attention_mask)
        cls.validate_attention_mask_sequence_shape(
            attention_mask,
            expected_attention_sequence_shape,
        )
        cls.validate_attention_mask_leading_dimension(
            attention_mask,
            standard_branch_count,
        )

    @classmethod
    def validate_query_padding_mask(
        cls, mask: object, layout: "AttentionRuntimeLayout"
    ) -> None:
        if not isinstance(mask, Tensor) or not (
            mask.dtype == torch.bool or mask.is_floating_point()
        ):
            raise TypeError("query_padding_mask must be a Boolean or floating tensor.")
        expected = (
            (layout.batch_size, layout.target_sequence_length)
            if layout.input_was_batched
            else (layout.target_sequence_length,)
        )
        if mask.shape != expected:
            raise ValueError(
                f"query_padding_mask must have shape {expected}, got {tuple(mask.shape)}."
            )
        if mask.is_floating_point():
            cls.validate_finite_bias(mask)

    @staticmethod
    def validate_key_padding_mask_shape(
        key_padding_mask: Tensor | None,
        expected_shape: tuple[int, int],
    ) -> None:
        if key_padding_mask is None:
            return
        if tuple(key_padding_mask.shape) != expected_shape:
            raise RuntimeError(
                f"key_padding_mask must have shape {expected_shape}, got "
                f"{tuple(key_padding_mask.shape)}."
            )

    @staticmethod
    def validate_attention_mask_rank(
        attention_mask: Tensor,
    ) -> None:
        if attention_mask.dim() in (2, 3):
            return
        raise RuntimeError(
            f"attention_mask must be 2-D or 3-D, got {attention_mask.dim()}-D."
        )

    @staticmethod
    def validate_attention_mask_sequence_shape(
        attention_mask: Tensor,
        expected_shape: tuple[int, int],
    ) -> None:
        if tuple(attention_mask.shape[-2:]) != expected_shape:
            raise RuntimeError(
                "attention_mask must have target/source dimensions "
                f"{expected_shape}, got {tuple(attention_mask.shape[-2:])}."
            )

    @staticmethod
    def validate_attention_mask_leading_dimension(
        attention_mask: Tensor,
        standard_branch_count: int,
    ) -> None:
        if attention_mask.dim() != 3:
            return
        leading_dimension = attention_mask.size(0)
        allowed_dimensions = (1, standard_branch_count)
        if leading_dimension in allowed_dimensions:
            return
        raise RuntimeError(
            "3-D attention_mask leading dimension must be 1 or "
            f"batch_size * num_heads ({standard_branch_count}), got "
            f"{leading_dimension}."
        )

    @staticmethod
    def validate_mask_is_float_or_bool(mask: Tensor, mask_name: str) -> None:
        is_float = torch.is_floating_point(mask)
        is_bool = mask.dtype == torch.bool
        if not is_float and not is_bool:
            raise RuntimeError(
                f"Only bool and floating types of {mask_name} are supported."
            )

    @staticmethod
    def validate_mask_dtype_matches(
        mask: Tensor,
        mask_name: str,
        other_type: torch.dtype | None,
        other_name: str,
        check_other: bool = True,
    ) -> None:
        if check_other and other_type is not None and mask.dtype != other_type:
            raise RuntimeError(
                f"Support for mismatched {mask_name} and {other_name} is deprecated. "
                "Use the same type for both instead."
            )

    @staticmethod
    def validate_attention_mask_for_required_causal_mask(
        attention_mask: Tensor | None,
        causal_attention_mask_flag: bool,
    ) -> None:
        if causal_attention_mask_flag and attention_mask is None:
            raise RuntimeError(
                "Causal attention requires a prepared attention_mask. The attention "
                "masking module generates this mask from the runtime query and key "
                "lengths before validation."
            )

    @staticmethod
    def validate_batch_layout(layout: bool | None) -> None:
        if layout is None:
            raise ValueError(
                "Batched attention requires batch_first_flag or an explicit "
                "enclosing recurrent layout."
            )

    @classmethod
    def validate_runtime_mask_shapes(
        cls,
        key_padding_mask: Tensor | None,
        attention_mask: Tensor | None,
        runtime_layout: "AttentionRuntimeLayout",
        num_heads: int,
    ) -> None:
        batch_size = runtime_layout.batch_size
        target_length = runtime_layout.target_sequence_length
        source_length = runtime_layout.source_sequence_length
        standard_branch_count = runtime_layout.branch_count(num_heads)
        expected_key_padding_shape = (batch_size, source_length)
        expected_attention_sequence_shape = (target_length, source_length)
        cls.validate_mask_shapes(
            key_padding_mask,
            attention_mask,
            expected_key_padding_shape=expected_key_padding_shape,
            expected_attention_sequence_shape=expected_attention_sequence_shape,
            standard_branch_count=standard_branch_count,
        )
