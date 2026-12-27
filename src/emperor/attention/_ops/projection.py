from dataclasses import replace
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor, nn

from emperor._validation import ConfigurationVisit
from emperor.attention._memory.model import AttentionSourceMemory
from emperor.attention._runtime import (
    AttentionProjectionState,
    MultiHeadAttentionInputs,
)
from emperor.attention._validation import MultiHeadAttentionValidator
from emperor.layers import Layer, LayerState, RecurrentCompositionConfig
from emperor.linears import LinearAbstract
from emperor.nn import Module, TokenAxisModel

if TYPE_CHECKING:
    from emperor.attention._config import (
        MultiHeadAttentionConfig,
        ProjectionModelConfig,
        ProjectionTemplates,
    )


class ProjectionPlan:
    """Compile role geometry and route only valid rows for child loss statistics."""

    VALIDATOR = MultiHeadAttentionValidator

    def __init__(self, cfg: "ProjectionTemplates") -> None:
        self.widths: dict[str, int] = {}
        for role, (_, width) in cfg.projection_shapes().items():
            template = cfg.projection_template(role)
            if any(
                self.VALIDATOR.needs_active_queries(visit.config)
                for visit in ConfigurationVisit.walk(
                    template, cfg.projection_field(role)
                )
            ):
                self.widths[role] = width

    @property
    def has_source_penalty(self) -> bool:
        return not self.widths.keys().isdisjoint(("key", "value", "key_value", "qkv"))

    def state(
        self,
        owner: nn.Module,
        source_padding: Tensor | None,
        *,
        query_padding: Tensor | None,
    ) -> AttentionProjectionState:
        if not self.widths or (source_padding is None and query_padding is None):
            return AttentionProjectionState()
        # Shared inputs use one selection. Rectangular attention has two
        # independent row spaces, even if the padded lengths happen to match.
        roles: dict[Tensor, list[str]] = {}
        for role in self.widths:
            mask = (
                source_padding
                if role in ("key", "value", "key_value")
                else query_padding
            )
            if mask is not None:
                roles.setdefault(mask, []).append(role)
        rows: dict[nn.Module, tuple[Tensor, int]] = {}
        for mask, names in roles.items():
            selected = (~mask).reshape(-1).nonzero().flatten()
            if selected.numel() != mask.numel():
                for role in names:
                    rows[getattr(owner, f"{role}_model")] = selected, self.widths[role]
        return AttentionProjectionState(active_rows=rows or None)

    @staticmethod
    def empty_loss(model: nn.Module, empty_rows: Tensor) -> Tensor:
        # Keep standalone backward valid even if the caller's input needs no gradient.
        from emperor.sampler import SamplerModel

        for child in model.modules():
            if isinstance(child, SamplerModel):
                child.reset_runtime_observation()
        zero = empty_rows.sum()
        for parameter in model.parameters():
            if parameter.requires_grad and parameter.numel():
                return zero + parameter.reshape(-1)[0].to(zero.dtype) * 0
        return zero

    @staticmethod
    def build_projection(
        template: "ProjectionModelConfig", input_dim: int, output_dim: int
    ) -> Module:
        from emperor.experts import MixtureOfExpertsModelConfig

        if isinstance(template, MixtureOfExpertsModelConfig):
            return TokenAxisModel(input_dim, output_dim).prepare(template).build()
        if isinstance(template, RecurrentCompositionConfig):
            # Match validation. A fresh variant used as a partial override
            # would also replace the caller's rates and initialization.
            return replace(template, input_dim=input_dim, output_dim=output_dim).build()
        overrides = type(template)(input_dim=input_dim, output_dim=output_dim)
        return template.build(overrides)

    @classmethod
    def project(
        cls,
        model: nn.Module,
        tensor: Tensor,
        state: AttentionProjectionState,
        input_mask: Tensor | None = None,
    ) -> Tensor:
        selected = state.active_rows.get(model) if state.active_rows else None
        row_count = tensor.size(0)
        if selected is not None:
            indices, width = selected
            tensor = tensor.index_select(0, indices)
            if not indices.numel():
                zero = cls.empty_loss(model, tensor)
                state.add_loss(zero)
                return zero.expand(row_count, width)
            input_mask = None
        if isinstance(model, LinearAbstract):
            projection = LayerState.run_tensor_module(model, tensor)
        else:
            projection = Layer.run_model_from_hidden(
                cast(Module, model), tensor, input_mask=input_mask
            )
        state.add_loss(projection.loss)
        if selected is None:
            return projection.hidden
        hidden = projection.hidden
        return hidden.new_zeros((row_count, hidden.size(-1))).index_copy_(
            0, selected[0], hidden
        )


class ProjectorBase(Module):
    VALIDATOR = MultiHeadAttentionValidator

    def __init__(self, cfg: "MultiHeadAttentionConfig") -> None:
        super().__init__()
        self.cfg = cfg
        self.embedding_dim = cast(int, cfg.embedding_dim)
        self.query_key_projection_dim = (
            cfg.query_key_projection_dim or self.embedding_dim
        )
        self.value_projection_dim = cfg.value_projection_dim or self.embedding_dim
        self.projection_model_config = cfg.projection_model_config

        self.projections = ProjectionPlan(cfg)
        self.output_model = self._build_output_model()
        self.source_memory = self.__maybe_initialize_source_memory()

    def __maybe_initialize_source_memory(self) -> AttentionSourceMemory | None:
        if not self.cfg.source_memory_flag:
            return None
        return cast(
            AttentionSourceMemory,
            self._build_from_config(
                self.cfg.source_memory_config, embedding_dim=self.embedding_dim
            ),
        )

    def _build_output_model(self) -> nn.Module:
        return self._create_role_model("output")

    def _create_role_model(self, role: str) -> nn.Module:
        input_dim, output_dim = self.cfg.projection_shapes()[role]
        template = self.cfg.projection_template(role)
        self.VALIDATOR.validate_projection_template(template)
        assert template is not None
        return self.projections.build_projection(template, input_dim, output_dim)

    def _compute_memory_projection(
        self,
        source_memory: AttentionSourceMemory,
        source: Tensor,
        key_padding_mask: Tensor | None,
        state: AttentionProjectionState,
    ) -> Tensor:
        active_rows = None
        if key_padding_mask is not None:
            active_rows = (~key_padding_mask.isneginf()).transpose(0, 1).reshape(-1, 1)
        memory, _, loss = source_memory(source, skip_mask=active_rows)
        state.add_loss(loss)
        return memory.reshape(-1, source.size(1), memory.size(-1))

    def _compute_projection(
        self,
        tensor: Tensor,
        model: nn.Module,
        state: AttentionProjectionState,
        input_mask: Tensor | None = None,
    ) -> Tensor:
        sequence_length, batch_size, embedding_dim = tensor.shape
        rows = tensor.contiguous().view(-1, embedding_dim)
        projection = self._forward_accumulating_loss(model, rows, state, input_mask)
        return projection.view(sequence_length, batch_size, -1)

    def _forward_accumulating_loss(
        self,
        model: nn.Module,
        tensor: Tensor,
        state: AttentionProjectionState,
        input_mask: Tensor | None = None,
    ) -> Tensor:
        return self.projections.project(model, tensor, state, input_mask)

    def compute_output_projection(
        self,
        weighted_values: Tensor,
        state: AttentionProjectionState,
    ) -> Tensor:
        if weighted_values.dim() == 3:
            return self._compute_projection(weighted_values, self.output_model, state)
        return self._forward_accumulating_loss(
            self.output_model, weighted_values, state
        )

    @staticmethod
    def _sanitize_excluded_sources(
        inputs: MultiHeadAttentionInputs, excluded: Tensor
    ) -> MultiHeadAttentionInputs:
        # A query may still read other keys even when its own key is hidden.
        # Preserve its finite content except at magnitudes unsafe for a dot product.
        mask = excluded.unsqueeze(-1)
        query = inputs.query
        key = ProjectorBase.__clean_source(inputs.key, mask, query is inputs.key)
        value = (
            key
            if inputs.key is inputs.value
            else ProjectorBase.__clean_source(inputs.value, mask, query is inputs.value)
        )
        if query is inputs.key:
            query = key
        elif query is inputs.value:
            query = value
        return replace(inputs, query=query, key=key, value=value)

    @staticmethod
    def __clean_source(tensor: Tensor, mask: Tensor, shared: bool) -> Tensor:
        if shared:
            limit = (torch.finfo(tensor.dtype).max / tensor.size(-1)) ** 0.5
            mask = mask & ~(tensor.abs() <= limit)
        return tensor.masked_fill(mask, 0)

    @staticmethod
    def __excluded_columns(
        inputs: MultiHeadAttentionInputs, padding: Tensor | None
    ) -> Tensor | None:
        pair = inputs.attention_mask
        if pair is None:
            return padding
        # Reduce queries first, then heads (and expert branches). A partially
        # visible source can still be needed by another query or another head.
        batch = inputs.query.size(1)
        columns = pair.detach().amax(dim=-2)
        if columns.ndim == 1 or columns.size(0) == 1:
            columns = columns.expand(batch, -1)
        else:
            columns = columns.reshape(batch, -1, pair.size(-1)).amax(dim=1)
        hidden = columns.isneginf().transpose(0, 1)
        return hidden if padding is None else hidden | padding

    @staticmethod
    def __clean_static_sources(
        inputs: MultiHeadAttentionInputs, excluded: Tensor
    ) -> MultiHeadAttentionInputs:
        key, value = inputs.static_key, inputs.static_value
        selected = key if key is not None else value
        assert selected is not None
        heads = selected.size(0) // excluded.size(1)
        mask = excluded.transpose(0, 1).repeat_interleave(heads, dim=0).unsqueeze(-1)
        return replace(
            inputs,
            static_key=None if key is None else key.masked_fill(mask, 0),
            static_value=None if value is None else value.masked_fill(mask, 0),
        )

    @staticmethod
    def _exclude_projected_sources(
        inputs: MultiHeadAttentionInputs, excluded: Tensor, *, shared_queries: bool
    ) -> MultiHeadAttentionInputs:
        # Valid finite inputs can overflow during a low-precision projection.
        # Hard-excluded K and V must never reach dot products or summary updates.
        key_mask = excluded.view(*excluded.shape, *([1] * (inputs.key.ndim - 2)))
        query = inputs.query
        if shared_queries and query.shape[:2] == excluded.shape:
            query_mask = excluded.view(*excluded.shape, *([1] * (query.ndim - 2)))
            query = query.masked_fill(query_mask & ~query.isfinite(), 0)
        return replace(
            inputs,
            query=query,
            key=inputs.key.masked_fill(key_mask, 0),
            value=inputs.value.masked_fill(key_mask, 0),
        )

    def compute_qkv_projections(
        self,
        attention_inputs: MultiHeadAttentionInputs,
    ) -> MultiHeadAttentionInputs:
        if self.source_memory is not None:
            self.VALIDATOR.MEMORY_VALIDATOR.validate_inputs(attention_inputs)
        padding = attention_inputs.key_padding_mask
        padded = None if padding is None else padding.isneginf().transpose(0, 1)
        # Memory may still consume a token hidden by the direct pair mask.
        excluded = (
            padded
            if self.source_memory is not None
            else self.__excluded_columns(attention_inputs, padded)
        )
        shared_queries = self.VALIDATOR.uses_query_padding(attention_inputs)
        if excluded is not None:
            if (
                attention_inputs.static_key is not None
                or attention_inputs.static_value is not None
            ):
                attention_inputs = self.__clean_static_sources(
                    attention_inputs, excluded
                )
                if (
                    attention_inputs.static_key is not None
                    and attention_inputs.static_value is not None
                ):
                    # Static context may have a different length to the placeholder inputs.
                    excluded = None
            if excluded is not None:
                attention_inputs = self._sanitize_excluded_sources(
                    attention_inputs, excluded
                )
        query_padding = padded if shared_queries else None
        if attention_inputs.query_padding_mask is not None:
            query_padding = attention_inputs.query_padding_mask.transpose(0, 1)
            # Padded queries can still participate in the residual stream.
            # Preserve ordinary finite values when a role has no routing loss.
            query = self.__clean_source(
                attention_inputs.query, query_padding[..., None], True
            )
            attention_inputs = replace(attention_inputs, query=query)
        state = self.projections.state(self, padded, query_padding=query_padding)
        inputs = replace(attention_inputs, projection_state=state)
        projections = self._compute_qkv_projections(inputs)
        if attention_inputs.query_padding_mask is not None:
            assert query_padding is not None
            query = projections.query
            mask = query_padding.view(*query_padding.shape, *([1] * (query.ndim - 2)))
            projections = replace(
                projections, query=self.__clean_source(query, mask, True)
            )
        if excluded is not None:
            projections = self._exclude_projected_sources(
                projections, excluded, shared_queries=shared_queries
            )
        if self.source_memory is None:
            return projections
        memory_projection = self._compute_memory_projection(
            self.source_memory,
            inputs.key,
            inputs.key_padding_mask,
            projections.projection_state,
        )
        return self.source_memory.append_to_projections(
            projections, memory_projection, source_length=inputs.key.size(0)
        )

    def _compute_qkv_projections(
        self,
        attention_inputs: MultiHeadAttentionInputs,
    ) -> MultiHeadAttentionInputs:
        raise NotImplementedError(
            "compute_qkv_projections must be implemented by subclass."
        )


class SeparateQKVProjector(ProjectorBase):
    def __init__(self, cfg: "MultiHeadAttentionConfig") -> None:
        super().__init__(cfg)
        self.query_model = self._create_role_model("query")
        self.key_model = self._create_role_model("key")
        self.value_model = self._create_role_model("value")

    def _compute_qkv_projections(
        self,
        attention_inputs: "MultiHeadAttentionInputs",
    ) -> "MultiHeadAttentionInputs":
        state = attention_inputs.projection_state
        query = self._compute_projection(
            attention_inputs.query, self.query_model, state
        )
        key = self._compute_projection(attention_inputs.key, self.key_model, state)
        value = self._compute_projection(
            attention_inputs.value, self.value_model, state
        )
        return replace(attention_inputs, query=query, key=key, value=value)
