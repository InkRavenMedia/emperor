from dataclasses import replace
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor, nn

from emperor._validation import ConfigurationVisit
from emperor.attention._memory.masking import GroupedMemoryMask
from emperor.attention._memory.model import AttentionSourceMemory
from emperor.attention._ops.projection_mask import ProjectionMask
from emperor.attention._runtime import (
    AttentionProjectionState,
    MultiHeadAttentionInputs,
)
from emperor.attention._validation import MultiHeadAttentionValidator
from emperor.layers import Layer, LayerState
from emperor.linears import LinearAbstract
from emperor.nn import Module, TokenAxisModel
from emperor.supervision import SupervisionContext

if TYPE_CHECKING:
    from emperor.attention._config import (
        MultiHeadAttentionConfig,
        ProjectionModelConfig,
        ProjectionTemplates,
    )


class ProjectionPlan:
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
        self.statistic_roles = set(self.widths)

    @staticmethod
    def uses_fp16(tokens: Tensor) -> bool:
        device = tokens.device.type
        return tokens.dtype == torch.float16 or (
            tokens.dtype != torch.float64
            and not tokens.is_meta
            and torch.is_autocast_enabled(device)
            and torch.get_autocast_dtype(device) == torch.float16
        )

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
    query_supplies_source = False
    token_queries = True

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
        scope = SupervisionContext.current()
        if scope is None or tensor.ndim != 2:
            return self.projections.project(model, tensor, state, input_mask)
        # Both the QKV input and the merged head output flatten time first.
        length = tensor.size(0) // max(1, scope.rows.numel())
        active = state.active_rows.get(model) if state.active_rows else None
        with scope.projection(
            length, batch_first=False, selected=active[0] if active else None
        ):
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

    def compute_qkv_projections(
        self,
        attention_inputs: MultiHeadAttentionInputs,
        *,
        memory_masks: MultiHeadAttentionInputs | None = None,
    ) -> MultiHeadAttentionInputs:
        if self.source_memory is not None and memory_masks is None:
            self.VALIDATOR.MEMORY_VALIDATOR.validate_inputs(attention_inputs)
        shared = self.VALIDATOR.uses_query_padding(attention_inputs)
        inputs = attention_inputs
        masks = None
        if (
            inputs.key_padding_mask is not None
            or inputs.query_padding_mask is not None
            or inputs.attention_mask is not None
        ):
            masks = ProjectionMask(
                inputs,
                shared_queries=shared,
                statistic_roles=self.projections.statistic_roles,
                extra_slots=bool(
                    self.cfg.zero_attention_flag or self.cfg.add_key_value_bias_flag
                ),
                narrow=self.projections.uses_fp16(inputs.query),
            )
            state = self.projections.state(
                self, masks.source_padding, query_padding=masks.query_padding
            )
            inputs = masks.before(
                inputs, query_supplies_source=self.query_supplies_source
            )
        else:
            state = AttentionProjectionState()
        state.shared_queries = shared
        inputs = replace(
            inputs,
            projection_state=state,
            attention_mask=inputs.attention_mask
            if memory_masks is None
            else memory_masks.attention_mask,
        )
        projections = self._compute_qkv_projections(inputs)
        if masks is not None:
            projections = masks.after(projections, token_queries=self.token_queries)
        if self.source_memory is None:
            return projections
        generator_padding = inputs.key_padding_mask
        if memory_masks is not None:
            generator_padding = GroupedMemoryMask.generator_padding(
                memory_masks, self.source_memory.context.chunk_size
            )
            projections = replace(
                projections, key_padding_mask=memory_masks.key_padding_mask
            )
        memory_projection = self._compute_memory_projection(
            self.source_memory,
            inputs.key,
            generator_padding,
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
