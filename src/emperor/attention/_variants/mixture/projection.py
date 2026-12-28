from contextlib import nullcontext
from dataclasses import replace
from typing import TYPE_CHECKING, cast

from torch import Tensor, nn

from emperor._validation import ConfigurationVisit
from emperor.attention._config import SparseTopKAttentionConfig
from emperor.attention._ops.projection import ProjectorBase
from emperor.attention._runtime import (
    AttentionProjectionState,
    MultiHeadAttentionInputs,
    SparseAttentionRouting,
)
from emperor.attention._variants.mixture.validation import SparseTopKAttentionValidator
from emperor.experts import (
    SparseTopKMixtureOfExpertsConfig,
)
from emperor.supervision import SupervisionContext

if TYPE_CHECKING:
    from emperor.attention._memory.model import AttentionSourceMemory


class SparseTopKAttentionProjector(ProjectorBase):
    VALIDATOR = SparseTopKAttentionValidator

    def __init__(self, cfg: SparseTopKAttentionConfig) -> None:
        self.experts_config = cast(SparseTopKMixtureOfExpertsConfig, cfg.experts_config)
        super().__init__(cfg)
        self.use_kv_expert_models_flag = cfg.kv_has_expert_axis
        self.query_supplies_source = self.use_kv_expert_models_flag
        self.top_k = cfg.expert_branch_count
        self.query_model = self.__create_expert_projection(
            self.query_key_projection_dim
        )
        self.key_model = self.__create_kv_model("key", self.query_key_projection_dim)
        self.value_model = self.__create_kv_model("value", self.value_projection_dim)
        sampler_config = self.experts_config.resolve_sampler_config()
        self.sampler = sampler_config.build_with_router_input_dim(self.embedding_dim)
        self.couples_rows = self.VALIDATOR.couples_projection_rows(self.experts_config)
        self.compact_padding = self.projections.has_source_penalty
        self.__track_statistics(sampler_config, ("query",))
        expert_roles = (
            ("query", "key", "value") if self.use_kv_expert_models_flag else ("query",)
        )
        self.__track_statistics(self.experts_config.expert_model_config, expert_roles)

    def __track_statistics(self, template: object, roles: tuple[str, ...]) -> None:
        for visit in ConfigurationVisit.walk(template, "experts_config"):
            self.couples_rows |= self.VALIDATOR.couples_projection_rows(visit.config)
            if self.VALIDATOR.needs_active_queries(visit.config):
                self.compact_padding = True
                self.projections.statistic_roles.update(roles)

    def __create_expert_projection(self, output_dim: int) -> nn.Module:
        projection = replace(
            SparseTopKAttentionConfig.projection_experts_config(self.experts_config),
            input_dim=self.embedding_dim,
            output_dim=output_dim,
        )
        return projection.build()

    def __create_kv_model(self, role: str, output_dim: int) -> nn.Module:
        if self.use_kv_expert_models_flag:
            return self.__create_expert_projection(output_dim)
        return self._create_role_model(role)

    def _build_output_model(self) -> nn.Module:
        reduction = replace(
            SparseTopKAttentionConfig.reduction_experts_config(self.experts_config),
            input_dim=self.value_projection_dim,
            output_dim=self.embedding_dim,
        )
        return reduction.build()

    def _compute_memory_projection(
        self,
        source_memory: "AttentionSourceMemory",
        source: Tensor,
        key_padding_mask: Tensor | None,
        state: AttentionProjectionState,
    ) -> Tensor:
        memory = super()._compute_memory_projection(
            source_memory, source, key_padding_mask, state
        )
        if self.use_kv_expert_models_flag:
            return memory.unsqueeze(2).expand(-1, -1, self.top_k, -1)
        return memory

    def _compute_qkv_projections(
        self,
        attention_inputs: MultiHeadAttentionInputs,
    ) -> MultiHeadAttentionInputs:
        state = attention_inputs.projection_state
        query = attention_inputs.query
        token_count = query.size(0) * query.size(1)
        query_rows = query.reshape(token_count, self.embedding_dim)
        active = self.__active_query_rows(attention_inputs)
        if active is not None:
            query_rows = query_rows.index_select(0, active)
        scope = SupervisionContext.current()
        if scope is None:
            routing = self.__route_queries(query_rows, state, active)
        else:
            with scope.projection(query.size(0), batch_first=False, selected=active):
                routing = self.__route_queries(query_rows, state, active)
        state.routing = routing
        projected = self.__project_expert_rows(
            query_rows,
            self.query_model,
            routing,
            state,
            self.query_key_projection_dim,
            query.size(0),
        )
        projected = routing.restore_rows(projected, token_count)
        query = projected.view(
            *query.shape[:2], self.top_k, self.query_key_projection_dim
        )
        compact_key = compact_value = None
        if active is not None and state.shared_queries:
            compact_key = attention_inputs.key.reshape(
                -1, self.embedding_dim
            ).index_select(0, active)
            compact_value = (
                compact_key
                if attention_inputs.key is attention_inputs.value
                else attention_inputs.value.reshape(
                    -1, self.embedding_dim
                ).index_select(0, active)
            )
        key = self.__compute_kv_projection(
            attention_inputs.key,
            self.key_model,
            routing,
            state,
            self.query_key_projection_dim,
            compact_key,
        )
        value = self.__compute_kv_projection(
            attention_inputs.value,
            self.value_model,
            routing,
            state,
            self.value_projection_dim,
            compact_value,
        )
        return replace(attention_inputs, query=query, key=key, value=value)

    def __active_query_rows(self, inputs: MultiHeadAttentionInputs) -> Tensor | None:
        if not self.compact_padding:
            return None
        excluded = inputs.query_padding_mask
        if excluded is None:
            if (
                inputs.key_padding_mask is None
                or not inputs.projection_state.shared_queries
            ):
                return None
            if inputs.projection_state.active_rows:
                return next(iter(inputs.projection_state.active_rows.values()))[0]
            excluded = inputs.key_padding_mask.isneginf()
        valid = ~excluded
        active = valid.transpose(0, 1).reshape(-1).nonzero().flatten()
        return None if active.numel() == valid.numel() else active

    def __route_queries(
        self, query_rows: Tensor, state: AttentionProjectionState, active: Tensor | None
    ) -> SparseAttentionRouting:
        if active is not None and not active.numel():
            zero = self.projections.empty_loss(self, query_rows)
            state.add_loss(zero)
            shape = (0, self.top_k)
            return SparseAttentionRouting(
                zero.expand(shape), active.new_empty(shape), None, active
            )
        probabilities, indices, skip_mask, loss = (
            self.sampler.sample_probabilities_and_indices(query_rows, None)
        )
        self.VALIDATOR.validate_route_indices(indices)
        indices = cast(Tensor, indices)
        state.add_loss(loss)
        return SparseAttentionRouting(
            probabilities.view(-1, self.top_k),
            indices.view(-1, self.top_k),
            skip_mask,
            active,
        )

    def __compute_kv_projection(
        self,
        features: Tensor,
        model: nn.Module,
        routing: SparseAttentionRouting,
        state: AttentionProjectionState,
        width: int,
        compact_source: Tensor | None,
    ) -> Tensor:
        if compact_source is None and not self.use_kv_expert_models_flag:
            return self._compute_projection(features, model, state)
        rows = (
            features.reshape(-1, self.embedding_dim)
            if compact_source is None
            else compact_source
        )
        if self.use_kv_expert_models_flag:
            projection = self.__project_expert_rows(
                rows, model, routing, state, width, features.size(0)
            )
        elif rows.size(0):
            if state.active_rows:
                state.active_rows.pop(model, None)
            scope = SupervisionContext.current()
            with (
                scope.projection(
                    features.size(0), batch_first=False, selected=routing.active_rows
                )
                if scope is not None
                else nullcontext()
            ):
                # These rows are already compact. Re-inferring length from
                # their count would discard the original position map.
                projection = self.projections.project(model, rows, state, None)
        else:
            if state.active_rows and model in state.active_rows:
                state.add_loss(self.projections.empty_loss(model, rows))
            projection = rows.new_empty((0, width))
        restored = routing.restore_rows(projection, features.size(0) * features.size(1))
        return restored.view(*features.shape[:2], *projection.shape[1:])

    def __project_expert_rows(
        self,
        rows: Tensor,
        model: nn.Module,
        routing: SparseAttentionRouting,
        state: AttentionProjectionState,
        width: int,
        length: int,
    ) -> Tensor:
        if not rows.size(0):
            return rows.new_empty((0, self.top_k, width))
        scope = SupervisionContext.current()
        with (
            scope.projection(length, batch_first=False, selected=routing.active_rows)
            if scope is not None
            else nullcontext()
        ):
            projection, routing.skip_mask, loss = model(
                rows, routing.probabilities, routing.indices, routing.skip_mask
            )
        state.add_loss(loss)
        return projection.view(rows.size(0), self.top_k, width)

    def compute_output_projection(
        self,
        weighted_values: Tensor,
        state: AttentionProjectionState,
    ) -> Tensor:
        routing = state.routing
        self.VALIDATOR.validate_query_assignments(routing)
        routing = cast(SparseAttentionRouting, routing)
        rows = weighted_values.reshape(-1, self.top_k, self.value_projection_dim)
        token_count = rows.size(0)
        if routing.active_rows is not None:
            rows = rows.index_select(0, routing.active_rows)
            if not rows.size(0):
                return (
                    routing.probabilities.sum()
                    .expand(token_count, self.embedding_dim)
                    .clone()
                )
        assignment_rows = rows.reshape(-1, self.value_projection_dim)
        scope = SupervisionContext.current()
        with (
            scope.projection(
                token_count // max(1, scope.rows.numel()),
                batch_first=False,
                selected=routing.active_rows,
            )
            if scope is not None
            else nullcontext()
        ):
            output, _, loss = self.output_model(
                assignment_rows,
                routing.probabilities,
                routing.indices,
                routing.skip_mask,
                preassigned=True,
            )
        state.add_loss(loss)
        return routing.restore_rows(output, token_count)
