"""Sparse attention projects selected query branches and reduces them once."""

from dataclasses import replace
from typing import TYPE_CHECKING, cast

from torch import Tensor, nn

from emperor.attention._ops.projection import ProjectorBase
from emperor.attention._runtime import (
    AttentionProjectionState,
    MultiHeadAttentionInputs,
    SparseAttentionRouting,
)
from emperor.attention._variants.mixture.config import (
    projection_experts_config,
    reduction_experts_config,
)
from emperor.experts import (
    SparseTopKMixtureOfExpertsConfig,
)

if TYPE_CHECKING:
    from emperor.attention._memory.model import AttentionSourceMemory
    from emperor.attention._variants.mixture.config import SparseTopKAttentionConfig


class SparseTopKAttentionProjector(ProjectorBase):
    def __init__(self, cfg: "SparseTopKAttentionConfig") -> None:
        self.experts_config = cast(SparseTopKMixtureOfExpertsConfig, cfg.experts_config)
        super().__init__(cfg)
        self.use_kv_expert_models_flag = cfg.kv_has_expert_axis
        self.top_k = cfg.expert_branch_count
        self.query_model = self.__create_expert_projection(
            self.query_key_projection_dim
        )
        self.key_model = self.__create_kv_model(self.query_key_projection_dim)
        self.value_model = self.__create_kv_model(self.value_projection_dim)
        sampler_config = self.experts_config.resolve_sampler_config()
        self.sampler = sampler_config.build_with_router_input_dim(self.embedding_dim)

    def __create_expert_projection(self, output_dim: int) -> nn.Module:
        projection = replace(
            projection_experts_config(self.experts_config),
            input_dim=self.embedding_dim,
            output_dim=output_dim,
        )
        return projection.build()

    def __create_kv_model(self, output_dim: int) -> nn.Module:
        if self.use_kv_expert_models_flag:
            return self.__create_expert_projection(output_dim)
        return self._create_model(self.embedding_dim, output_dim)

    def _build_output_model(self) -> nn.Module:
        reduction = replace(
            reduction_experts_config(self.experts_config),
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
        query_rows = attention_inputs.query.contiguous().view(-1, self.embedding_dim)
        routing = self.__route_queries(query_rows, state)
        state.routing = routing
        query = self.__project_expert_rows(query_rows, self.query_model, routing, state)
        query = query.view(*attention_inputs.query.shape[:2], self.top_k, -1)
        key = self.__compute_kv_projection(
            attention_inputs.key, self.key_model, routing, state
        )
        value = self.__compute_kv_projection(
            attention_inputs.value, self.value_model, routing, state
        )
        return replace(attention_inputs, query=query, key=key, value=value)

    def __route_queries(
        self, query_rows: Tensor, state: AttentionProjectionState
    ) -> SparseAttentionRouting:
        probabilities, indices, skip_mask, loss = (
            self.sampler.sample_probabilities_and_indices(query_rows, None)
        )
        if indices is None:
            raise RuntimeError("Sparse attention requires indexed expert routes.")
        state.add_loss(loss)
        return SparseAttentionRouting(
            probabilities.view(-1, self.top_k), indices.view(-1, self.top_k), skip_mask
        )

    def __compute_kv_projection(
        self,
        features: Tensor,
        model: nn.Module,
        routing: SparseAttentionRouting,
        state: AttentionProjectionState,
    ) -> Tensor:
        if not self.use_kv_expert_models_flag:
            return self._compute_projection(features, model, state)
        rows = features.contiguous().view(-1, self.embedding_dim)
        projection = self.__project_expert_rows(rows, model, routing, state)
        return projection.view(*features.shape[:2], self.top_k, -1)

    @staticmethod
    def __project_expert_rows(
        rows: Tensor,
        model: nn.Module,
        routing: SparseAttentionRouting,
        state: AttentionProjectionState,
    ) -> Tensor:
        projection, routing.skip_mask, loss = model(
            rows, routing.probabilities, routing.indices, routing.skip_mask
        )
        state.add_loss(loss)
        return projection

    def compute_output_projection(
        self,
        weighted_values: Tensor,
        state: AttentionProjectionState,
    ) -> Tensor:
        routing = state.routing
        if not isinstance(routing, SparseAttentionRouting):
            raise RuntimeError(
                "Sparse attention output requires the query assignments."
            )
        assignment_rows = weighted_values.contiguous().view(
            -1, self.value_projection_dim
        )
        output, _, loss = self.output_model(
            assignment_rows,
            routing.probabilities,
            routing.indices,
            routing.skip_mask,
            preassigned=True,
        )
        state.add_loss(loss)
        return output
