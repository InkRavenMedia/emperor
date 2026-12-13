"""Soft query slots with shared token keys/values and delayed token reconstruction."""

from dataclasses import replace
from typing import TYPE_CHECKING, Protocol, cast

from torch import Tensor, nn

from emperor.attention._ops.projection import ProjectorBase
from emperor.attention._runtime import (
    AttentionProjectionState,
    AttentionRuntimeLayout,
    MultiHeadAttentionInputs,
)
from emperor.attention._variants.mixture.config import SoftMixtureAttentionConfig
from emperor.attention._variants.mixture.processing import (
    MixtureOfAttentionHeadsProcessor,
)
from emperor.experts import SoftMixtureOfExpertsConfig
from emperor.nn import SoftSlotRouting

if TYPE_CHECKING:

    class _SlotRouter(Protocol):
        slots_per_expert: int

        def compress_tokens(
            self,
            tokens: Tensor,
            active_token_mask: Tensor | None,
            *,
            causal_prefix_flag: bool,
        ) -> tuple[Tensor, SoftSlotRouting, Tensor | None]: ...

    class _SlotProjection(Protocol):
        def forward_slots(self, input_slots: Tensor) -> tuple[Tensor, Tensor]: ...


class SoftMixtureAttentionProjector(ProjectorBase):
    def __init__(self, cfg: SoftMixtureAttentionConfig) -> None:
        self.experts_config = cast(SoftMixtureOfExpertsConfig, cfg.experts_config)
        super().__init__(cfg)
        self.causal_attention_mask_flag = bool(cfg.causal_attention_mask_flag)
        query_config = replace(
            self.experts_config,
            input_dim=self.embedding_dim,
            output_dim=self.query_key_projection_dim,
        )
        self.query_model = query_config.build_experts()
        self.key_model = self._create_model(
            self.embedding_dim, self.query_key_projection_dim
        )
        self.value_model = self._create_model(
            self.embedding_dim, self.value_projection_dim
        )
        self.soft_router = cast(
            "_SlotRouter", query_config.resolve_router_config().build()
        )

    def _build_output_model(self) -> nn.Module:
        output_config = replace(
            self.experts_config,
            input_dim=self.value_projection_dim,
            output_dim=self.embedding_dim,
        )
        return output_config.build_experts()

    def _compute_qkv_projections(
        self, attention_inputs: MultiHeadAttentionInputs
    ) -> MultiHeadAttentionInputs:
        layout = attention_inputs.runtime_layout
        if layout is None:
            raise RuntimeError("Soft attention requires a resolved runtime layout.")
        state = attention_inputs.projection_state
        token_features = attention_inputs.query.transpose(0, 1)
        active_token_mask = self.__active_token_mask(attention_inputs.key_padding_mask)
        query_slots, routing = self.__compute_query_slots(
            token_features, active_token_mask, state
        )
        state.routing = routing
        masked_tokens = routing.mask_inactive_tokens(token_features)
        keys, values = self.__compute_shared_key_value_projections(
            masked_tokens, active_token_mask, state
        )
        slot_layout = replace(layout, target_sequence_length=query_slots.size(0))
        slot_mask = self.__expand_attention_mask_for_slots(
            attention_inputs.attention_mask
        )
        return replace(
            attention_inputs,
            query=query_slots,
            key=keys,
            value=values,
            attention_mask=slot_mask,
            runtime_layout=slot_layout,
        )

    @staticmethod
    def __active_token_mask(padding_mask: Tensor | None) -> Tensor | None:
        if padding_mask is None:
            return None
        # The shared mask handler has canonicalized Boolean masks to 0/-inf.
        return (~padding_mask.isneginf()).unsqueeze(-1)

    def __compute_query_slots(
        self,
        token_features: Tensor,
        active_token_mask: Tensor | None,
        state: AttentionProjectionState,
    ) -> tuple[Tensor, SoftSlotRouting]:
        input_slots, routing, router_loss = self.soft_router.compress_tokens(
            token_features,
            active_token_mask,
            causal_prefix_flag=self.causal_attention_mask_flag,
        )
        state.add_loss(router_loss)
        query_slots, query_loss = self.query_model.forward_slots(
            input_slots,
            causal_prefix_flag=routing.causal_prefix_flag,
        )
        state.add_loss(query_loss)
        return query_slots.permute(2, 0, 1, 3).contiguous(), routing

    def __compute_shared_key_value_projections(
        self,
        token_features: Tensor,
        active_token_mask: Tensor | None,
        state: AttentionProjectionState,
    ) -> tuple[Tensor, Tensor]:
        sequence_token_features = token_features.transpose(0, 1)
        active_rows = None
        if active_token_mask is not None:
            active_rows = active_token_mask.transpose(0, 1).reshape(-1, 1)
        keys = self._compute_projection(
            sequence_token_features, self.key_model, state, active_rows
        )
        values = self._compute_projection(
            sequence_token_features, self.value_model, state, active_rows
        )
        return keys, values

    def __expand_attention_mask_for_slots(
        self, attention_mask: Tensor | None
    ) -> Tensor | None:
        if not self.causal_attention_mask_flag or attention_mask is None:
            return attention_mask
        return attention_mask.repeat_interleave(
            self.soft_router.slots_per_expert, dim=-2
        )

    def compute_output_projection(
        self, weighted_values: Tensor, state: AttentionProjectionState
    ) -> Tensor:
        routing = state.routing
        if not isinstance(routing, SoftSlotRouting):
            raise RuntimeError(
                "Soft attention output requires the query routing weights."
            )
        attended_slots = weighted_values.permute(1, 2, 0, 3)
        output_experts = cast("_SlotProjection", self.output_model)
        output_slots, output_loss = output_experts.forward_slots(attended_slots)
        state.add_loss(output_loss)
        return routing.decompress_slots(output_slots).transpose(0, 1)


class SoftMixtureAttentionProcessor(MixtureOfAttentionHeadsProcessor):
    def _compute_attention_output(
        self,
        weighted_values: Tensor,
        state: AttentionProjectionState,
        runtime_layout: AttentionRuntimeLayout | None = None,
    ) -> Tensor:
        # The projector returns tokens. The attention layout still describes the slots.
        return self.projector.compute_output_projection(weighted_values, state)
