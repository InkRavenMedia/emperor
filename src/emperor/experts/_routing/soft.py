from typing import NamedTuple, cast

import torch
from torch import Tensor, nn
from torch.func import functional_call

from emperor.experts._config import SoftMoERouterConfig
from emperor.experts._validation.soft import SoftMoEValidator
from emperor.layers import LayerState
from emperor.nn import Module, SoftSlotRouting
from emperor.sampler import RouterConfig, RouterModel
from emperor.supervision import SupervisionContext


class SoftRoutingResult(NamedTuple):
    weights: tuple[Tensor, Tensor]
    loss: Tensor | None


class SoftMoERouter(Module):
    VALIDATOR = SoftMoEValidator
    # The stage owner restores this optional policy and advances it at boundaries.
    expert_contribution: tuple[int, float] | None = None

    def __init__(
        self, cfg: SoftMoERouterConfig, overrides: SoftMoERouterConfig | None = None
    ) -> None:
        self.VALIDATOR.validate_config_type(cfg)
        self.VALIDATOR.validate_overrides_type(overrides)
        super().__init__()
        self.cfg = self._override_config(cfg, overrides)
        self.VALIDATOR.validate(self)
        self.input_dim = cast(int, self.cfg.input_dim)
        self.num_experts = cast(int, self.cfg.num_experts)
        self.slots_per_expert = cast(int, self.cfg.slots_per_expert)
        self.num_slots: int = self.num_experts * self.slots_per_expert
        self.router_config = cast(RouterConfig, self.cfg.router_config)
        self.grouping_flag: bool = self.VALIDATOR.has_grouping(
            self.router_config.model_config
        )
        self.router: RouterModel = self.__build_router()
        initial_logit_scale = torch.ones(())
        self.scale = nn.Parameter(initial_logit_scale)

    def __build_router(self) -> RouterModel:
        router_overrides = RouterConfig(
            input_dim=self.input_dim,
            num_experts=self.num_experts,
            output_dim=self.num_slots,
        )
        return cast(RouterModel, self.router_config.build(router_overrides))

    def compress_tokens(
        self,
        tokens: Tensor,
        active_token_mask: Tensor | None = None,
        *,
        causal_prefix_flag: bool = False,
    ) -> tuple[Tensor, SoftSlotRouting, Tensor | None]:
        result: SoftRoutingResult = self(
            tokens, active_token_mask, causal_prefix_flag=causal_prefix_flag
        )
        routing = SoftSlotRouting(
            active_token_mask, causal_prefix_flag=causal_prefix_flag
        )
        slots = routing.compress_with_routing_weights(tokens, *result.weights)
        return slots, routing, result.loss

    def forward(
        self,
        X: Tensor,
        skip_mask: Tensor | None = None,
        *,
        causal_prefix_flag: bool = False,
    ) -> SoftRoutingResult:
        token_features = X
        self.VALIDATOR.validate_inputs(token_features, self.input_dim, skip_mask)
        self.VALIDATOR.validate_grouped_token_inputs(
            self, token_features, causal_prefix_flag
        )
        self.VALIDATOR.validate_parameter_device(token_features, self.scale)
        routing = SoftSlotRouting(skip_mask, causal_prefix_flag=causal_prefix_flag)
        scoring_features = routing.prepare_scoring_features(token_features)
        normalized_token_features = self.__normalize_active_token_features(
            scoring_features
        )
        token_slot_logits, loss = self.__compute_token_slot_logits(
            normalized_token_features, skip_mask
        )
        weights = routing.compute_routing_weights(token_slot_logits)
        if self.expert_contribution is not None:
            original_count, alpha = self.expert_contribution
            dispatch, combine = weights
            # Pooling is independent per slot. Only the mixture over slots changes.
            original = token_slot_logits[:, :, :original_count].flatten(2)
            original = routing.mask_inactive_tokens(original.softmax(dim=-1))
            padding = self.num_slots - original.size(-1)
            previous = nn.functional.pad(original, (0, padding)).reshape_as(combine)
            weights = dispatch, torch.lerp(previous, combine, alpha)
        return SoftRoutingResult(weights, loss)

    def __normalize_active_token_features(
        self, routing_token_features: Tensor
    ) -> Tensor:
        squared_token_features = routing_token_features.square()
        squared_token_norms = squared_token_features.sum(dim=-1, keepdim=True)
        stabilized_squared_token_norms = squared_token_norms + 1e-6
        inverse_token_norms = torch.rsqrt(stabilized_squared_token_norms)
        return routing_token_features * inverse_token_norms

    def __compute_token_slot_logits(
        self, normalized_features: Tensor, skip_mask: Tensor | None
    ) -> tuple[Tensor, Tensor | None]:
        batch_size, token_count, _ = normalized_features.shape
        rows, input_mask, active_indices = self.__prepare_scoring_rows(
            normalized_features, skip_mask
        )
        with torch.autocast(device_type=rows.device.type, enabled=False):
            scope = SupervisionContext.current()
            if scope is None:
                scores = self.__score_rows(rows, input_mask)
            else:
                with scope.projection(
                    token_count, batch_first=True, selected=active_indices
                ):
                    scores = self.__score_rows(rows, input_mask)
        logits = scores.hidden
        if active_indices is not None:
            all_rows = logits.new_zeros(batch_size * token_count, self.num_slots)
            logits = all_rows.index_copy_(0, active_indices, logits)
        slot_logits = logits.reshape(
            batch_size, token_count, self.num_experts, self.slots_per_expert
        )
        return slot_logits * self.scale.to(rows.dtype), scores.loss

    def __prepare_scoring_rows(
        self, features: Tensor, skip_mask: Tensor | None
    ) -> tuple[Tensor, Tensor | None, Tensor | None]:
        rows = features.flatten(0, 1)
        if skip_mask is None:
            return rows, None, None
        if self.grouping_flag:
            return rows, skip_mask.reshape(-1, 1), None

        active_indices = skip_mask.reshape(-1).nonzero(as_tuple=True)[0]
        return rows.index_select(0, active_indices), None, active_indices

    def __score_rows(self, rows: Tensor, input_mask: Tensor | None) -> LayerState:
        parameters = dict(self.router.named_parameters())
        buffers = dict(self.router.named_buffers())
        for parameter in parameters.values():
            self.VALIDATOR.validate_parameter_device(rows, parameter)
        if all(
            parameter.dtype == rows.dtype for parameter in parameters.values()
        ) and all(
            not buffer.is_floating_point() or buffer.dtype == rows.dtype
            for buffer in buffers.values()
        ):
            return self.router(rows, input_mask=input_mask)

        scoring_parameters = {
            name: parameter.to(rows.dtype) for name, parameter in parameters.items()
        }
        scoring_buffers = {
            name: buffer.to(rows.dtype) if buffer.is_floating_point() else buffer
            for name, buffer in buffers.items()
        }
        scores = functional_call(
            self.router,
            (scoring_parameters, scoring_buffers),
            (rows,),
            {"input_mask": input_mask},
            strict=True,
        )
        self.__restore_slot_logit_buffers(scoring_buffers)
        return scores

    @torch.no_grad()
    def __restore_slot_logit_buffers(
        self, slot_logit_buffers: dict[str, Tensor]
    ) -> None:
        for buffer_name, buffer in self.router.named_buffers():
            updated_buffer = slot_logit_buffers[buffer_name]
            if updated_buffer is not buffer:
                buffer.copy_(updated_buffer)
