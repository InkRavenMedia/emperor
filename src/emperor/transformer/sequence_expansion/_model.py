from typing import cast

import torch
from torch import Tensor, nn

from emperor.config import ConfigBase
from emperor.layers import Layer, LayerState
from emperor.linears import LinearAbstract
from emperor.nn import Module
from emperor.transformer.sequence_expansion._config import (
    ExpansionOwner,
    SequenceExpansionConfig,
)
from emperor.transformer.sequence_expansion._layout import ExpandedTokenLayout
from emperor.transformer.sequence_expansion._state import (
    SequenceExpansionRecord,
    SequenceExpansionResult,
    SequenceExpansionState,
)
from emperor.transformer.sequence_expansion._validation import (
    SequenceExpansionValidator,
)


class SequenceExpansion(Module):
    VALIDATOR = SequenceExpansionValidator

    def __init__(
        self,
        cfg: SequenceExpansionConfig,
        overrides: SequenceExpansionConfig | None = None,
    ) -> None:
        from emperor.transformer import Transformer

        super().__init__()
        Transformer.VALIDATOR.validate_config_family(
            cfg, overrides, SequenceExpansionConfig
        )
        self.cfg = self._override_config(cfg, overrides)
        self.VALIDATOR.validate_config(self.cfg)
        self.embedding_dim = cast(int, self.cfg.embedding_dim)
        self.max_new_tokens = self.cfg.max_new_tokens or 0
        self.model_config = cast(ConfigBase, self.cfg.model_config)
        self.positional_embedding_config = self.cfg.positional_embedding_config

        self.policy = self.cfg.policy
        self.minimum = 0 if self.policy and self.policy.allow_stop else 1
        self.count_classes = self.max_new_tokens + 1 - self.minimum
        self.fixed_count = self.policy.fixed_count if self.policy else None
        if self.policy and not self.policy.enabled:
            self.count_predictor = None
            self.position_embedding = None
            return
        self.count_predictor = (
            self.__build_count_predictor() if self.fixed_count is None else None
        )
        if self.policy and self.positional_embedding_config is None:
            self.position_scale = nn.Parameter(torch.ones(self.embedding_dim))
        self.new_position_vector = nn.Parameter(torch.empty(self.embedding_dim))
        self.position_embedding = self.__build_position_embedding()
        padding_idx = (
            None
            if self.positional_embedding_config is None
            else self.positional_embedding_config.padding_idx
        )
        self.__position_marker = (padding_idx or 0) + 1
        nn.init.normal_(self.new_position_vector, std=0.02)

    def __build_count_predictor(self) -> Module:
        predictor = self._build_from_config(
            self.model_config,
            input_dim=self.embedding_dim,
            output_dim=self.count_classes,
        )
        self.VALIDATOR.validate_model(predictor)
        return cast(Module, predictor)

    def __build_position_embedding(self) -> Module | None:
        return self._build_from_config(
            self.positional_embedding_config, embedding_dim=self.embedding_dim
        )

    def grow(
        self, state: LayerState, event: int, active: Tensor | None = None
    ) -> SequenceExpansionState:
        policy = self.policy
        assert policy is not None
        self.VALIDATOR.validate_growth_state(state)
        self.VALIDATOR.validate_event(state.hidden, event, active=active)
        sequence = cast(SequenceExpansionState, state)
        lengths = sequence.logical_lengths
        spent = sequence.spent
        capacity = sequence.remaining_capacity(policy, self.max_new_tokens)
        if active is not None:
            capacity = capacity.masked_fill(~active, 0)
        if not policy.eligible(event):
            status = "skipped"
        elif not capacity.any():
            status = "stop" if sequence.stopped.all() else "exhausted"
        else:
            result = self(
                sequence.hidden,
                sequence.expansion_padding_mask,
                position_offset=lengths,
                event=event,
                capacity=capacity,
                spent=spent,
                explore=sequence.exploration,
            )
            status = "expanded" if result.expansion.selected_counts.any() else "stop"
            sequence.apply_expansion(result)
            if result.loss is not None:
                sequence.loss = LayerState.sum_losses(
                    sequence.loss, LayerState.reduce_auxiliary_loss(result.loss)
                )
        sequence.expansion_events += ((policy.owner, event, status),)
        return sequence

    def forward(
        self,
        hidden: Tensor,
        key_padding_mask: Tensor | None = None,
        position_offset: Tensor | None = None,
        *,
        event: int = 1,
        capacity: Tensor | None = None,
        spent: Tensor | None = None,
        explore: bool | None = None,
    ) -> SequenceExpansionResult:
        self.VALIDATOR.validate_inputs(self, hidden, key_padding_mask)
        self.VALIDATOR.validate_event(
            hidden, event, capacity=capacity, spent=spent, explore=explore
        )
        padding_mask = self.__normalize_padding_mask(hidden, key_padding_mask)
        self.VALIDATOR.validate_position_offset(hidden, padding_mask, position_offset)
        valid_token_counts, pooled_context = self.__pool_valid_context(
            hidden, padding_mask
        )
        if self.policy and not self.policy.enabled:
            empty = hidden.new_empty(hidden.size(0), 0)
            return SequenceExpansionResult(
                hidden,
                padding_mask,
                SequenceExpansionRecord(
                    input_padding_mask=padding_mask,
                    selected_counts=torch.zeros_like(valid_token_counts),
                    selected_probabilities=empty.new_zeros(hidden.size(0)),
                    count_logits=empty,
                    position_ids=empty.long(),
                    owner=ExpansionOwner.DISABLED,
                    event=event,
                ),
            )
        if self.fixed_count is None:
            count_prediction = self._predict_count(pooled_context)
            selected_counts, selected_probabilities = self.__select_counts(
                count_prediction.hidden
            )
        else:
            count_prediction = LayerState(hidden=hidden.new_empty(hidden.size(0), 0))
            selected_counts = torch.full_like(valid_token_counts, self.fixed_count)
            selected_probabilities = hidden.new_ones(hidden.size(0))
        explored = False
        proposed = selected_counts
        if self.policy is not None:
            if spent is None:
                spent = torch.zeros_like(valid_token_counts)
            lengths = valid_token_counts if position_offset is None else position_offset
            bound = self.policy.capacity(lengths, spent, self.max_new_tokens)
            capacity = (
                bound if capacity is None else bound.minimum(capacity).clamp_min(0)
            )
            if not self.policy.eligible(event):
                capacity = torch.zeros_like(capacity)
            proposed = selected_counts.minimum(capacity)
            explored = bool(
                self.training
                and self.policy.exploration
                and (
                    torch.rand(()) < self.policy.exploration
                    if explore is None
                    else explore
                )
            )
            selected_counts = capacity if explored else proposed
        generated_mask, position_ids = self.__prepare_generated_positions(
            selected_counts, valid_token_counts, position_offset, hidden.device
        )
        generated_hidden = self.__initialize_generated_hidden(
            hidden, pooled_context, selected_probabilities, position_ids, generated_mask
        )
        expansion_record = SequenceExpansionRecord(
            input_padding_mask=padding_mask,
            event=event,
            owner=self.policy.owner if self.policy else ExpansionOwner.LAYER,
            capacity=capacity,
            proposed_counts=proposed,
            explored=explored,
            minimum=self.minimum,
            prior_counts=spent,
            selected_counts=selected_counts,
            count_logits=count_prediction.hidden,
            selected_probabilities=selected_probabilities,
            position_ids=position_ids.masked_fill(~generated_mask, -1),
        )
        layout = ExpandedTokenLayout(hidden, padding_mask)
        expanded_hidden, expanded_padding_mask = layout.append(
            generated_hidden, ~generated_mask
        )
        return SequenceExpansionResult(
            hidden=expanded_hidden,
            key_padding_mask=expanded_padding_mask,
            expansion=expansion_record,
            loss=count_prediction.loss,
        )

    def __normalize_padding_mask(
        self, hidden: Tensor, padding_mask: Tensor | None
    ) -> Tensor:
        if padding_mask is None:
            return torch.zeros(hidden.shape[:2], dtype=torch.bool, device=hidden.device)
        if padding_mask.dtype == torch.bool:
            return padding_mask
        return padding_mask.isneginf()

    def __pool_valid_context(
        self, hidden: Tensor, padding_mask: Tensor
    ) -> tuple[Tensor, Tensor]:
        valid_token_counts = (~padding_mask).sum(dim=1)
        context_sum = hidden.masked_fill(padding_mask.unsqueeze(-1), 0).sum(dim=1)
        pooled_context = context_sum / valid_token_counts.unsqueeze(-1).to(hidden.dtype)
        return valid_token_counts, pooled_context

    def _predict_count(self, context: Tensor) -> LayerState:
        prediction = self.__run_count_predictor(context)
        self.VALIDATOR.validate_prediction(self, prediction, context)
        return prediction

    def __run_count_predictor(self, context: Tensor) -> LayerState:
        assert self.count_predictor is not None
        if isinstance(self.count_predictor, LinearAbstract):
            prediction = LayerState(hidden=self.count_predictor(context))
            get_auxiliary_loss = getattr(
                self.count_predictor, "get_auxiliary_loss", None
            )
            if callable(get_auxiliary_loss):
                prediction.loss = cast(Tensor | None, get_auxiliary_loss())
            return prediction
        return Layer.run_model_from_hidden(self.count_predictor, context)

    def __select_counts(self, count_logits: Tensor) -> tuple[Tensor, Tensor]:
        probability_dtype = (
            torch.float32
            if count_logits.dtype in (torch.float16, torch.bfloat16)
            else count_logits.dtype
        )
        probabilities = count_logits.softmax(dim=-1, dtype=probability_dtype)
        count_indices = probabilities.argmax(dim=-1)
        selected_counts = count_indices + self.minimum
        selected_probabilities = probabilities.gather(
            1, count_indices.unsqueeze(-1)
        ).squeeze(-1)
        return selected_counts, selected_probabilities

    def __prepare_generated_positions(
        self,
        selected_counts: Tensor,
        valid_token_counts: Tensor,
        position_offset: Tensor | None,
        device: torch.device,
    ) -> tuple[Tensor, Tensor]:
        generated_sequence_length = int(selected_counts.max().item())
        relative_positions = torch.arange(generated_sequence_length, device=device)
        generated_mask = relative_positions.unsqueeze(0) < selected_counts.unsqueeze(1)
        position_starts = (
            valid_token_counts if position_offset is None else position_offset
        )
        position_ids = position_starts.unsqueeze(1) + relative_positions.unsqueeze(0)
        return generated_mask, position_ids

    def __initialize_generated_hidden(
        self,
        hidden: Tensor,
        pooled_context: Tensor,
        selected_probabilities: Tensor,
        position_ids: Tensor,
        generated_mask: Tensor,
    ) -> Tensor:
        generated_hidden = self.new_position_vector.to(hidden.dtype).expand(
            *position_ids.shape, -1
        )
        if self.policy is not None and self.position_embedding is None:
            dims = torch.arange(self.embedding_dim, device=hidden.device)
            angles = position_ids[..., None].float() * 10000.0 ** (
                -2 * (dims // 2) / self.embedding_dim
            )
            signal = torch.where(dims % 2 == 0, angles.sin(), angles.cos())
            generated_hidden = generated_hidden + (signal * self.position_scale).to(
                hidden.dtype
            )
        if self.position_embedding is not None and position_ids.numel():
            active_position_ids = position_ids.masked_fill(~generated_mask, 0)
            generated_hidden = generated_hidden + self.__encode_positions(
                self.position_embedding, active_position_ids
            ).to(hidden.dtype)
        generated_hidden = generated_hidden + (
            selected_probabilities.to(hidden.dtype)[:, None, None]
            * pooled_context.unsqueeze(1)
        )
        return generated_hidden.masked_fill(~generated_mask.unsqueeze(-1), 0)

    def __encode_positions(self, embedding: Module, position_ids: Tensor) -> Tensor:
        position_count = int(position_ids.max().item()) + 1
        position_input = position_ids.new_full(
            (1, position_count), self.__position_marker
        )
        position_encodings = embedding(position_input).squeeze(0)
        return position_encodings[position_ids]
