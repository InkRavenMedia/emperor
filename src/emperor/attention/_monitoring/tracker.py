from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch

from emperor.attention._monitoring.diagnostics import AttentionObservation
from emperor.attention._runtime import MultiHeadAttentionInputs

if TYPE_CHECKING:
    from torch import Tensor


class AttentionDiagnosticsTracker:
    def __init__(self) -> None:
        self.observation = AttentionObservation()

    def record_key_padding_mask(self, key_padding_mask: object) -> None:
        self.observation.key_padding_mask = self.__detach_tensor(key_padding_mask)

    def record_projected_inputs(self, projected_inputs: object) -> None:
        detached_inputs = self.__detach_attention_inputs(projected_inputs)
        if detached_inputs is not None:
            self.observation.projected_inputs = detached_inputs

    def record_processor_inputs(self, processor_inputs: object) -> None:
        self.observation.processor_inputs = self.__detach_attention_inputs(
            processor_inputs
        )

    def record_raw_attention_logits(self, raw_attention_logits: object) -> None:
        detached_logits = self.__detach_tensor(raw_attention_logits)
        if detached_logits is not None:
            self.observation.raw_attention_logits = detached_logits

    def record_normalized_attention_weights(
        self,
        normalized_attention_weights: object,
    ) -> None:
        detached_weights = self.__detach_tensor(normalized_attention_weights)
        if detached_weights is not None:
            self.observation.normalized_attention_weights = detached_weights

    def record_exact_attention_weights(self, attention_weights: object) -> None:
        detached_weights = self.__detach_tensor(attention_weights)
        if detached_weights is not None:
            self.observation.exact_attention_weights = detached_weights

    def record_forward_output(self, forward_output: object) -> None:
        restored_output, returned_weights, auxiliary_loss = self.__parse_forward_output(
            forward_output
        )
        self.observation.restored_output = restored_output
        if (
            returned_weights is not None
            and self.observation.exact_attention_weights is None
        ):
            self.observation.exact_attention_weights = returned_weights
        self.observation.auxiliary_loss = auxiliary_loss

    @classmethod
    def __detach_attention_inputs(
        cls,
        value: object,
    ) -> MultiHeadAttentionInputs | None:
        if not isinstance(value, MultiHeadAttentionInputs):
            return None
        return MultiHeadAttentionInputs(
            query=value.query.detach(),
            key=value.key.detach(),
            value=value.value.detach(),
            merged_attention_mask=cls.__detach_tensor(value.merged_attention_mask),
        )

    @staticmethod
    def __detach_tensor(value: object) -> Tensor | None:
        return value.detach() if torch.is_tensor(value) else None

    @classmethod
    def __parse_forward_output(
        cls,
        forward_output: object,
    ) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
        if not isinstance(forward_output, tuple):
            return cls.__detach_tensor(forward_output), None, None
        values = cast(tuple[object, ...], forward_output)
        output = values[0] if len(values) > 0 else None
        attention_weights = values[1] if len(values) > 1 else None
        auxiliary_loss = values[2] if len(values) > 2 else None
        return (
            cls.__detach_tensor(output),
            cls.__detach_tensor(attention_weights),
            cls.__detach_tensor(auxiliary_loss),
        )
