from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor

from emperor.halting import AdaptiveComputationTimeState
from emperor.layers import LayerState
from emperor.neuron._options import NeuronSequenceRoutingOptions

if TYPE_CHECKING:
    from emperor.neuron._cluster.model import NeuronCluster
    from emperor.neuron._cluster.routing.sequence_tokens import SequenceTokens
    from emperor.transformer import (
        TransformerDecoderLayerState,
        TransformerEncoderLayerState,
    )


class SequenceRoutingValidator:
    @staticmethod
    def validate_token_layout(
        state: TransformerEncoderLayerState, incoming: SequenceTokens | None = None
    ) -> None:
        if state.sequence_expansions or (
            incoming is not None and state.hidden.shape != incoming.hidden.shape
        ):
            raise ValueError("TOKEN route ACT requires unchanged token positions.")
        if incoming is None:
            return
        mask = state.key_padding_mask
        if mask is None:
            unchanged = not incoming.padding.any()
        else:
            padding = mask if mask.dtype == torch.bool else mask.isneginf()
            unchanged = torch.equal(incoming.padding, padding)
        if not unchanged:
            raise ValueError("TOKEN route ACT requires unchanged padding positions.")

    @staticmethod
    def validate_hidden_dimensions(hidden: Tensor, owner: NeuronCluster) -> None:
        if hidden.ndim != 3 or hidden.shape[-1] != owner.input_dim:
            raise ValueError(
                "Sequence routing requires [batch, tokens, cluster input_dim]."
            )

    @classmethod
    def validate_decoder(
        cls, owner: NeuronCluster, state: TransformerDecoderLayerState
    ) -> None:
        neuron = owner.neuron_config
        assert neuron.axons_config is not None
        if (
            owner.sequence_routing_mode is not NeuronSequenceRoutingOptions.SEQUENTIAL
            or neuron.sequence_compression_config is not None
            or neuron.sequence_residual_config is not None
            or neuron.axons_config.memory_config is not None
        ):
            raise ValueError(
                "Decoder cluster routing requires fixed sequential visits with "
                "whole-sequence compression, residuals and axon memory disabled."
            )
        cls.validate_masks(
            state.hidden, state.target_key_padding_mask, state.target_attention_mask
        )

    @classmethod
    def validate_masks(
        cls, hidden: Tensor, padding_mask: Tensor | None, attention_mask: Tensor | None
    ) -> None:
        batch, length = hidden.shape[:2]
        cls.validate_mask_values("key_padding_mask", padding_mask)
        cls.validate_mask_values("attention_mask", attention_mask)
        if padding_mask is not None and padding_mask.shape != (batch, length):
            raise ValueError(f"key_padding_mask must have shape {(batch, length)}.")
        if attention_mask is None:
            return
        if attention_mask.ndim not in (2, 3) or attention_mask.shape[-2:] != (
            length,
            length,
        ):
            raise ValueError(
                "attention_mask must be square over the sequence, with rank 2 or 3."
            )
        if attention_mask.ndim == 3:
            leading = attention_mask.size(0)
            if leading != 1 and not (
                (batch == 0 and leading == 0)
                or (batch > 0 and leading > 0 and leading % batch == 0)
            ):
                raise ValueError(
                    "attention_mask leading size must be 1 or batch × heads."
                )

    @staticmethod
    def validate_mask_values(name: str, mask: object) -> None:
        if mask is None:
            return
        if not isinstance(mask, Tensor) or not (
            mask.dtype == torch.bool or mask.is_floating_point()
        ):
            raise TypeError(f"{name} must be a Boolean or floating tensor.")
        if mask.is_floating_point() and not (mask.isfinite() | mask.isneginf()).all():
            raise ValueError(f"{name} may contain only finite values or -inf.")

    @staticmethod
    def validate_expansion_attention_mask(attention_mask: Tensor | None) -> None:
        if attention_mask is not None:
            raise ValueError("Sequence expansion cannot resize an attention_mask.")


class ClusterRoutingValidator:
    @staticmethod
    def validate_signal_state(state: object) -> None:
        if not isinstance(state, LayerState):
            raise TypeError("process_signal_state must return LayerState")

    @staticmethod
    def validate_birth_parent_output_shape(
        parent_output: Tensor, output: Tensor
    ) -> None:
        if parent_output.shape != output.shape:
            raise ValueError(
                "Birth parent and warming child must return matching shapes."
            )


class HaltingRouteValidator:
    @staticmethod
    def validate_adaptive_state(previous_state: object) -> None:
        if previous_state is not None and not isinstance(
            previous_state, AdaptiveComputationTimeState
        ):
            raise TypeError("Expected adaptive computation time state.")

    @staticmethod
    def validate_row_update(previous_value: object, updated_value: Tensor) -> None:
        if (
            not isinstance(previous_value, Tensor)
            or previous_value.shape != updated_value.shape
        ):
            raise ValueError(
                "Halting row-aligned state must retain its tensor schema and "
                "shape across sparse Neuron updates."
            )

    @staticmethod
    def validate_ponder_loss_mask(
        ponder_loss: Tensor, advanced_mask: Tensor | None
    ) -> None:
        if advanced_mask is None or ponder_loss.shape[0] != advanced_mask.shape[0]:
            raise ValueError(
                "Vector Neuron ponder loss requires an aligned advanced mask."
            )

    @staticmethod
    def validate_beam_probabilities(
        ponder_loss: Tensor, beam_path_probabilities: Tensor
    ) -> None:
        if ponder_loss.shape[0] != beam_path_probabilities.shape[0]:
            raise ValueError(
                "Vector Neuron ponder loss requires aligned beam path probabilities."
            )


class LocalRoutingValidator:
    @staticmethod
    def validate_signal_dimensions(output: Tensor, signal: Tensor) -> None:
        if output.shape != signal.shape:
            raise ValueError("Local routing requires unchanged signal dimensions.")

    @staticmethod
    def validate_token_positions(
        result: TransformerEncoderLayerState, hidden: Tensor
    ) -> None:
        if result.sequence_expansions or result.hidden.shape != hidden.shape:
            raise ValueError("Local routing requires unchanged token positions.")

    @staticmethod
    def validate_entry_receivers(number: int, valid: Tensor) -> None:
        if number == 1 and not valid.any(dim=1).all():
            raise ValueError("Local routing requires a real entry receiver per sample.")

    @staticmethod
    def validate_sample_padding(owner: NeuronCluster, padding: Tensor) -> None:
        if owner.sequence_routing_mode is not None and padding.all(dim=1).any():
            raise ValueError("Local routing requires a valid token for each sample.")
