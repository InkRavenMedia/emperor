from dataclasses import replace
from typing import TYPE_CHECKING, cast

from torch import Tensor, nn

from emperor.attention._memory.model import AttentionSourceMemory
from emperor.attention._runtime import (
    AttentionProjectionState,
    MultiHeadAttentionInputs,
)
from emperor.attention._validation import MultiHeadAttentionValidator
from emperor.layers import Layer, LayerState
from emperor.linears import LinearAbstract
from emperor.nn import Module, TokenAxisModel

if TYPE_CHECKING:
    from emperor.attention._config import (
        MultiHeadAttentionConfig,
        ProjectionModelConfig,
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
        return self.build_projection(template, input_dim, output_dim)

    @staticmethod
    def build_projection(
        template: "ProjectionModelConfig", input_dim: int, output_dim: int
    ) -> Module:
        from emperor.experts import MixtureOfExpertsModelConfig

        if isinstance(template, MixtureOfExpertsModelConfig):
            return TokenAxisModel(input_dim, output_dim).prepare(template).build()
        overrides = type(template)(input_dim=input_dim, output_dim=output_dim)
        return template.build(overrides)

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
        if isinstance(model, LinearAbstract):
            projection = LayerState.run_tensor_module(model, tensor)
        else:
            projection = Layer.run_model_from_hidden(
                cast(Module, model), tensor, input_mask=input_mask
            )
        state.add_loss(projection.loss)
        return projection.hidden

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
    ) -> MultiHeadAttentionInputs:
        if self.source_memory is not None:
            self.VALIDATOR.MEMORY_VALIDATOR.validate_inputs(attention_inputs)
        inputs = replace(attention_inputs, projection_state=AttentionProjectionState())
        projections = self._compute_qkv_projections(inputs)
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
