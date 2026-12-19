"""Configure and execute token-axis models through their sequence interface."""

from typing import TYPE_CHECKING, Protocol, cast

from torch import Tensor

from emperor.attention._variants.mixer.validation import MixerAttentionValidator
from emperor.config import ConfigBase
from emperor.nn import Module, TokenAxisModel

if TYPE_CHECKING:
    from emperor.attention._variants.mixer.config import MixerAttentionConfig
    from emperor.layers import LayerState

    class _SequenceModel(Protocol):
        def forward_sequence(self, hidden: Tensor) -> LayerState: ...


class MixerProcessor(Module):
    def __init__(
        self,
        cfg: "MixerAttentionConfig",
        validator: type[MixerAttentionValidator],
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.VALIDATOR = validator
        self.sequence_length = cast(int, self.cfg.sequence_length)
        self.memory_sequence_length = self.__calculate_memory_sequence_length()
        self.mixing_sequence_length = self.sequence_length + self.memory_sequence_length
        self.mixing_model = self.__build_mixing_model()

    def __calculate_memory_sequence_length(self) -> int:
        source_memory_config = self.cfg.source_memory_config
        if source_memory_config is None:
            return 0
        return source_memory_config.source_memory_length(self.sequence_length)

    def __build_mixing_model(self) -> "_SequenceModel":
        model_config = cast(ConfigBase, self.cfg.mixing_model_config)
        axis = TokenAxisModel(self.mixing_sequence_length, self.mixing_sequence_length)
        return cast("_SequenceModel", axis.prepare(model_config).build())

    def compute_mixing(
        self,
        token_axis_vectors: Tensor,
    ) -> tuple[Tensor, Tensor | None]:
        mixing_state = self.mixing_model.forward_sequence(token_axis_vectors)
        self.VALIDATOR.validate_mixing_state(mixing_state, token_axis_vectors)
        return mixing_state.hidden, mixing_state.loss
