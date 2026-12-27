from typing import TYPE_CHECKING, Protocol, cast

from torch import Tensor

from emperor.config import ConfigBase
from emperor.nn import Module, TokenAxisModel

if TYPE_CHECKING:
    from emperor.attention._config import MixerAttentionConfig
    from emperor.layers import LayerState

    class _SequenceModel(Protocol):
        def forward_sequence(self, hidden: Tensor) -> LayerState: ...


class MixerProcessor(Module):
    def __init__(
        self,
        cfg: "MixerAttentionConfig",
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.sequence_length = cast(int, self.cfg.sequence_length)
        self.memory_sequence_length = cfg.memory_sequence_length()
        self.mixing_sequence_length = self.sequence_length + self.memory_sequence_length
        self.mixing_model = self.__build_mixing_model()

    def __build_mixing_model(self) -> "_SequenceModel":
        model_config = cast(ConfigBase, self.cfg.mixing_model_config)
        axis = TokenAxisModel(self.mixing_sequence_length, self.mixing_sequence_length)
        return cast("_SequenceModel", axis.prepare(model_config).build())

    def compute_mixing(
        self,
        token_axis_vectors: Tensor,
    ) -> "LayerState":
        return self.mixing_model.forward_sequence(token_axis_vectors)
