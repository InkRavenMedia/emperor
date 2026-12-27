from typing import TYPE_CHECKING, Protocol, cast

from torch import Tensor, cat, split

from emperor._validation import DistributedForward
from emperor.attention._variants.mixer.validation import MixerAttentionValidator
from emperor.config import ConfigBase
from emperor.layers import LayerState
from emperor.nn import ForwardSchedule, Module, TokenAxisModel

if TYPE_CHECKING:
    from emperor.attention._config import MixerAttentionConfig

    class _SequenceModel(Protocol):
        def forward_sequence(self, hidden: Tensor) -> LayerState: ...


class MixerProcessor(Module):
    VALIDATOR = MixerAttentionValidator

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
    ) -> LayerState:
        if not self.cfg.per_sample_routing_flag:
            return self.mixing_model.forward_sequence(token_axis_vectors)

        # A capacity-limited router must never compete across examples.
        # Each sample has the same number of channel vectors, including
        # when its token sequence was padded.
        DistributedForward.check_conditional(self)
        outputs: list[Tensor] = []
        loss = None
        with ForwardSchedule.grouped_calls() as group:
            for sample in split(token_axis_vectors, 1):
                with group():
                    state = self.mixing_model.forward_sequence(sample)
                    self.VALIDATOR.validate_mixing_state(state, sample)
                    outputs.append(state.hidden)
                    loss = LayerState.sum_losses(loss, state.loss)
        if loss is not None:
            loss = loss / len(outputs)
        return LayerState(hidden=cat(outputs, dim=0), loss=loss)
