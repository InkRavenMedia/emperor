"""Token layouts, fixed mixing capacity, and output restoration for Mixer."""

from typing import TYPE_CHECKING, cast

from torch import Tensor
from torch.nn import functional as F

if TYPE_CHECKING:
    from emperor.attention._variants.mixer.config import MixerAttentionConfig


class MixerReshaper:
    def __init__(self, cfg: "MixerAttentionConfig") -> None:
        self.batch_first_flag = cast(bool, cfg.batch_first_flag)
        self.sequence_length = cast(int, cfg.sequence_length)

    @property
    def sequence_axis(self) -> int:
        if self.batch_first_flag:
            return 1
        return 0

    def from_batch_first(self, values: Tensor) -> Tensor:
        if self.batch_first_flag:
            return values
        return values.transpose(0, 1)

    def prepare_token_axis_vectors(self, tokens: Tensor) -> Tensor:
        return self.__prepare_vectors(tokens, self.sequence_length)

    def prepare_memory_vectors(
        self, memory_tokens: Tensor, memory_sequence_length: int
    ) -> Tensor:
        return self.__prepare_vectors(memory_tokens, memory_sequence_length)

    def __prepare_vectors(self, tokens: Tensor, capacity: int) -> Tensor:
        vectors = tokens.movedim(self.sequence_axis, -1)
        padding_length = capacity - vectors.size(-1)
        if not padding_length:
            return vectors
        return F.pad(vectors, (0, padding_length))

    def restore_output_layout(
        self, mixed_token_axis_vectors: Tensor, input_sequence_length: int
    ) -> Tensor:
        mixed_tokens = mixed_token_axis_vectors.movedim(-1, self.sequence_axis)
        return mixed_tokens.narrow(self.sequence_axis, 0, input_sequence_length)
