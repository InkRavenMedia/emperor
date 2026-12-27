import math
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor

from emperor.attention._ops.recurrent import MatrixWrites, RecurrentMixer
from emperor.attention._variants.retention.validation import RetentionValidator

if TYPE_CHECKING:
    from emperor.attention._config import RetentionConfig
    from emperor.attention._runtime import AttentionProjectionState


class Retention(RecurrentMixer):
    """Fixed-decay retention. A step advances only on a valid token."""

    VALIDATOR = RetentionValidator
    DEFAULT_CHUNK_SIZE = 32
    log_decays: Tensor

    def _build_mixer(self) -> None:
        super()._build_mixer()
        decays = cast("RetentionConfig", self.cfg).decays
        if decays is None:
            rates = [math.log1p(-(2.0 ** (-5 - h))) for h in range(self.num_heads)]
        else:
            rates = [math.log(rate) if rate else -math.inf for rate in decays]
        self.register_buffer("log_decays", torch.tensor(rates, dtype=torch.float64))

    def _project_writes(
        self,
        tokens: Tensor,
        projections: "AttentionProjectionState",
        key: Tensor,
        value: Tensor,
    ) -> MatrixWrites:
        rates = self.log_decays.to(key.dtype).view(1, -1, 1)
        return MatrixWrites(key, value, rates.expand(1, -1, tokens.size(1)))
