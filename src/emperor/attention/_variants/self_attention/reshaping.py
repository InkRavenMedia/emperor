from emperor.attention._config import SelfAttentionConfig
from emperor.attention._ops.reshaping import AttentionReshaper


class SelfAttentionReshaper(AttentionReshaper):
    """Split projected sources into their physical heads without KV repetition."""

    def __init__(self, cfg: SelfAttentionConfig) -> None:
        super().__init__(cfg)
        self.source_heads = cfg.num_key_value_heads or self.num_heads

    def _projection_branch_counts(self, batch_size: int) -> tuple[int, int]:
        return batch_size * self.num_heads, batch_size * self.source_heads
