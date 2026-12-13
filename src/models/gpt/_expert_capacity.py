"""GPT can constrain sparse feed-forward experts independently of attention."""

from emperor.experts import (
    MixtureOfExpertsModelConfig,
    SparseTopKMixtureOfExpertsConfig,
)


def apply_feed_forward_capacity(
    model: MixtureOfExpertsModelConfig, capacity_factor: float | None
) -> None:
    """Apply an override only to the newly built decoder feed-forward stack.

    The causal attention guard covers the attention layer. A capacity limit on
    the feed-forward stack can still make its routing depend on other tokens.
    """
    if capacity_factor is None:
        return
    stack = model.stack_config
    if stack is None or stack.layer_config is None:
        raise ValueError("Expected a complete feed-forward expert stack.")
    experts = stack.layer_config.layer_model_config
    if not isinstance(experts, SparseTopKMixtureOfExpertsConfig):
        raise ValueError("feed_forward_capacity_factor requires sparse Top-K experts.")
    experts.capacity_factor = capacity_factor
