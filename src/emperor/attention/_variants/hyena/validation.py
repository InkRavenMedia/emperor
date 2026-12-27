from typing import TYPE_CHECKING, cast

from emperor._validation import ConfigurationVisit
from emperor.attention._token_validation import LearnedTokenMixerValidator

if TYPE_CHECKING:
    from emperor.attention._config import HyenaMixerConfig
    from emperor.attention._token_mixer import TokenMixer


class HyenaMixerValidator(LearnedTokenMixerValidator):
    PROJECTION_ROLES: tuple[str, ...] = ("input", "filter", "output")
    OPTIONAL_FIELDS = LearnedTokenMixerValidator.OPTIONAL_FIELDS | {
        "filter_model_config",
        "hidden_dim",
        "filter_dim",
        "order",
        "kernel_size",
    }

    @classmethod
    def validate(cls, model: "TokenMixer") -> None:
        cfg = cast("HyenaMixerConfig", model.cfg)
        for name, value in (
            ("hidden_dim", cfg.hidden_dim),
            ("filter_dim", cfg.filter_dim),
            ("kernel_size", cfg.kernel_size),
        ):
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f"{name} must be a positive integer.")
        if cfg.order is not None and (type(cfg.order) is not int or cfg.order < 2):
            raise ValueError("order must be an integer of at least two.")
        super().validate(model)
        if not model.causal_attention_mask_flag:
            raise ValueError("Hyena requires causal_attention_mask_flag=True.")
        cls.validate_filter(cfg)

    @staticmethod
    def validate_filter(cfg: "HyenaMixerConfig") -> None:
        from emperor.sampler import SamplerConfig

        # A filter is shared by the batch. Stateful lag routing would change
        # subsequent calls according to the lengths seen in earlier batches.
        path = f"{type(cfg).__name__}.{cfg.projection_field('filter')}"
        for visit in ConfigurationVisit.walk(cfg.projection_template("filter"), path):
            if (
                isinstance(visit.config, SamplerConfig)
                and visit.config.has_routing_policy
            ):
                raise ValueError(
                    f"{visit.path} requires stateless routing for the Hyena filter."
                )
