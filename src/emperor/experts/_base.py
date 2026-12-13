"""Configuration resolution shared by all mixture implementations."""

from typing import cast

from emperor.experts._config import MixtureOfExpertsConfig
from emperor.experts._validation.mixture import MixtureOfExpertsValidator
from emperor.nn import Module


class MixtureOfExperts(Module):
    VALIDATOR = MixtureOfExpertsValidator

    def __init__(
        self,
        cfg: MixtureOfExpertsConfig,
        overrides: MixtureOfExpertsConfig | None = None,
    ) -> None:
        self.VALIDATOR.validate_config_type(cfg)
        self.VALIDATOR.validate_overrides_type(overrides)
        super().__init__()
        self.cfg = cast(MixtureOfExpertsConfig, self._override_config(cfg, overrides))
        self.VALIDATOR.validate(self)
        self.input_dim = cast(int, self.cfg.input_dim)
        self.output_dim = cast(int, self.cfg.output_dim)
        self.num_experts = cast(int, self.cfg.num_experts)
