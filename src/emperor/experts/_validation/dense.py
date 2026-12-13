"""Dense token probabilities always follow the bank's expert order."""

from torch import Tensor

from emperor.experts._config import DenseMixtureOfExpertsConfig
from emperor.experts._validation.token import TokenMixtureOfExpertsValidator


class DenseMixtureOfExpertsValidator(
    TokenMixtureOfExpertsValidator[DenseMixtureOfExpertsConfig]
):
    CONFIG_TYPE = DenseMixtureOfExpertsConfig

    @staticmethod
    def validate_external_indices(indices: Tensor | None) -> None:
        if indices is not None:
            raise ValueError(
                "Input Error: 'indices' must be None for dense MixtureOfExperts routing."
            )
