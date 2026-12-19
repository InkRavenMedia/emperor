"""Private mixture-of-experts layer validation."""

from typing import TYPE_CHECKING

from emperor.compression import CompressionAxisOptions, CompressionConfig
from emperor.experts._config import (
    MixtureOfExpertsLayerConfig,
    TokenMixtureOfExpertsConfig,
)
from emperor.experts._options import RoutingInitializationMode
from emperor.experts._token import TokenMixtureOfExperts
from emperor.layers import Layer

if TYPE_CHECKING:
    from torch import Tensor

    from emperor.experts._layers.layer import MixtureOfExpertsLayer


class MixtureOfExpertsLayerValidator(Layer.VALIDATOR):
    """Validate the row count promised by the configured routing mode."""

    @staticmethod
    def validate_compression(
        config: MixtureOfExpertsLayerConfig, compression: CompressionConfig
    ) -> None:
        mixture = config.layer_model_config
        if not isinstance(mixture, TokenMixtureOfExpertsConfig):
            return
        if compression.axis is not CompressionAxisOptions.FEATURE:
            raise ValueError("Flat token mixtures require FEATURE compression.")
        if mixture.routing_initialization_mode is not RoutingInitializationMode.LAYER:
            raise ValueError(
                "Compressed expert layers require routing_initialization_mode=LAYER "
                "so routes are computed on the compressed features."
            )
        if mixture.compute_expert_mixture_flag is False and mixture.routing_width != 1:
            raise ValueError("Compression requires one output row per input row.")

    @staticmethod
    def validate_output_rows(
        layer: "MixtureOfExpertsLayer",
        main_model_input: "Tensor",
        output: "Tensor",
    ) -> None:
        model = layer.model
        if (
            isinstance(model, TokenMixtureOfExperts)
            and not model.compute_expert_mixture_flag
            and model.top_k != 1
        ):
            return
        expected_rows = main_model_input.size(0)
        if output.dim() == 0 or output.size(0) != expected_rows:
            raise ValueError(
                "MixtureOfExpertsLayer did not restore one output row per input: "
                f"expected {expected_rows}, received shape {tuple(output.shape)}."
            )
