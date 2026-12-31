"""Routing controls requiring duplicate checks or full run validation."""

from collections.abc import Iterable

from model_runtime.packages.configuration import normalize_key

UNIQUE_ROUTING_FIELDS = (
    "cluster_regions",
    "decoder_token_kl_threshold",
    "cluster_nucleus_acceleration_threshold",
    "cluster_halting_",
    "cluster_residual_query_",
    "recurrent_halting_",
    "residual_query_",
    "cluster_stopping_",
)

ROUTING_FIELDS = (
    *UNIQUE_ROUTING_FIELDS,
    "cluster_entry_top_k",
    "cluster_entry_router_model_config",
    "cluster_terminal_router_model_config",
    "cluster_terminal_centroid_",
    "cluster_terminal_router_option",
    "cluster_terminal_transport_",
    "cluster_terminal_selection_",
    "cluster_terminal_price_",
    "cluster_terminal_balancing_",
    "cluster_terminal_derivative_gain",
    "cluster_terminal_histogram_bins",
    "cluster_terminal_square_root",
)


def requires_configuration_validation(overrides: Iterable[str]) -> bool:
    return any(
        "sequence_expansion_" in key
        or key == "continuation_length"
        or key.startswith(ROUTING_FIELDS)
        or key.endswith(("halting_option", "gate_composition_option"))
        for key in map(normalize_key, overrides)
    )
