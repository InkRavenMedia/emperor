import pytest

from models.catalog import discover_model_packages
from models.experiment_cli_parser import get_experiment_parser


@pytest.mark.parametrize(
    "package",
    discover_model_packages(),
    ids=lambda package: package.catalog_key,
)
def test_regular_model_packages_expose_optional_neuron_clustering(package):
    parser = get_experiment_parser(package)
    preset = package.preset_name(package.default_preset)
    parser.parse_args(["--preset", preset, "--cluster-flag", "true"])
    assert package.runtime_defaults_spec.current_value("CLUSTER_FLAG") is False
    assert package.resolve_monitors(["neuron_cluster"])

    flags = {flag for action in parser._actions for flag in action.option_strings}
    learned_controls = {
        "--cluster-beam-width",
        "--cluster-terminal-routing-tree-depth",
        "--cluster-terminal-router-model-config",
        "--cluster-entry-router-model-config",
        "--cluster-growth-local-maturity-flag",
        "--cluster-max-total-growths",
        "--cluster-halting-option",
    }
    if package.identity.model_type == "gpt":
        assert learned_controls.isdisjoint(flags)
    else:
        assert learned_controls <= flags
