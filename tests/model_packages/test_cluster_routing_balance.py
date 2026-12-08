from dataclasses import replace

import pytest

from models.catalog import model_package
from tests.model_packages.test_soft_moe_cli import cli_values


@pytest.mark.parametrize(
    "name",
    (
        "linears/linear",
        "linears/linear_adaptive",
        "experts/linear",
        "experts/linear_adaptive",
    ),
)
def test_routing_balance_cli_reaches_shared_neuron_clusters(name):
    package = model_package(name)
    assert (
        package.runtime_defaults_spec.current_value(
            "CLUSTER_ROUTING_BALANCE_LOSS_WEIGHT"
        )
        == 0.0
    )
    options = cli_values(
        package,
        [
            "--cluster-flag",
            "true",
            "--cluster-routing-balance-loss-weight",
            "0.025",
            "--cluster-beam-width",
            "2",
        ],
    )
    configuration = package.build_configuration(config_overrides=options)
    cluster = configuration.experiment_config.model_config.cluster_config
    assert cluster.beam_width == 2
    assert cluster.routing_balance_loss_weight == 0.025


def test_hierarchical_terminal_accepts_zero_balance_and_rejects_positive_weight():
    package = model_package("linears/linear")
    tree = cli_values(
        package,
        [
            "--cluster-flag",
            "true",
            "--cluster-terminal-routing-tree-depth",
            "TWO",
            "--cluster-terminal-routing-tree-level-1-branch-count",
            "2",
            "--cluster-terminal-routing-tree-level-1-top-k",
            "1",
            "--cluster-routing-balance-loss-weight",
            "0",
        ],
    )
    configuration = package.build_configuration(config_overrides=tree)
    cluster = package.build_model(configuration).main_model.cluster
    assert next(iter(cluster.cluster.values())).terminal.routing_tree_config is not None
    with pytest.raises(ValueError, match="requires a flat terminal router"):
        replace(cluster.cfg, routing_balance_loss_weight=0.025).build()
    with pytest.raises(ValueError, match="requires a flat terminal router"):
        package.build_configuration(
            config_overrides={**tree, "cluster_routing_balance_loss_weight": 0.025}
        )
