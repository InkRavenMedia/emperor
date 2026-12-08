import unittest

from emperor.neuron import TerminalRoutingTreeDepthOptions
from models.catalog import model_package

CLUSTER_PACKAGES = (
    "linears/linear",
    "linears/linear_adaptive",
    "experts/linear",
    "experts/linear_adaptive",
)


def build_cluster_model_config(package_name: str, values=None):
    package = model_package(package_name)
    assert package is not None
    return package.build_configuration(
        config_overrides={"cluster_flag": True, **(values or {})}
    )


class TestNeuronTerminalRoutingTreeRuntime(unittest.TestCase):
    @staticmethod
    def terminal_config(model_config):
        return model_config.experiment_config.model_config.cluster_config.neuron_config.terminal_config

    def test_all_packages_default_to_the_flat_terminal(self) -> None:
        for package_name in CLUSTER_PACKAGES:
            with self.subTest(package=package_name):
                model_config = build_cluster_model_config(package_name)
                self.assertIsNone(
                    self.terminal_config(model_config).routing_tree_config
                )

    def test_terminal_top_k_is_bounded_by_available_connections(self) -> None:
        for package_name in CLUSTER_PACKAGES:
            with self.subTest(package=package_name):
                configuration = build_cluster_model_config(
                    package_name, {"cluster_terminal_top_k": 29}
                )
                sampler = self.terminal_config(configuration).sampler_config
                self.assertEqual(sampler.top_k, 27)
                self.assertEqual(sampler.num_experts, 27)

    def test_all_packages_build_depth_two_and_three_core_configs(self) -> None:
        configurations = (
            (
                {
                    "cluster_terminal_routing_tree_depth": (
                        TerminalRoutingTreeDepthOptions.TWO
                    ),
                    "cluster_terminal_routing_tree_level_1_branch_count": 4,
                    "cluster_terminal_routing_tree_level_1_top_k": 2,
                },
                (4,),
                (2,),
            ),
            (
                {
                    "cluster_terminal_routing_tree_depth": (
                        TerminalRoutingTreeDepthOptions.THREE
                    ),
                    "cluster_terminal_routing_tree_level_1_branch_count": 2,
                    "cluster_terminal_routing_tree_level_1_top_k": 2,
                    "cluster_terminal_routing_tree_level_2_branch_count": 2,
                    "cluster_terminal_routing_tree_level_2_top_k": 1,
                },
                (2, 2),
                (2, 1),
            ),
        )
        for package_name in CLUSTER_PACKAGES:
            for values, expected_branch_counts, expected_top_k in configurations:
                with self.subTest(package=package_name, values=values):
                    model_config = build_cluster_model_config(package_name, values)
                    tree_config = self.terminal_config(model_config).routing_tree_config
                    self.assertEqual(
                        tree_config.direction_branch_counts,
                        expected_branch_counts,
                    )
                    self.assertEqual(tree_config.direction_top_k, expected_top_k)
                    self.assertIsNone(tree_config.direction_sampler_config)

    def test_all_packages_reject_partial_or_extraneous_level_settings(self) -> None:
        invalid_values = (
            {"cluster_terminal_routing_tree_level_1_branch_count": 4},
            {
                "cluster_terminal_routing_tree_depth": (
                    TerminalRoutingTreeDepthOptions.TWO
                ),
                "cluster_terminal_routing_tree_level_1_branch_count": 4,
            },
            {
                "cluster_terminal_routing_tree_depth": (
                    TerminalRoutingTreeDepthOptions.TWO
                ),
                "cluster_terminal_routing_tree_level_1_branch_count": 4,
                "cluster_terminal_routing_tree_level_1_top_k": 1,
                "cluster_terminal_routing_tree_level_2_branch_count": 2,
            },
            {
                "cluster_terminal_routing_tree_depth": (
                    TerminalRoutingTreeDepthOptions.THREE
                ),
                "cluster_terminal_routing_tree_level_1_branch_count": 2,
                "cluster_terminal_routing_tree_level_1_top_k": 1,
            },
        )
        for package_name in CLUSTER_PACKAGES:
            for values in invalid_values:
                with self.subTest(package=package_name, values=values):
                    with self.assertRaises(ValueError):
                        build_cluster_model_config(package_name, values)


if __name__ == "__main__":
    unittest.main()
