import pytest

from emperor.neuron import NeuronCluster
from emperor.sampler import SignBalanceConfig
from model_packages.test_cluster_local_learning import _small_backbone
from models.catalog import discover_model_packages


def test_sign_all_cluster_packages():
    count = 0
    for package in discover_model_packages():
        spec = package.runtime_defaults_spec
        if "FEEDBACK_OPTION" not in spec.supported_keys:
            assert "CLUSTER_TERMINAL_BALANCING_OPTION" not in spec.supported_keys
            continue
        settings = dict(
            _small_backbone(package.identity.model_type),
            cluster_flag=True,
            cluster_terminal_top_k=3,
            cluster_entry_top_k=1,
            cluster_terminal_balancing_option="SIGN",
            cluster_terminal_balancing_gain=0.0,
        )
        if "CLUSTER_ROUTING_MODE" in spec.supported_keys:
            settings["cluster_routing_mode"] = "LEARNED"
        config = package.build_configuration(
            config_overrides=spec.parse_overrides(settings)
        )
        model = package.build_model(config)
        cluster = next(
            child for child in model.modules() if isinstance(child, NeuronCluster)
        )
        sampler = cluster.cfg.neuron_config.terminal_config.sampler_config
        assert sampler.balancing_config == SignBalanceConfig(gain=0.0)
        assert sampler.top_k == 3
        assert cluster.entry_sampler.sampler_config.top_k == 1
        assert cluster.entry_sampler.sampler_config.balancing_config is None
        count += 1
    assert count == 23


@pytest.mark.parametrize("router_option", ["BRANCH", None])
@pytest.mark.parametrize("bias", [False, True])
def test_configured_projection_and_nested_options(router_option, bias):
    import torch

    from models._projection_model import default_adaptive_projection
    from models.catalog import model_package

    package = model_package("linears/linear")
    projection = default_adaptive_projection(
        hidden_dim=11, num_layers=2, bias_flag=bias
    )
    if not bias:
        projection.adaptive_augmentation_config.weight_config.share_generator_flag = (
            False
        )
    options = dict(
        hidden_dim=8,
        cluster_flag=True,
        cluster_terminal_top_k=3,
        cluster_entry_top_k=1,
        cluster_terminal_router_model_config=projection,
    )
    if router_option:
        options["cluster_terminal_router_option"] = router_option
    else:
        options["cluster_terminal_balancing_option"] = "SIGN"
    parsed = package.runtime_defaults_spec.parse_overrides(options)
    model = package.build_model(package.build_configuration(config_overrides=parsed))
    cluster = next(
        child for child in model.modules() if isinstance(child, NeuronCluster)
    )
    terminal = next(iter(cluster.cluster.values())).terminal
    assert isinstance(terminal.sampler.router.model, projection.registry_owner())
    assert (
        terminal.sampler.router.model.cfg.adaptive_augmentation_config
        == projection.adaptive_augmentation_config
    )
    assert projection.output_dim is None
    x = torch.randn(4, terminal.input_dim, requires_grad=True)
    gates = terminal(x)[1]
    gates[:, 0].sum().backward()
    assert x.grad is not None and x.grad.isfinite().all() and x.grad.abs().sum() > 0
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in terminal.sampler.router.model.parameters()
    )


@pytest.mark.parametrize(
    "invalid",
    [
        {"cluster_terminal_sampler_switch_loss_weight": 0.2},
        {"cluster_routing_balance_loss_weight": 0.2},
        {"cluster_terminal_balancing_gain": -1.0},
        {"cluster_terminal_selection_option": "PRICE"},
        {
            "cluster_terminal_balancing_option": "EXACT",
            "cluster_terminal_sampler_normalize_probabilities_flag": True,
        },
        {"cluster_entry_top_k": 0},
        {"cluster_terminal_top_k": 28},
    ],
)
def test_planning_rejects_unsupported_routing(invalid):
    from model_runtime.runs import InvalidRunRequest, RunRequest, plan_runs
    from models.catalog import model_package

    package = model_package("linears/linear")
    request = RunRequest(
        presets=("baseline",),
        datasets=(package.resolve_dataset(None).__name__,),
        overrides={
            "cluster_flag": True,
            "cluster_terminal_balancing_option": "SIGN",
            **invalid,
        },
    )
    with pytest.raises(InvalidRunRequest):
        plan_runs(package, request)


def test_exact_does_not_change_entry_normalization():
    from models.catalog import model_package

    package = model_package("linears/linear")
    parsed = package.runtime_defaults_spec.parse_overrides(
        dict(
            cluster_flag=True,
            cluster_x_axis_total_neurons=3,
            cluster_terminal_top_k=3,
            cluster_terminal_balancing_option="EXACT",
        )
    )
    model = package.build_model(package.build_configuration(config_overrides=parsed))
    cluster = next(
        child for child in model.modules() if isinstance(child, NeuronCluster)
    )
    assert cluster.entry_sampler_config.normalize_probabilities_flag is True
    assert (
        cluster.cfg.neuron_config.terminal_config.sampler_config.normalize_probabilities_flag
        is False
    )
