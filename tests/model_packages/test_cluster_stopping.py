import pytest
import torch

from emperor.augmentations.adaptive_parameters import (
    AdaptiveLinearLayerConfig,
    OuterProductDynamicWeightConfig,
)
from emperor.layers import LayerStackConfig
from emperor.neuron import NeuronCluster
from model_runtime.runs import InvalidRunRequest, RunRequest, plan_runs
from models.catalog import discover_model_packages, model_package


def _small_backbone(family: str) -> dict[str, object]:
    if family == "transformer":
        return dict(
            model_dim=8,
            vocab_size=32,
            source_sequence_length=5,
            target_sequence_length=4,
            encoder_num_layers=1,
            decoder_num_layers=1,
            ff_stack_hidden_dim=8,
        )
    settings: dict[str, object] = dict(hidden_dim=8, stack_num_layers=1)
    if family == "bert":
        settings.update(input_dim=32, output_dim=32, sequence_length=5)
    if family in {"vit", "mlp_mixer"}:
        settings["image_patch_size"] = 14
    return settings


@pytest.mark.parametrize("adaptive", [False, True])
def test_act_uses_one_gate_and_no_ponder(adaptive: bool):
    from emperor.halting import AdaptiveComputationTimeConfig
    from models._projection_model import default_adaptive_projection

    package = model_package("linears/linear")
    assert package is not None
    settings: dict[str, object] = dict(
        hidden_dim=8,
        cluster_flag=True,
        cluster_halting_flag=True,
        cluster_halting_option="AdaptiveComputationTimeConfig",
    )
    projection = default_adaptive_projection(hidden_dim=7, num_layers=2)
    if adaptive:
        settings["cluster_halting_model_config"] = projection
    parsed = package.runtime_defaults_spec.parse_overrides(settings)
    model = package.build_model(package.build_configuration(config_overrides=parsed))
    cluster = next(m for m in model.modules() if isinstance(m, NeuronCluster))
    act = cluster.cfg.halting_config
    assert isinstance(act, AdaptiveComputationTimeConfig)
    assert act.ponder_cost_weight == 0.0
    assert act.halting_gate_config is not None
    assert act.halting_gate_config.output_dim == 1
    if adaptive:
        assert act.halting_gate_config.layer_config is not None
        assert act.halting_gate_config.layer_config.layer_model_config == projection
        assert projection.output_dim is None


@pytest.mark.parametrize(
    "option",
    ["AdaptiveComputationTimeConfig", "SoftHaltingConfig", "StickBreakingConfig"],
)
@pytest.mark.parametrize("adaptive", [False, True])
def test_scalar_and_two_logit_projections(option: str, adaptive: bool):
    from emperor.halting import AdaptiveComputationTimeConfig
    from emperor.linears import LinearLayerConfig

    package = model_package("linears/linear")
    assert package is not None
    settings: dict[str, object] = dict(
        hidden_dim=8,
        cluster_flag=True,
        cluster_halting_flag=True,
        cluster_halting_option=option,
        cluster_halting_model_option="ADAPTIVE_LINEAR" if adaptive else "LINEAR",
    )
    if adaptive:
        settings.update(
            cluster_halting_model_generator_width=6,
            cluster_halting_model_generator_depth=2,
        )
    spec = package.runtime_defaults_spec
    config = package.build_configuration(
        config_overrides=spec.parse_overrides(settings)
    )
    model = package.build_model(config).eval()
    with torch.no_grad():
        model(torch.randn(2, 1, 28, 28))
    halting = model.main_model.cluster.cfg.halting_config
    assert halting is not None and type(halting).__name__ == option
    assert halting.halting_gate_config is not None
    assert halting.halting_gate_config.layer_config is not None
    assert halting.halting_gate_config.output_dim == (
        1 if isinstance(halting, AdaptiveComputationTimeConfig) else 2
    )
    projection = halting.halting_gate_config.layer_config.layer_model_config
    assert isinstance(projection, LinearLayerConfig)
    template = halting.halting_gate_config
    custom = dict(
        hidden_dim=8,
        cluster_flag=True,
        cluster_halting_flag=True,
        cluster_halting_option=option,
        cluster_halting_model_config=template,
    )
    custom_config = package.build_configuration(
        config_overrides=spec.parse_overrides(custom)
    )
    custom_model = package.build_model(custom_config).eval()
    with torch.no_grad():
        custom_model(torch.randn(2, 1, 28, 28))
    assert (
        custom_model.main_model.cluster.cfg.halting_config.halting_gate_config
        == template
    )
    if not adaptive:
        assert type(projection) is LinearLayerConfig
        return
    assert isinstance(projection, AdaptiveLinearLayerConfig)
    assert projection.adaptive_augmentation_config is not None
    weights = projection.adaptive_augmentation_config.weight_config
    assert isinstance(weights, OuterProductDynamicWeightConfig)
    assert not weights.share_generator_flag
    assert isinstance(weights.model_config, LayerStackConfig)
    assert weights.model_config.hidden_dim == 6
    assert weights.model_config.num_layers == 2


@pytest.mark.parametrize(
    "invalid",
    [
        {"cluster_halting_ponder_cost_weight": 1.0},
        {"cluster_halting_output_dim": 2},
        {"cluster_halting_dropout": 0.1},
        {"cluster_halting_model_generator_depth": 0},
        {"cluster_halting_flag": False},
    ],
)
def test_act_preflight_rejects_incompatible_settings(invalid: dict[str, object]):
    package = model_package("linears/linear")
    assert package is not None
    settings = {
        "cluster_flag": True,
        "cluster_halting_flag": True,
        "cluster_halting_option": "AdaptiveComputationTimeConfig",
        **invalid,
    }
    with pytest.raises(InvalidRunRequest):
        plan_runs(
            package,
            RunRequest(presets=("baseline",), datasets=("Mnist",), overrides=settings),
        )


@pytest.mark.parametrize("inner", [True, False])
@pytest.mark.parametrize("weight", [None, 0.0, 0.125, 1.0])
def test_act_ponder_override_presence(inner: bool, weight: float | None) -> None:
    from emperor.halting import AdaptiveComputationTimeConfig

    package = model_package("vit/expert_linear_adaptive")
    assert package is not None
    if inner:
        settings: dict[str, object] = dict(
            recurrent_flag=True,
            recurrent_stack_halting_flag=True,
            recurrent_halting_option="AdaptiveComputationTimeConfig",
        )
        key = "recurrent_ponder_cost_weight"
    else:
        settings = dict(
            cluster_flag=True,
            cluster_routing_mode="LEARNED",
            cluster_halting_flag=True,
            cluster_halting_option="AdaptiveComputationTimeConfig",
        )
        key = "cluster_halting_ponder_cost_weight"
    settings.update(_small_backbone("vit"))
    if weight is not None:
        settings[key] = weight
    request = RunRequest(presets=("baseline",), datasets=("Mnist",), overrides=settings)
    spec = package.runtime_defaults_spec
    if weight:
        with pytest.raises(InvalidRunRequest, match="ponder"):
            plan_runs(package, request)
        with pytest.raises(ValueError, match="ponder"):
            package.build_configuration(config_overrides=spec.parse_overrides(settings))
        return
    plan = plan_runs(package, request)
    assert (key.upper() in plan.runs[0].overrides) == (weight is not None)
    model = package.build_model(
        package.build_configuration(config_overrides=spec.parse_overrides(settings))
    )
    gates = [
        gate
        for m in model.modules()
        if isinstance(gate := getattr(m, "cfg", None), AdaptiveComputationTimeConfig)
    ]
    assert gates and all(gate.ponder_cost_weight == 0.0 for gate in gates)
    assert spec.current_value(key.upper()) == 1.0


@pytest.mark.parametrize("clustered", [False, True])
def test_inner_act_for_transformer_and_parametric_packages(clustered: bool):
    from emperor.halting import AdaptiveComputationTime

    total = 0
    for package in discover_model_packages():
        family = package.identity.model_type
        if family not in {"transformer", "parametric"}:
            continue
        spec = package.runtime_defaults_spec
        settings = dict(
            _small_backbone(family),
            recurrent_flag=True,
            recurrent_stack_halting_flag=True,
            recurrent_halting_option="AdaptiveComputationTimeConfig",
            recurrent_halting_threshold=0.99,
            cluster_flag=clustered,
        )
        if clustered and family == "transformer":
            settings["cluster_routing_mode"] = "LEARNED"
        typed = spec.parse_overrides(settings)
        cfg = package.build_configuration(config_overrides=typed)
        model = package.build_model(cfg).eval()
        gates = [m for m in model.modules() if isinstance(m, AdaptiveComputationTime)]
        assert gates and all(gate.cfg.ponder_cost_weight == 0.0 for gate in gates)
        with torch.no_grad():
            if family == "transformer":
                model(
                    torch.tensor([[2, 3, 4], [2, 3, 5]]),
                    torch.tensor([[2, 3, 0], [2, 3, 4]]),
                )
            else:
                model(torch.randn(2, 1, 28, 28))
        total += 1
    assert total == 7


def test_transformer_stack_act_in_encoder_and_decoder():
    from emperor.halting import AdaptiveComputationTime

    for package in discover_model_packages():
        if package.identity.model_type != "transformer":
            continue
        spec = package.runtime_defaults_spec
        settings = dict(
            _small_backbone("transformer"),
            stack_halting_flag=True,
            halting_option="AdaptiveComputationTimeConfig",
            halting_threshold=0.99,
            encoder_num_layers=2,
            decoder_num_layers=2,
        )
        cfg = package.build_configuration(
            config_overrides=spec.parse_overrides(settings)
        )
        model = package.build_model(cfg).eval()
        assert sum(isinstance(m, AdaptiveComputationTime) for m in model.modules()) >= 2
        with torch.no_grad():
            model(
                torch.tensor([[2, 3, 4], [2, 3, 5]]),
                torch.tensor([[2, 3, 0], [2, 3, 4]]),
            )


def test_recurrent_act_is_available_in_explicit_search():
    from model_runtime.runs import SearchAxisSelection, SearchSpec

    for key in ("parametric/parametric_matrix", "transformer/linear"):
        package = model_package(key)
        assert package is not None
        options = (
            "StickBreakingConfig",
            "SoftHaltingConfig",
            "AdaptiveComputationTimeConfig",
        )
        plan = plan_runs(
            package,
            RunRequest(
                presets=(package.preset_name(package.default_preset),),
                datasets=(package.resolve_dataset(None).__name__,),
                overrides={
                    "recurrent_flag": True,
                    "recurrent_stack_halting_flag": True,
                    "recurrent_halting_threshold": 0.99,
                },
                search=SearchSpec(
                    mode="grid",
                    axes=(
                        SearchAxisSelection(
                            key="RECURRENT_HALTING_OPTION", values=options
                        ),
                    ),
                ),
            ),
        )
        assert (
            tuple(r.overrides["RECURRENT_HALTING_OPTION"] for r in plan.runs) == options
        )


def test_transformer_act_requires_threshold_before_launch():
    package = model_package("transformer/linear")
    assert package is not None
    with pytest.raises(InvalidRunRequest, match="threshold"):
        plan_runs(
            package,
            RunRequest(
                presets=("baseline",),
                datasets=(package.resolve_dataset(None).__name__,),
                overrides={
                    "recurrent_flag": True,
                    "recurrent_stack_halting_flag": True,
                    "recurrent_halting_option": "AdaptiveComputationTimeConfig",
                },
            ),
        )


def test_transformer_omitted_act_threshold_in_cli(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from models.inspection_cli import run_inspection

    args = "--model-type transformer --model linear --preset baseline --recurrent-flag true --recurrent-stack-halting-flag true --recurrent-halting-option AdaptiveComputationTimeConfig".split()
    assert run_inspection(args) == 1
    assert "explicit halting threshold" in capsys.readouterr().err
