import pytest
import torch

from emperor.augmentations.adaptive_parameters import (
    AdaptiveLinearLayerConfig,
    OuterProductDynamicWeightConfig,
)
from emperor.halting import ConfidenceStabilityConfig
from emperor.layers import LayerStackConfig, RecurrentCompositionConfig
from emperor.neuron import NeuronCluster
from model_runtime.inspection import InspectionRequest, inspect_model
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


def test_confidence_stability_in_image_packages():
    count = 0
    for package in discover_model_packages():
        spec = package.runtime_defaults_spec
        if package.identity.model_type in {"gpt", "bert", "transformer"}:
            assert "CLUSTER_STOPPING_OPTION" not in spec.supported_keys
            continue
        settings: dict[str, object] = dict(
            _small_backbone(package.identity.model_type),
            cluster_flag=True,
            cluster_stopping_option="CONFIDENCE_STABILITY",
            cluster_stopping_entropy_threshold=0.0,
            cluster_stopping_kl_threshold=0.02,
            cluster_stopping_min_steps=2,
        )
        if "CLUSTER_ROUTING_MODE" in spec.supported_keys:
            settings["cluster_routing_mode"] = "LEARNED"
        parsed = spec.parse_overrides(settings)
        config = package.build_configuration(config_overrides=parsed)
        model = package.build_model(config).eval()
        cluster = next(m for m in model.modules() if isinstance(m, NeuronCluster))
        assert cluster.cfg.stopping_config == ConfidenceStabilityConfig(
            entropy_threshold=0.0, kl_threshold=0.02, min_steps=2
        )
        assert cluster.cfg.halting_config is None
        with torch.no_grad():
            model(torch.randn(2, 1, 28, 28))
        count += 1
    assert count == 15


@pytest.mark.parametrize(
    "invalid",
    [
        {"cluster_flag": False},
        {"cluster_halting_flag": True},
        {"cluster_stopping_kl_threshold": -0.5},
        {"cluster_beam_width": 2},
        {"feedback_option": "ALL", "local_learning_readiness_flag": True},
        {"cluster_stopping_option": None, "cluster_stopping_kl_threshold": 0.0},
    ],
)
def test_preflight_rejects_stale_stopping(invalid: dict[str, object]):
    package = model_package("linears/linear")
    assert package is not None
    overrides = {
        "cluster_flag": True,
        "cluster_stopping_option": "CONFIDENCE_STABILITY",
        **invalid,
    }
    with pytest.raises(InvalidRunRequest):
        plan_runs(
            package,
            RunRequest(presets=("baseline",), datasets=("Mnist",), overrides=overrides),
        )


def test_prediction_rejects_reconstruction_task():
    package = model_package("vit/expert_linear_adaptive")
    assert package is not None
    with pytest.raises(InvalidRunRequest, match="classification"):
        plan_runs(
            package,
            RunRequest(
                presets=("baseline",),
                datasets=(),
                experiment_task="image-classification-reconstruction",
                overrides={
                    "cluster_flag": True,
                    "cluster_routing_mode": "LEARNED",
                    "cluster_stopping_option": "CONFIDENCE_STABILITY",
                },
            ),
        )


def test_nucleus_acceleration_and_outer_predictions():
    from emperor.halting import AccelerationConfig

    for package in discover_model_packages():
        spec = package.runtime_defaults_spec
        if package.identity.model_type == "gpt":
            assert "CLUSTER_NUCLEUS_ACCELERATION_THRESHOLD" not in spec.supported_keys
            continue
        settings: dict[str, object] = dict(
            _small_backbone(package.identity.model_type),
            cluster_flag=True,
            recurrent_flag=True,
            cluster_nucleus_acceleration_threshold=0.25,
        )
        if "CLUSTER_ROUTING_MODE" in spec.supported_keys:
            settings["cluster_routing_mode"] = "LEARNED"
        if "CLUSTER_STOPPING_OPTION" in spec.supported_keys:
            settings["cluster_stopping_option"] = "CONFIDENCE_STABILITY"
        config = package.build_configuration(
            config_overrides=spec.parse_overrides(settings)
        )
        model = package.build_model(config).eval()
        cluster = next(m for m in model.modules() if isinstance(m, NeuronCluster))
        neuron = cluster.cfg.neuron_config
        assert neuron is not None and neuron.nucleus_config is not None
        encoder = neuron.nucleus_config.model_config
        if "CLUSTER_ROUTING_MODE" not in spec.supported_keys:
            encoder = getattr(encoder, "model_config", None)
        assert isinstance(encoder, RecurrentCompositionConfig)
        assert encoder.stopping_config == AccelerationConfig(0.25)
        if "CLUSTER_STOPPING_OPTION" in spec.supported_keys:
            assert cluster.cfg.stopping_config == ConfidenceStabilityConfig()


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


def test_prediction_cli_and_explicit_search():
    from emperor.halting import RavenConfig
    from model_runtime.runs import SearchAxisSelection, SearchSpec
    from tests.model_packages.test_soft_moe_cli import cli_values

    package = model_package("linears/linear")
    assert package is not None
    parsed = cli_values(
        package, ["--cluster-flag", "true", "--cluster-stopping-option", "RAVEN"]
    )
    cfg = package.build_configuration(config_overrides=parsed)
    cluster = package.build_model(cfg).main_model.cluster
    assert cluster.cfg.stopping_config == RavenConfig()
    planned = plan_runs(
        package,
        RunRequest(
            presets=("baseline",),
            datasets=("Mnist",),
            overrides={"cluster_flag": True},
            search=SearchSpec(
                mode="grid",
                axes=(
                    SearchAxisSelection(
                        key="CLUSTER_STOPPING_OPTION",
                        values=("CONFIDENCE_STABILITY", "RAVEN"),
                    ),
                ),
            ),
        ),
    )
    assert [r.overrides["CLUSTER_STOPPING_OPTION"] for r in planned.runs] == [
        "CONFIDENCE_STABILITY",
        "RAVEN",
    ]


def test_cate_package_uses_zero_and_defaults():
    from emperor.halting import CATEConfig

    package = model_package("linears/linear")
    assert package is not None
    parsed = package.runtime_defaults_spec.parse_overrides(
        dict(
            cluster_flag=True,
            cluster_stopping_option="CATE",
            cluster_stopping_agreement_steps=2,
            cluster_stopping_discount=0.0,
        )
    )
    cluster = package.build_model(
        package.build_configuration(config_overrides=parsed)
    ).main_model.cluster
    assert cluster.cfg.stopping_config == CATEConfig(agreement_steps=2, discount=0.0)


def test_dynamic_confidence_requires_explicit_choices():
    from emperor.halting import DynamicConfidenceConfig

    package = model_package("linears/linear")
    assert package is not None
    overrides = dict(cluster_flag=True, cluster_stopping_option="DYNAMIC_CONFIDENCE")
    with pytest.raises(InvalidRunRequest, match="scale"):
        plan_runs(
            package,
            RunRequest(presets=("baseline",), datasets=("Mnist",), overrides=overrides),
        )
    parsed = package.runtime_defaults_spec.parse_overrides(
        dict(
            **overrides,
            cluster_stopping_scale=2,
            cluster_stopping_threshold=0.8,
        )
    )
    cluster = package.build_model(
        package.build_configuration(config_overrides=parsed)
    ).main_model.cluster
    assert cluster.cfg.stopping_config == DynamicConfidenceConfig(
        scale=2, threshold=0.8
    )


def test_answer_convergence_preserves_requested_window():
    package = model_package("linears/linear")
    assert package is not None
    parsed = package.runtime_defaults_spec.parse_overrides(
        dict(
            cluster_flag=True,
            cluster_stopping_option="ANSWER_CONVERGENCE",
            cluster_stopping_window=4,
            cluster_stopping_js_threshold=0.0,
        )
    )
    from emperor.halting import AnswerConvergenceConfig

    cluster = package.build_model(
        package.build_configuration(config_overrides=parsed)
    ).main_model.cluster
    assert cluster.cfg.stopping_config == AnswerConvergenceConfig(
        window=4, js_threshold=0.0
    )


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


@pytest.mark.parametrize("model", ["gpt/linear", "transformer/linear"])
def test_decoder_token_preflight_requires_recurrence(model: str):
    package = model_package(model)
    assert package is not None
    with pytest.raises(InvalidRunRequest, match="recurrent decoder"):
        plan_runs(
            package,
            RunRequest(
                presets=("baseline",),
                datasets=(package.resolve_dataset(None).__name__,),
                overrides={"recurrent_flag": False, "decoder_token_kl_threshold": 0.05},
            ),
        )


def test_continuous_stability_for_masked_reconstruction_packages():
    from emperor.experiments import ExperimentTask

    task = ExperimentTask.MASKED_IMAGE_PRETRAINING
    count = 0
    for package in discover_model_packages():
        if task not in package.dataset_metadata:
            continue
        spec = package.runtime_defaults_spec
        settings: dict[str, object] = dict(
            _small_backbone(package.identity.model_type),
            cluster_flag=True,
            cluster_stopping_option="CONTINUOUS_STABILITY",
            cluster_stopping_distance_threshold=0.002,
        )
        if "CLUSTER_ROUTING_MODE" in spec.supported_keys:
            settings["cluster_routing_mode"] = "LEARNED"
        parsed = spec.parse_overrides(settings)
        with pytest.raises(ValueError, match="masked-image-pretraining"):
            package.build_configuration(config_overrides=parsed)
        cfg = package.build_configuration(
            dataset=package.resolve_dataset("Mnist", task),
            experiment_task=task,
            config_overrides=parsed,
        )
        model = package.build_model(cfg).eval()
        cluster = next(m for m in model.modules() if isinstance(m, NeuronCluster))
        from emperor.halting import ContinuousStabilityConfig

        assert cluster.cfg.stopping_config == ContinuousStabilityConfig(
            distance_threshold=0.002
        )
        count += 1
    assert count == 15


def test_recurrent_stopping_is_visible_in_inspection():
    package = model_package("linears/linear")
    assert package is not None
    inspected = inspect_model(
        package,
        InspectionRequest(
            preset="baseline",
            overrides=dict(
                cluster_flag=True,
                recurrent_flag=True,
                cluster_nucleus_acceleration_threshold=0.01,
                cluster_stopping_option="RAVEN",
            ),
        ),
    )
    observed = {n.details.get("stopping") for n in inspected.nodes}
    assert {"Acceleration", "Raven"} <= observed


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
