"""Region documents use the same encoder builder as ordinary package runs."""

import json
from pathlib import Path

import pytest
import torch

from emperor.layers import RecurrentLayerConfig, TinyRecursiveModelRecurrentConfig
from model_runtime.cli import PROTOCOL_VERSION, run_plan_from_wire, run_plan_to_wire
from model_runtime.inspection import (
    InspectionError,
    InspectionRequest,
    configuration_schema,
)
from model_runtime.inspection.materialization import materialize_configuration
from model_runtime.packages import RuntimeDefaultsError
from model_runtime.runs import (
    InvalidRunPlan,
    RunRequest,
    SubmittedRun,
    accept_run_plan,
    plan_runs,
)
from models.adapter_cli import process_request
from models.catalog import model_package
from models.cli_selection import resolve_cli_selection
from models.experiment_cli_parser import get_experiment_parser

VIT = model_package("vit/expert_linear_adaptive")
GRID = dict(
    cluster_flag=True,
    cluster_routing_mode="LEARNED",
    cluster_x_axis_total_neurons=9,
    cluster_y_axis_total_neurons=9,
    cluster_initial_x_axis_total_neurons=3,
    cluster_initial_y_axis_total_neurons=3,
    cluster_max_steps=4,
    cluster_growth_threshold=100,
)
MODELS = {
    "compact": {"stack_num_layers": 1},
    "standard": {"extends": "compact", "stack-num-layers": 2},
    "larger": {"stack_num_layers": 3},
}
LAYOUT = {"models": MODELS, "core": "compact", "rings": {"2": "standard"}}


def configured(document=LAYOUT, **options):
    values = VIT.runtime_defaults_spec.parse_overrides(
        GRID | {"stack_num_layers": 4, "cluster_regions": document} | options
    )
    return VIT.build_configuration(
        config_overrides=values
    ).experiment_config.encoder_config


def selected(cluster, position):
    for region in cluster.nucleus_regions:
        if region.contains(position):
            return region.nucleus_config.model_config
    return cluster.neuron_config.nucleus_config.model_config


def layers(cluster, *positions):
    return [selected(cluster, point).num_layers for point in positions]


def test_stages_reject_scheduled_cluster_expansion_before_model_construction():
    from tests.model_packages.test_neuron_recurrent_expansion import nested_request

    package = model_package("bert/expert_linear_adaptive")
    request = nested_request(
        False,
        cluster_regions={
            "models": {"small": {}, "large": {"stack_num_layers": 4}},
            "core": {
                "model": "small",
                "evolution": [{"after_batches": 1, "model": "large"}],
            },
        },
    )
    with pytest.raises(InspectionError, match="scheduled cluster expansion"):
        materialize_configuration(package, request)


def cli_values(arguments):
    parsed = get_experiment_parser(VIT).parse_args(
        ["--preset", "baseline", "--config", *arguments]
    )
    return resolve_cli_selection(
        parsed, VIT, VIT.preset_type, build_monitor_callbacks=False
    ).config_overrides


def test_cli_regions_replay_without_source_file_and_without_random_draws(tmp_path):
    path = tmp_path / "regions.json"
    path.write_text(json.dumps(LAYOUT))
    arguments = [
        part
        for key, value in GRID.items()
        for part in ("--" + key.replace("_", "-"), str(value))
    ]
    values = cli_values([*arguments, "--cluster-regions-file", str(path)])
    path.unlink()
    request = RunRequest(
        presets=("baseline",),
        datasets=("mnist",),
        overrides=VIT.runtime_defaults_spec.serialize_overrides(values),
    )
    state = torch.get_rng_state()
    plan = plan_runs(VIT, request)
    run = run_plan_from_wire(run_plan_to_wire(plan)).runs[0]
    accepted = accept_run_plan(
        VIT, request, (SubmittedRun(None, run.preset, run.dataset, run.overrides),)
    ).runs[0]
    normalized = accepted.overrides["CLUSTER_REGIONS"]
    assert str(path) not in normalized and "extends" not in normalized
    document = json.loads(normalized)
    assert document["models"]["standard"]["stack_num_layers"] == 2
    assert [b["minimum"] for b in document["boxes"]] == [
        [4, 4, 1],
        [3, 3, 1],
        [2, 2, 1],
    ]
    assert normalized == run.overrides["CLUSTER_REGIONS"]
    restored = VIT.build_configuration(
        config_overrides=VIT.runtime_defaults_spec.parse_overrides(accepted.overrides)
    ).experiment_config.encoder_config
    assert (
        restored.region_identity()
        == VIT.build_configuration(
            config_overrides=values
        ).experiment_config.encoder_config.region_identity()
    )
    assert torch.equal(state, torch.get_rng_state())


def test_vit_example_inherits_active_and_target_model_options():
    path = Path(__file__).parent / "fixtures" / "cluster_regions.json"
    values = cli_values(["--cluster-regions-file", str(path)])
    grid = configured(
        values["cluster_regions"],
        cluster_x_axis_total_neurons=11,
        cluster_y_axis_total_neurons=11,
        cluster_max_steps=5,
        hidden_dim=8,
        image_patch_size=14,
        attention_option="SelfAttentionConfig",
        expert_option="SoftMixtureOfExpertsConfig",
        soft_moe_slots_per_expert=1,
        ff_num_layers=1,
    )
    center, a, b, d, e = grid.nucleus_regions
    assert center.nucleus_config.model_config.num_layers == 2
    assert a.nucleus_config.model_config.max_steps == 5
    (stage,) = a.evolution_stages
    assert (stage.after_batches, stage.initialization, stage.introduction_batches) == (
        1_000_000,
        "mean",
        100,
    )
    assert (
        b.nucleus_config.model_config.max_steps == 10
        and b.update_interval_batches == 10
    )
    assert isinstance(d.nucleus_config.model_config, TinyRecursiveModelRecurrentConfig)
    assert e.nucleus_config.model_config.max_steps == 12


def test_missing_flag_duplicate_flags_and_conflicting_nested_lock_fail(tmp_path):
    with pytest.raises(ValueError, match="cluster_flag"):
        configured(cluster_flag=False)
    path = tmp_path / "regions.json"
    path.write_text(json.dumps(LAYOUT))
    with pytest.raises(SystemExit):
        cli_values(
            ["--cluster-regions-file", str(path), "--cluster-regions", str(path)]
        )
    with pytest.raises(RuntimeDefaultsError, match="locked"):
        VIT.runtime_defaults_spec.parse_overrides(
            {"cluster_regions": LAYOUT}, preset="three-neuron-chain"
        )


def test_model_input_is_never_evaluated_or_loaded_as_a_path(tmp_path):
    path = tmp_path / "regions.json"
    path.write_text(json.dumps(LAYOUT))
    with pytest.raises(RuntimeDefaultsError, match="JSON"):
        VIT.runtime_defaults_spec.parse_overrides({"cluster_regions": str(path)})


def test_workbench_accepts_inline_json_and_enforces_inspection_limits():
    field = next(
        field
        for field in configuration_schema(VIT).fields
        if field.key == "CLUSTER_REGIONS"
    )
    assert field.value_type == "json" and field.nullable and field.default is None
    response = process_request(
        {
            "version": PROTOCOL_VERSION,
            "operation": "validate",
            "payload": {
                "model_id": VIT.catalog_key,
                "preset": "baseline",
                "overrides": GRID | {"cluster_regions": LAYOUT},
            },
        }
    )
    assert response["result"] is None
    large = {"models": {"big": {"stack_num_layers": 1_000_000}}, "core": "big"}
    with pytest.raises(InspectionError, match="STACK_NUM_LAYERS|stack_num_layers"):
        materialize_configuration(
            VIT,
            InspectionRequest(
                preset="baseline", overrides=GRID | {"cluster_regions": large}
            ),
        )


def test_partial_rings_leave_inner_gaps_and_other_planes_for_base():
    cluster = configured(
        cluster_z_axis_total_neurons=3, cluster_initial_z_axis_total_neurons=1
    )
    assert layers(cluster, (5, 5, 2), (7, 5, 2), (8, 8, 2), (1, 1, 2), (8, 8, 1)) == [
        1,
        4,
        2,
        4,
        4,
    ]


def test_distribution_overrides_and_box_order_with_all_planes():
    document = {
        **LAYOUT,
        "planes": "all",
        "distribute": ["compact", "larger"],
        "boxes": [
            {"minimum": [1, 1, 2], "maximum": [1, 9, 2], "model": "standard"},
            {"minimum": [1, 1, 1], "maximum": [3, 3, 2], "model": "compact"},
        ],
    }
    cluster = configured(document, cluster_z_axis_total_neurons=2)
    assert layers(cluster, (7, 5, 2), (8, 5, 1), (9, 5, 2), (1, 2, 2), (2, 2, 1)) == [
        1,
        2,
        3,
        2,
        1,
    ]


def test_explicit_shells_cover_all_three_axes():
    document = {"models": MODELS, "core": "compact", "shells": {"1": "standard"}}
    cluster = configured(
        document, cluster_z_axis_total_neurons=7, cluster_initial_z_axis_total_neurons=1
    )
    assert layers(cluster, (5, 5, 4), (5, 5, 3), (3, 3, 5), (7, 7, 5), (2, 2, 4)) == [
        1,
        2,
        2,
        2,
        4,
    ]


def test_only_complete_ring_modes_require_matching_margins():
    box = {"minimum": [1, 1, 1], "maximum": [7, 2, 2], "model": "compact"}
    cluster = configured(
        {"models": MODELS, "boxes": [box], "default": "standard"},
        cluster_x_axis_total_neurons=8,
        cluster_z_axis_total_neurons=2,
    )
    assert layers(cluster, (7, 2, 2), (8, 2, 2)) == [1, 2]
    with pytest.raises(ValueError, match="margin|parity"):
        configured(cluster_x_axis_total_neurons=8)


def test_real_learnt_route_with_recurrence_evolution_and_learning_policy():
    recurrent = {
        "extends": "standard",
        "recurrent_flag": True,
        "recurrent_initial_iterations": 2,
        "recurrent_max_steps": 5,
    }
    rule = {
        "model": "recurrent",
        "learning": {"freeze_after_batches": 10, "update_interval_batches": 5},
        "evolution": [
            {"after_batches": 100, "model": "larger", "imitation_batches": 5}
        ],
    }
    cluster = configured(
        {
            "models": MODELS | {"recurrent": recurrent},
            "core": "compact",
            "rings": {"1": rule},
        },
        hidden_dim=8,
        image_patch_size=14,
        stack_num_layers=1,
    )
    region = next(r for r in cluster.nucleus_regions if r.contains((7, 5, 1)))
    assert region.freeze_after_batches == 10 and region.update_interval_batches == 5
    assert region.evolution_stages[0].nucleus_config.model_config.num_layers == 3
    assert region.evolution_stages[0].imitation_batches == 5
    site = cluster.build().initialize_neuron(7, 5, 1)
    assert isinstance(site.nucleus.model_config, RecurrentLayerConfig)
    assert site.nucleus.model_config.max_steps == 5


@pytest.mark.parametrize(
    ("document", "message"),
    [
        ({"models": MODELS, "core": "missing"}, "missing"),
        (
            {"models": {"a": {"extends": "b"}, "b": {"extends": "a"}}, "core": "a"},
            "cyc",
        ),
        ({"models": MODELS, "rings": {"0": "compact"}}, "ring"),
        ({"models": MODELS, "rings": {"4": "compact"}}, "ring"),
        ({"models": MODELS, "core": "compact", "code": "import torch"}, "code"),
        ({"models": {"a": {"cluster_flag": False}}, "core": "a"}, "cluster_flag"),
        ({"models": {"a": {"hidden_dim": 256}}, "core": "a"}, "hidden_dim"),
        ({"models": {"a": {"trainer_devices": 2}}, "core": "a"}, "trainer_devices"),
        ({"models": {"a": {"missing_field": 1}}, "core": "a"}, "missing_field"),
        ('{"core":"a","core":"b"}', "uplicate"),
        ('{"models":{"a":{"stack_num_layers":NaN}},"core":"a"}', "finite"),
        ("__import__('os')", "JSON"),
    ],
)
def test_bad_documents_rejected_before_construction(document, message):
    with pytest.raises((ValueError, RuntimeDefaultsError), match=message):
        configured(document)


def test_selected_preset_locks_also_cover_named_models():
    overrides = VIT.runtime_defaults_spec.parse_overrides({"cluster_regions": LAYOUT})
    with pytest.raises((RuntimeDefaultsError, ValueError), match="locked|locks"):
        VIT.build_configuration(
            VIT.resolve_preset("three-neuron-chain"), config_overrides=overrides
        )


@pytest.mark.parametrize("key", ["vit/linear", "mlp_mixer/linear", "bert/linear"])
def test_other_encoders_use_their_own_configuration_fields(key):
    package = model_package(key)
    values = package.runtime_defaults_spec.parse_overrides(
        {
            "cluster_flag": True,
            "cluster_regions": {"models": {"base": {}}, "core": "base"},
        }
    )
    config = package.build_configuration(config_overrides=values)
    assert len(config.experiment_config.encoder_config.nucleus_regions) == 1


def test_explicit_null_preserves_legacy_state_and_rng():
    base = {
        "cluster_flag": True,
        "hidden_dim": 8,
        "image_patch_size": 14,
        "stack_num_layers": 1,
    }
    baseline = VIT.build_configuration(config_overrides=base)
    explicit = VIT.build_configuration(
        config_overrides=base | {"cluster_regions": None}
    )
    assert baseline == explicit
    torch.manual_seed(11)
    first = baseline.experiment_config.encoder_config.build().state_dict()
    torch.manual_seed(11)
    second = explicit.experiment_config.encoder_config.build().state_dict()
    assert first.keys() == second.keys()
    for name in first:
        torch.testing.assert_close(first[name], second[name])


@pytest.mark.parametrize("shells", [False, True])
@pytest.mark.parametrize("core", [False, True])
def test_uninterrupted_distributed_bands_cover_every_radius(shells, core):
    document = {"models": MODELS, "distribute": ["compact", "standard"]}
    if core:
        document["core"] = "larger"
    if shells:
        document["shells"] = {}
    grid = configured(
        document,
        cluster_x_axis_total_neurons=11,
        cluster_y_axis_total_neurons=11,
        cluster_z_axis_total_neurons=9 if shells else 1,
        cluster_initial_z_axis_total_neurons=1,
    )
    points = [
        (6, 6, 5 + radius) if shells else (7 + radius, 6, 1) for radius in range(5)
    ]
    assert layers(grid, *points) == [3 if core else 4, 1, 1, 2, 2]


@pytest.mark.parametrize(
    ("key", "shared"),
    [
        ("bert/linear", {"embedding_dropout_probability": 0.2}),
        ("mlp_mixer/linear", {"patch_bias_flag": True}),
        ("transformer/linear", {"target_sequence_length": 21}),
        ("transformer/linear", {"decoder_num_layers": 2}),
        ("vit/linear", {"image_patch_size": 14}),
    ],
)
def test_named_models_cannot_change_shared_inputs_or_task_heads(key, shared):
    package = model_package(key)
    raw = {"models": {"invalid": shared}, "core": "invalid"}
    with pytest.raises(RuntimeDefaultsError, match=next(iter(shared))):
        package.runtime_defaults_spec.parse_overrides({"cluster_regions": raw})


def test_malformed_file_stays_a_cli_error(tmp_path, capsys):
    path = tmp_path / "regions.json"
    path.write_text('{"models": {"a": {}}, "core": "missing"}')
    with pytest.raises(SystemExit) as failure:
        cli_values(["--cluster-regions-file", str(path)])
    assert failure.value.code == 2 and "missing" in capsys.readouterr().err


@pytest.mark.parametrize(
    "key", ["cluster-regions", "cluster_regions", "CLUSTER_REGIONS"]
)
def test_submitted_region_aliases_validate_the_actual_placement(key):
    request = RunRequest(presets=("baseline",), datasets=("mnist",))
    (run,) = plan_runs(VIT, request).runs
    invalid = {"models": {"base": {}}, "rings": {"99": "base"}}
    submission = SubmittedRun(
        None, run.preset, run.dataset, GRID | {key: json.dumps(invalid)}
    )
    with pytest.raises(InvalidRunPlan, match="rings"):
        accept_run_plan(VIT, request, (submission,))


@pytest.mark.parametrize(
    "invalid",
    [
        {"freeze_after_batches": 1.5},
        {"freeze_after_batches": 1, "detach_frozen_output": "false"},
    ],
)
def test_invalid_learning_settings_use_run_error_contract(invalid):
    from model_runtime.runs import InvalidRunRequest

    document = {"models": MODELS, "core": {"model": "compact", "learning": invalid}}
    request = RunRequest(
        presets=("baseline",),
        datasets=("mnist",),
        overrides=GRID | {"cluster_regions": document},
    )
    with pytest.raises(InvalidRunRequest):
        plan_runs(VIT, request)


@pytest.mark.parametrize(
    "name,flag",
    [
        ("bert/linear", "attn_enabled_flag"),
        ("vit/linear", "attn_enabled_flag"),
        ("transformer/linear", "encoder_attn_enabled_flag"),
    ],
)
def test_only_the_encoder_self_switch_is_regional(name, flag):
    from emperor.transformer import DisabledSelfAttentionConfig

    package = model_package(name)
    doc = {
        "models": {"off": {flag: False}, "on": {"extends": "off", flag: True}},
        "core": "off",
        "default": "on",
    }
    values = package.runtime_defaults_spec.parse_overrides(
        dict(cluster_flag=True, cluster_regions=doc)
    )
    cfg = package.build_configuration(config_overrides=values).experiment_config
    grid = cfg.encoder_config
    layer = selected(grid, (1, 1, 1)).layer_config.layer_model_config
    assert isinstance(layer.attention_config, DisabledSelfAttentionConfig)
    if name.startswith("transformer/"):
        with pytest.raises(
            RuntimeDefaultsError, match="decoder_self_attn_enabled_flag"
        ):
            package.runtime_defaults_spec.parse_overrides(
                {
                    "cluster_regions": {
                        "models": {"bad": {"decoder_self_attn_enabled_flag": False}},
                        "core": "bad",
                    }
                }
            )


def test_regional_self_switch_keeps_source_memory_and_adaptive_router_guards():
    doc = {"models": {"off": {"attn_enabled_flag": False}}, "core": "off"}
    with pytest.raises(ValueError, match="attention projection"):
        configured(
            doc,
            cluster_adaptive_router_flag=True,
            weight_mixture_num_experts=4,
            weight_option_flag=True,
            weight_option="MatrixWeightsMixtureConfig",
            attention_option="SelfAttentionConfig",
        )
    learning = {"freeze_after_batches": 2, "train_attention_source_memory": True}
    with pytest.raises(ValueError, match="train_attention_source_memory"):
        configured(doc | {"core": {"model": "off", "learning": learning}})
    with pytest.raises(ValueError, match="source_memory_flag"):
        configured(doc, attn_source_memory_flag=True, attn_source_memory_chunk_size=2)


def test_legacy_enabled_region_identities_are_unchanged():
    # Fingerprints recorded from the same fixtures before the self switch was added.
    assert (
        configured().region_identity().hex()
        == "bc8a3d4129a4e2e2d706b1c6faea7b17850e6bd5b9808d2bd579b389133328a8"
    )
    assert (
        configured(recurrent_flag=True, recurrent_max_steps=2).region_identity().hex()
        == "3cd0f9e516dd141572d220fb842d43e4f7c42e7a1c2871465b01eeace949225a"
    )
    assert (
        configured(attn_enabled_flag=True).region_identity()
        == configured().region_identity()
    )
    assert (
        configured(attn_enabled_flag=False).region_identity()
        != configured().region_identity()
    )
