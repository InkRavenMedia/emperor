"""Verify regional admission, placement and checkpoint portability."""

import json
from importlib.metadata import version
from types import SimpleNamespace

import pytest
import torch

from emperor.transformer import TransformerEncoderLayerState
from model_runtime.cli import (
    PROTOCOL_VERSION,
    inspection_result_from_wire,
    run_plan_from_wire,
    run_plan_to_wire,
    run_request_to_wire,
)
from model_runtime.inspection import InspectionError, InspectionRequest
from model_runtime.inspection.materialization import materialize_inspection
from model_runtime.runs import (
    CheckpointContinuation,
    InvalidCheckpointContinuation,
    InvalidRunRequest,
    RunRequest,
    plan_runs,
)
from model_runtime.runs.checkpoints import CheckpointContinuationLifecycle
from models.adapter_cli import process_request
from tests.model_packages.test_cluster_regions import GRID, VIT, cli_values, configured


def adapter(operation, **payload):
    return process_request(
        {
            "version": PROTOCOL_VERSION,
            "operation": operation,
            "payload": {"model_id": VIT.catalog_key, **payload},
        }
    )["result"]


@pytest.mark.parametrize(
    "assignment",
    [
        {"rings": {"1": "incompatible"}},
        {
            "core": {
                "model": "small",
                "evolution": [{"after_batches": 1, "model": "incompatible"}],
            }
        },
        {"core": "small"},
    ],
    ids=["unoccupied-ring", "future-stage", "unused-model"],
)
def test_invalid_head_count_rejected_before_growth_or_student_preparation(assignment):
    document = {
        "models": {
            "small": {"stack_num_layers": 1},
            "incompatible": {"attn_num_heads": 3, "stack_num_layers": 2},
        },
        **assignment,
    }
    values = GRID | {"hidden_dim": 8, "cluster_regions": document}
    request = RunRequest(presets=("baseline",), datasets=("mnist",), overrides=values)
    state = torch.get_rng_state()
    with pytest.raises(InvalidRunRequest, match="divisible by num_heads"):
        plan_runs(VIT, request)
    with pytest.raises(InspectionError, match="divisible by num_heads"):
        adapter("validate", preset="baseline", overrides=values)
    assert torch.equal(torch.get_rng_state(), state)


def test_invalid_fallback_geometry_is_checked_even_when_core_is_valid():
    document = {"models": {"valid": {"attn_num_heads": 4}}, "core": "valid"}
    with pytest.raises(ValueError, match="divisible by num_heads"):
        configured(document, hidden_dim=8, attn_num_heads=3)


def test_unknown_override_in_unassigned_model_cannot_hide_behind_valid_core():
    document = {"models": {"valid": {}, "unused": {"attn_typo": 3}}, "core": "valid"}
    with pytest.raises(InspectionError, match="attn_typo"):
        adapter(
            "validate",
            preset="baseline",
            overrides=GRID | {"cluster_regions": document},
        )


@pytest.mark.parametrize(
    "placement",
    [
        {"default": "small", "planes": "invalid"},
        {"default": "small", "planes": "all"},
        {
            "boxes": [{"minimum": [1, 1, 1], "maximum": [1, 1, 1], "model": "small"}],
            "planes": "middle",
        },
        {"rings": {}, "planes": "middle", "default": "small"},
    ],
)
def test_planes_requires_a_centered_planar_assignment(placement):
    with pytest.raises(ValueError, match="planes"):
        configured({"models": {"small": {}}, **placement})


@pytest.mark.parametrize("core_attention", [True, False])
def test_cli_run_replayed_in_workbench_and_python_without_the_region_file(
    tmp_path, core_attention
):
    """Scenario D. Exercise a full image model and two distinct occupied sites."""
    layout = {
        "models": {
            "small": {
                "stack_num_layers": 1,
                "soft_moe_num_experts": 2,
                "attn_enabled_flag": core_attention,
            },
            "deep": {
                "extends": "small",
                "stack_num_layers": 2,
                "attn_enabled_flag": True,
            },
        },
        "boxes": [{"minimum": [1, 1, 1], "maximum": [1, 1, 1], "model": "deep"}],
        "core": "small",
    }
    path = tmp_path / "regions.json"
    path.write_text(json.dumps(layout))
    args = [
        "--cluster-flag",
        "true",
        "--cluster-x-axis-total-neurons",
        "2",
        "--cluster-y-axis-total-neurons",
        "1",
        "--batch-size",
        "2",
        "--image-patch-size",
        "14",
        "--hidden-dim",
        "8",
        "--attn-enabled-flag",
        str(core_attention).lower(),
        "--attention-option",
        "SelfAttentionConfig",
        "--expert-option",
        "SoftMixtureOfExpertsConfig",
        "--soft-moe-slots-per-expert",
        "1",
        "--ff-num-layers",
        "1",
    ]
    values = cli_values([*args, "--cluster-regions-file", str(path)])
    assert values == cli_values([*args, "--cluster-regions", json.dumps(layout)])
    request = RunRequest(
        presets=("baseline",),
        datasets=("mnist",),
        overrides=VIT.runtime_defaults_spec.serialize_overrides(values),
    )
    plan = plan_runs(VIT, request)
    (run,) = plan.runs
    dataset = VIT.resolve_dataset(
        run.dataset, VIT.resolve_experiment_task(run.experiment_task)
    )
    preset = VIT.resolve_preset(run.preset)
    source = VIT.build_model(
        VIT.build_configuration(preset, dataset, config_overrides=values)
    ).eval()
    sites = source.transformer.cluster
    assert [site.nucleus.model_config.num_layers for site in sites.values()] == [2, 1]
    deep = sites["neuron_1_1_1"].nucleus
    small = sites["neuron_2_1_1"].nucleus
    assert (small.model[0].model.self_attention_model is not None) is core_attention
    assert deep.model[0].model.self_attention_model is not None
    difference = sum(p.numel() for p in deep.parameters()) - 2 * sum(
        p.numel() for p in small.parameters()
    )
    attention_parameters = sum(
        p.numel() for p in deep.model[0].model.self_attention_layer.parameters()
    )
    assert difference == (0 if core_attention else 2 * attention_parameters)
    checkpoint = tmp_path / "classifier.pt"
    torch.save(source.state_dict(), checkpoint)
    serialized_plan = json.dumps(run_plan_to_wire(plan))
    path.unlink()
    assert str(path) not in serialized_plan and "extends" not in serialized_plan
    (restored_run,) = run_plan_from_wire(json.loads(serialized_plan)).runs
    normalized = dict(restored_run.overrides)
    assert normalized["ATTN_ENABLED_FLAG"] is core_attention
    assert [
        box["model"] for box in json.loads(normalized["CLUSTER_REGIONS"])["boxes"]
    ] == ["deep", "small"]
    replay_request = RunRequest(
        presets=("baseline",), datasets=("mnist",), overrides=normalized
    )
    replay = adapter("plan_runs", request=run_request_to_wire(replay_request))
    (workbench_run,) = run_plan_from_wire(replay["plan"]).runs
    assert workbench_run.overrides == normalized
    settings = dict(
        preset=workbench_run.preset,
        dataset=workbench_run.dataset,
        overrides=dict(workbench_run.overrides),
    )
    preview = inspection_result_from_wire(adapter("inspect", **settings))
    assert preview.parameter_count == sum(p.numel() for p in source.parameters())
    inspected = materialize_inspection(VIT, InspectionRequest(**settings)).model
    python_model = VIT.build_model(
        VIT.build_configuration(
            preset,
            dataset,
            config_overrides=VIT.runtime_defaults_spec.parse_overrides(normalized),
        )
    )
    weights = torch.load(checkpoint, weights_only=True)
    images = torch.linspace(0.0, 1.0, 2 * 28 * 28).reshape(2, 1, 28, 28)
    with torch.no_grad():
        expected = source(images)
        for restored in (python_model, inspected):
            assert torch.equal(
                restored.transformer.region_identity, source.transformer.region_identity
            )
            restored.load_state_dict(weights, strict=True)
            torch.testing.assert_close(restored.state_dict(), weights, rtol=0, atol=0)
            torch.testing.assert_close(
                restored.eval()(images), expected, rtol=0, atol=0
            )


def preload_checkpoint(path, state, target):
    torch.save(
        {
            "pytorch-lightning_version": version("lightning"),
            "epoch": 0,
            "global_step": 1,
            "optimizer_states": [{}],
            "state_dict": state,
        },
        path,
    )
    with CheckpointContinuationLifecycle.admit(
        CheckpointContinuation(path), SimpleNamespace(runs=(object(),))
    ) as lifecycle:
        preload = lifecycle.bind_training_runs(
            [SimpleNamespace(num_epochs=2)]
        ).strict_model_preloader
        assert preload is not None
        preload(target)


@pytest.mark.parametrize("phase", ["grown", "prepared", "promoted"])
def test_continuation_can_reconstruct_delayed_recurrent_owners(tmp_path, phase):
    loop = {
        "recurrent_flag": True,
        "recurrent_max_steps": 3,
        "recurrent_initial_iterations": 2,
    }
    core = loop if phase == "promoted" else {}
    document = {
        "models": {"small": core, "deep": {**loop, "stack_num_layers": 2}},
        "core": {
            "model": "small",
            "evolution": [{"model": "deep", "after_batches": 1}],
        },
        "rings": {"1": "deep"},
    }
    options = GRID | dict(
        cluster_regions=document,
        hidden_dim=8,
        image_patch_size=14,
        stack_num_layers=1,
        batch_size=2,
        attention_option="SelfAttentionConfig",
        expert_option="SoftMixtureOfExpertsConfig",
        soft_moe_num_experts=2,
        soft_moe_slots_per_expert=1,
        ff_num_layers=1,
        cluster_x_axis_total_neurons=3,
        cluster_y_axis_total_neurons=3,
        cluster_initial_x_axis_total_neurons=1,
        cluster_initial_y_axis_total_neurons=1,
    )
    configuration = VIT.build_configuration(
        config_overrides=VIT.runtime_defaults_spec.parse_overrides(options)
    )
    classifier = VIT.build_model(configuration)
    source = classifier.transformer
    if phase == "grown":
        source.add_neuron(
            source.cluster, "neuron_3_2_1", source.initialize_neuron(3, 2, 1)
        )
    else:
        data = TransformerEncoderLayerState(torch.randn(2, 5, 8))
        with torch.no_grad():
            source(data)
        assert source.prepare_student(2, 2, 1) is not None
        if phase == "promoted":
            source.promote_student(2, 2, 1, probe=data)
    state = classifier.state_dict()
    recurrent = [
        entry for entry in state._metadata.values() if "emperor_recurrent_v1" in entry
    ]
    assert len(recurrent) == 1
    target = VIT.build_model(configuration)
    path = tmp_path / "synthetic.ckpt"
    preload_checkpoint(path, state, target)
    torch.testing.assert_close(target.state_dict(), state, rtol=0, atol=0)
    recurrent[0]["emperor_recurrent_v1"] = "invalid"
    untouched = VIT.build_model(configuration)
    before = {name: tensor.clone() for name, tensor in untouched.state_dict().items()}
    parameters = tuple(map(id, untouched.parameters()))
    rng = torch.get_rng_state()
    with pytest.raises(InvalidCheckpointContinuation, match="recurrent"):
        preload_checkpoint(path, state, untouched)
    assert torch.equal(torch.get_rng_state(), rng)
    assert not untouched.transformer.boundary.replaced
    assert tuple(map(id, untouched.parameters())) == parameters
    torch.testing.assert_close(untouched.state_dict(), before, rtol=0, atol=0)
