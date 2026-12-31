"""Verify regional admission, placement and checkpoint portability."""

import json

import pytest
import torch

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
    InvalidRunRequest,
    RunRequest,
    plan_runs,
)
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


def test_cli_run_replayed_in_workbench_and_python_without_the_region_file(tmp_path):
    """Scenario D. Exercise a full image model and two distinct occupied sites."""
    layout = {
        "models": {
            "small": {"stack_num_layers": 1, "soft_moe_num_experts": 2},
            "deep": {"extends": "small", "stack_num_layers": 2},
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
    assert sum(
        p.numel() for p in sites["neuron_1_1_1"].nucleus.parameters()
    ) == 2 * sum(p.numel() for p in sites["neuron_2_1_1"].nucleus.parameters())
    checkpoint = tmp_path / "classifier.pt"
    torch.save(source.state_dict(), checkpoint)
    serialized_plan = json.dumps(run_plan_to_wire(plan))
    path.unlink()
    assert str(path) not in serialized_plan and "extends" not in serialized_plan
    (restored_run,) = run_plan_from_wire(json.loads(serialized_plan)).runs
    normalized = dict(restored_run.overrides)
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
