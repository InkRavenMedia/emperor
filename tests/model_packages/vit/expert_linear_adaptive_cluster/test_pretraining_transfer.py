import pytest
import torch

from emperor.datasets.image.classification import MixedImageClassification
from emperor.experiments import ExperimentTask
from models.catalog import model_package
from models.project_cli.main import run_experiment
from models.vit.expert_linear_adaptive_cluster.transfer import (
    transfer_pretrained_backbone,
)

PACKAGE = model_package("vit/expert_linear_adaptive_cluster")
SMALL = {
    "hidden_dim": 8,
    "attn_num_heads": 2,
    "image_patch_size": 16,
    "stack_num_layers": 1,
}
CLI = [
    "--model-type",
    "vit",
    "--model",
    "expert_linear_adaptive_cluster",
    "--preset",
    "baseline",
]


def build(task):
    config = PACKAGE.build_configuration(
        dataset=MixedImageClassification, experiment_task=task, config_overrides=SMALL
    )
    return PACKAGE.build_model(config)


@pytest.fixture
def pretrained():
    masked = build(ExperimentTask.MASKED_IMAGE_PRETRAINING)
    state = masked.state_dict()
    with torch.no_grad():
        for value in masked.encoder.parameters():
            value.fill_(0.25)
        next(iter(masked.encoder.transformer.cluster.values())).batch_counter.fill_(17)
    optimizer = masked.configure_optimizers().state_dict()
    parameter = next(masked.parameters())
    optimizer["state"][0] = {
        "step": torch.tensor(17.0),
        "exp_avg": torch.ones_like(parameter),
        "exp_avg_sq": torch.ones_like(parameter),
    }
    payload = {
        "state_dict": state,
        "optimizer_states": [optimizer],
        "epoch": 5,
        "global_step": 17,
    }
    masked.on_save_checkpoint(payload)
    return payload


def test_native_cli_initializes_backbone_and_keeps_fresh_classifier_state(
    tmp_path, monkeypatch, pretrained
):
    path = tmp_path / "pretrained.ckpt"
    torch.save(pretrained, path)
    captured = []

    def inspect_initialized_run(self, request):
        classifier = PACKAGE.build_model(request.training_run.config)
        head = {
            name: p.clone() for name, p in classifier.encoder.output.named_parameters()
        }
        assert request.ckpt_path is None
        assert request.resumed_from is None
        request.model_validator(classifier)
        for name, parameter in classifier.named_parameters():
            if name.startswith("encoder.output."):
                assert torch.equal(
                    parameter, head[name.removeprefix("encoder.output.")]
                )
            else:
                assert torch.equal(parameter, pretrained["state_dict"][name])
        assert all(
            neuron.batch_counter.item() == 0
            for neuron in classifier.encoder.transformer.cluster.values()
        )
        assert pretrained["optimizer_states"][0]["state"]
        assert classifier.configure_optimizers().state == {}
        captured.append(classifier)
        return {}, str(tmp_path)

    monkeypatch.setattr(
        "model_runtime.runs.experiment.ExperimentBase.execute_training",
        inspect_initialized_run,
    )
    monkeypatch.chdir(tmp_path)
    assert (
        run_experiment(
            [
                *CLI,
                "--experiment-task",
                "mixed-image-classification",
                "--transfer-backbone-checkpoint",
                str(path),
                "--config",
                "--hidden-dim",
                "8",
                "--attn-num-heads",
                "2",
                "--image-patch-size",
                "16",
                "--stack-num-layers",
                "1",
            ]
        )
        == 0
    )
    assert len(captured) == 1


@pytest.mark.parametrize(
    "problem", ["task", "decoder", "missing", "unexpected", "shape", "meta"]
)
def test_wrong_checkpoints_are_rejected_before_copying(tmp_path, pretrained, problem):
    model = build(ExperimentTask.MIXED_IMAGE_CLASSIFICATION)
    state = pretrained["state_dict"]
    key = next(k for k in state if k.startswith("encoder.patch."))
    if problem == "task":
        pretrained.pop("emperor_pretraining_task")
    elif problem == "decoder":
        pretrained["state_dict"] = {
            k: v for k, v in state.items() if not k.startswith("decoder.")
        }
    elif problem == "missing":
        del state[key]
    elif problem == "unexpected":
        state["encoder.transformer.unknown.weight"] = torch.ones(1)
    elif problem == "shape":
        state[key] = torch.ones(53)
    else:
        state[key] = torch.empty_like(state[key], device="meta")
    before = {k: v.clone() for k, v in model.state_dict().items()}
    path = tmp_path / "invalid.ckpt"
    torch.save(pretrained, path)
    with pytest.raises(ValueError, match="checkpoint|Pretrained backbone"):
        transfer_pretrained_backbone(path, model)
    for k, v in model.state_dict().items():
        assert torch.equal(v, before[k])


def test_original_cluster_checkpoint_without_package_marker_still_transfers(
    tmp_path, pretrained
):
    pretrained.pop("emperor_pretraining_package")
    target = build(ExperimentTask.MIXED_IMAGE_CLASSIFICATION)
    path = tmp_path / "legacy.ckpt"
    torch.save(pretrained, path)
    transfer_pretrained_backbone(path, target)
    key, parameter = next(iter(target.encoder.patch.named_parameters()))
    assert torch.equal(parameter, pretrained["state_dict"][f"encoder.patch.{key}"])


def test_cli_rejects_transfer_with_resume_or_wrong_task(capsys):
    with pytest.raises(SystemExit):
        run_experiment(
            [*CLI, "--transfer-backbone-checkpoint", "a", "--resume-checkpoint", "b"]
        )
    assert "not allowed with argument" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        run_experiment(
            [
                *CLI,
                "--experiment-task",
                "masked-image-pretraining",
                "--transfer-backbone-checkpoint",
                "a",
            ]
        )
    assert "requires a supervised image classification task" in capsys.readouterr().err
