"""The continuation loader consumes the current recurrent module hierarchy."""

from importlib.metadata import version
from types import SimpleNamespace

import pytest
import torch

from model_runtime.runs import CheckpointContinuation, InvalidCheckpointContinuation
from model_runtime.runs.checkpoints import CheckpointContinuationLifecycle
from models.catalog import model_package


def test_gate_continuation_preserves_legacy_and_rejects_same_shape_change(tmp_path):
    from emperor.layers import GEGLUGateConfig, SwiGLUGateConfig

    package = model_package("linears/linear")

    def build(**extra):
        config = package.build_configuration(
            config_overrides=dict(
                input_dim=4,
                hidden_dim=4,
                output_dim=2,
                stack_num_layers=1,
                recurrent_flag=True,
                recurrent_max_steps=2,
                recurrent_initial_iterations=2,
                recurrent_stack_gate_flag=True,
                **extra,
            )
        )
        return package.build_model(config).eval()

    legacy = build().state_dict()._metadata["main_model"]
    assert legacy["emperor_recurrent_v1"] == (
        "7e28d8818463550681fa82d03b1efb588fc542baafe4e9685ba14a000b9c161f"
    )
    source = build(recurrent_gate_composition_option=SwiGLUGateConfig)
    target = build(recurrent_gate_composition_option=GEGLUGateConfig)
    state = source.state_dict()
    before = {name: t.clone() for name, t in target.state_dict().items()}
    assert {k: v.shape for k, v in state.items()} == {
        k: v.shape for k, v in before.items()
    }
    path = tmp_path / "synthetic-gate.ckpt"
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
        with pytest.raises(InvalidCheckpointContinuation, match="recurrent"):
            preload(target)
    for key, tensor in target.state_dict().items():
        assert torch.equal(tensor, before[key])


@pytest.mark.parametrize(
    "controller_path", ["step.pipeline", "pipeline", "utilities", "utilities.pipeline"]
)
def test_recurrent_continuation_requires_the_registered_tensor_owners(
    tmp_path, controller_path
):
    package = model_package("linears/linear")
    config = package.build_configuration(
        config_overrides={
            "input_dim": 4,
            "hidden_dim": 4,
            "output_dim": 2,
            "stack_num_layers": 1,
            "recurrent_flag": True,
            "recurrent_max_steps": 2,
            "recurrent_initial_iterations": 2,
            "recurrent_stack_gate_flag": True,
            "recurrent_stack_halting_flag": True,
        }
    )
    expected = package.build_model(config).eval()
    state = expected.state_dict()
    controller = "main_model.step.pipeline."
    assert any(name.startswith(controller + "postprocessing.gate.") for name in state)
    assert any(name.startswith(controller + "halting.model.") for name in state)
    if controller_path == "pipeline":
        state = {
            name.replace("main_model.step.", "main_model.", 1): tensor
            for name, tensor in state.items()
        }
    elif controller_path != "step.pipeline":
        state = {
            name.replace(controller, f"main_model.{controller_path}.", 1): tensor
            for name, tensor in state.items()
        }
    path = tmp_path / "checkpoint.ckpt"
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
    restored = package.build_model(config).eval()
    with CheckpointContinuationLifecycle.admit(
        CheckpointContinuation(path), SimpleNamespace(runs=(object(),))
    ) as lifecycle:
        preload = lifecycle.bind_training_runs(
            [SimpleNamespace(num_epochs=2)]
        ).strict_model_preloader
        assert preload is not None
        if controller_path not in ("step.pipeline", "pipeline"):
            with pytest.raises(InvalidCheckpointContinuation, match="(?i)missing"):
                preload(restored)
            return
        preload(restored)
    tensor_shapes = {name: tuple(tensor.shape) for name, tensor in state.items()}
    assert package.checkpoint_config_overrides(tensor_shapes)["stack_num_layers"] == 1
    inputs = torch.randn(2, 4)
    with torch.inference_mode():
        torch.testing.assert_close(restored(inputs), expected(inputs))
    for name, tensor in expected.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], tensor)


def test_continuation_rejects_same_shape_hrm_clock_change_before_loading(tmp_path):
    from emperor.layers import HierarchicalReasoningModelRecurrentConfig

    package = model_package("linears/linear")

    def build(high_cycles):
        cfg = package.build_configuration(
            config_overrides={
                "recurrent_flag": True,
                "recurrent_composition_option": HierarchicalReasoningModelRecurrentConfig,
                "recurrent_high_cycles": high_cycles,
                "recurrent_initial_iterations": 2,
                "input_dim": 4,
                "hidden_dim": 4,
                "output_dim": 2,
                "stack_num_layers": 1,
            }
        )
        return package.build_model(cfg).eval()

    source = build(3)
    path = tmp_path / "hrm.ckpt"
    torch.save(
        {
            "pytorch-lightning_version": version("lightning"),
            "epoch": 0,
            "global_step": 1,
            "optimizer_states": [{}],
            "state_dict": source.state_dict(),
        },
        path,
    )
    for count in (3, 4):
        target = build(count)
        with CheckpointContinuationLifecycle.admit(
            CheckpointContinuation(path), SimpleNamespace(runs=(object(),))
        ) as lifecycle:
            preload = lifecycle.bind_training_runs(
                [SimpleNamespace(num_epochs=2)]
            ).strict_model_preloader
            assert preload is not None
            if count == 3:
                preload(target)
                x = torch.randn(2, 4)
                assert torch.equal(target(x), source(x))
            else:
                before = target.main_model.step.high_initial.clone()
                with pytest.raises(InvalidCheckpointContinuation, match="recurrent"):
                    preload(target)
                assert torch.equal(target.main_model.step.high_initial, before)


def test_reused_caller_template_cannot_relabel_an_existing_checkpoint():
    from emperor.layers import HierarchicalReasoningModelRecurrentConfig

    package = model_package("linears/linear")
    cfg = package.build_configuration(
        config_overrides={
            "recurrent_flag": True,
            "recurrent_composition_option": HierarchicalReasoningModelRecurrentConfig,
            "recurrent_high_cycles": 3,
            "recurrent_initial_iterations": 2,
            "hidden_dim": 4,
            "stack_num_layers": 1,
        }
    )
    template = package.build_model(cfg).main_model.cfg
    first = template.build()
    original = first.state_dict()._metadata[""]["emperor_recurrent_v1"]
    template.high_cycles = 4
    second = template.build()
    assert first.high_cycles == 3 and second.high_cycles == 4
    assert first.state_dict()._metadata[""]["emperor_recurrent_v1"] == original
    assert second.state_dict()._metadata[""]["emperor_recurrent_v1"] != original
