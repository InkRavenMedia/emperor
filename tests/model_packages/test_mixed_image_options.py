import pytest
import torch

from emperor.datasets.image.classification import MixedImageClassification
from emperor.experiments import ExperimentTask
from model_runtime.inspection import configuration_schema
from model_runtime.packages.runtime_defaults import RuntimeDefaultsError
from model_runtime.runs import RunRequest, plan_runs
from models.catalog import discover_model_packages, model_package
from tests.model_packages.test_soft_moe_cli import cli_values


def test_image_package_output_bank_cli_and_inspection_round_trip():
    key = "OUTPUT_WEIGHT_MIXTURE_NUM_EXPERTS"
    for package in discover_model_packages():
        spec = package.runtime_defaults_spec
        if ExperimentTask.IMAGE_CLASSIFICATION not in package.dataset_metadata:
            assert key not in spec.supported_keys
            continue

        schema = configuration_schema(package)
        field = next(field for field in schema.fields if field.key == key)
        assert field.default == 12
        assert field.section_path == ("Output Head", "Mixed Image Classification")
        for invalid in (0, -1, True, 1.5):
            with pytest.raises(RuntimeDefaultsError):
                spec.parse_overrides({key: invalid})

        preset = package.preset_name(package.default_preset)
        overrides = cli_values(
            package, ["--output-weight-mixture-num-experts", "7"], preset=preset
        )
        assert overrides == {"output_weight_mixture_num_experts": 7}
        assert (
            package.bind_runtime_defaults(overrides) == package.bind_runtime_defaults()
        )
        (run,) = plan_runs(
            package,
            RunRequest(
                presets=(preset,),
                datasets=(),
                experiment_task="mixed-image-classification",
                overrides=spec.serialize_overrides(overrides),
            ),
        ).runs
        assert run.overrides[key] == 7
        replay = spec.parse_overrides(run.overrides)
        assert replay["output_weight_mixture_num_experts"] == 7
        configuration = package.build_configuration(
            dataset=MixedImageClassification, config_overrides=replay
        )
        stages = configuration.experiment_config
        output = getattr(stages, "output_config", None) or stages.output_model_config
        projection = getattr(output, "layer_model_config", output)
        assert projection.output_dim == 105
        assert projection.adaptive_augmentation_config.weight_config.num_experts == 7


def test_nondefault_mixed_bank_replays_checkpoint_from_serialized_overrides(tmp_path):
    package = model_package("linears/linear")
    spec = package.runtime_defaults_spec
    overrides = {"output_weight_mixture_num_experts": 7, "stack_num_layers": 1}
    original_config = package.build_configuration(
        dataset=MixedImageClassification, config_overrides=overrides
    )
    original = package.build_model(original_config).eval()
    checkpoint = tmp_path / "model.ckpt"
    torch.save({"state_dict": original.state_dict()}, checkpoint)

    saved_settings = spec.serialize_overrides(overrides)
    restored_config = package.build_configuration(
        dataset=MixedImageClassification,
        config_overrides=spec.parse_overrides(saved_settings),
    )
    restored = package.build_model(restored_config).eval()
    restored.load_state_dict(
        torch.load(checkpoint, weights_only=True)["state_dict"], strict=True
    )
    images = torch.randn(2, 3, 32, 32)
    with torch.inference_mode():
        torch.testing.assert_close(restored(images), original(images), rtol=0, atol=0)
