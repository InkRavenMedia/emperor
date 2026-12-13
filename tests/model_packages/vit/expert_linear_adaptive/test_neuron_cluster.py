import torch

from emperor.neuron import NeuronCluster
from model_runtime.inspection.materialization import materialize_inspection
from model_runtime.inspection.records import InspectionRequest
from models.catalog import model_package
from tests.model_packages.test_soft_moe_cli import cli_values

PACKAGE = model_package("vit/expert_linear_adaptive")
SMALL = {"image_patch_size": 14, "num_experts": 4}


def inspect(package, overrides, *, preset="baseline", task="image-classification"):
    return materialize_inspection(
        package,
        InspectionRequest(
            preset=preset,
            dataset="mnist",
            experiment_task=task,
            overrides={**SMALL, **overrides},
        ),
    ).model


def test_expert_vit_defaults_to_an_unclustered_encoder():
    assert PACKAGE.runtime_defaults_spec.current_value("CLUSTER_FLAG") is False
    baseline = inspect(PACKAGE, {}).eval()
    disabled = inspect(PACKAGE, cli_values(PACKAGE, ["--cluster-flag", "false"])).eval()
    assert not isinstance(baseline.transformer, NeuronCluster)
    assert not isinstance(disabled.transformer, NeuronCluster)
    disabled.load_state_dict(baseline.state_dict(), strict=True)


def test_clustered_expert_vit_restores_masked_backbone():
    options = """
        --attention-option SelfAttentionConfig --expert-option SoftMixtureOfExpertsConfig
        --cluster-x-axis-total-neurons 2
        --weight-option-flag true --weight-option MatrixWeightsMixtureConfig
        --weight-mixture-num-experts 4
    """.split()
    task = "masked-image-pretraining"
    values = cli_values(PACKAGE, ["--cluster-flag", "true", *options])
    model = inspect(PACKAGE, values, task=task).eval()
    (cluster,) = (m for m in model.modules() if isinstance(m, NeuronCluster))
    assert len(cluster.cluster) == 2
    restored = inspect(PACKAGE, values, task=task).eval()
    restored.load_state_dict(model.state_dict(), strict=True)

    images = torch.randn(2, 1, 28, 28)
    mask = model.spatial_mask(images, deterministic=True)
    with torch.no_grad():
        expected, _ = model.reconstruct(images, mask)
        actual, _ = restored.reconstruct(images, mask)
    torch.testing.assert_close(actual, expected)


def test_three_neuron_chain_preset_enables_clustering():
    chain = inspect(PACKAGE, {}, preset="three-neuron-chain")
    assert isinstance(chain.transformer, NeuronCluster)
    assert len(chain.transformer.cluster) == 3
