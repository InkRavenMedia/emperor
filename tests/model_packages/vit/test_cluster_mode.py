import pytest
import torch

from emperor.neuron import NeuronCluster
from model_runtime.inspection.materialization import materialize_inspection
from model_runtime.inspection.records import InspectionRequest
from models.catalog import model_package
from tests.model_packages.test_soft_moe_cli import cli_values


@pytest.mark.parametrize(
    "name", ["linear", "linear_adaptive", "expert_linear", "expert_linear_adaptive"]
)
def test_vit_package_can_enable_clustering_through_cli(name):
    package = model_package(f"vit/{name}")

    def build(**overrides):
        return materialize_inspection(
            package,
            InspectionRequest(
                preset="baseline",
                dataset="mnist",
                overrides={"image_patch_size": 14, "stack_num_layers": 1, **overrides},
            ),
        ).model.eval()

    assert package.runtime_defaults_spec.current_value("CLUSTER_FLAG") is False
    flags = cli_values(
        package,
        "--cluster-flag true --cluster-x-axis-total-neurons 2".split(),
    )
    plain = build()
    clustered = build(**flags)
    assert not isinstance(plain.transformer, NeuronCluster)
    assert isinstance(clustered.transformer, NeuronCluster)
    assert len(clustered.transformer.cluster) == 2
    assert [
        monitor.name for monitor in package.resolve_monitors(["neuron_cluster"])
    ] == ["neuron_cluster"]

    with torch.no_grad():
        result = clustered(torch.randn(1, 1, 28, 28))
    logits = result[0] if isinstance(result, tuple) else result
    assert logits.shape == (1, 10)
    assert torch.isfinite(logits).all()
