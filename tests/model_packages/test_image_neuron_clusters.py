import pytest
import torch

from emperor.datasets.text.bert_pretraining import WikiText103BertHierarchical
from emperor.neuron import NeuronCluster
from emperor.transformer import TransformerEncoderLayerState
from models.catalog import model_package


@pytest.mark.parametrize(
    "key",
    [
        "linears/linear",
        "linears/linear_adaptive",
        "experts/linear",
        "experts/linear_adaptive",
        "parametric/parametric_vector",
        "parametric/parametric_matrix",
        "parametric/parametric_generator",
        "mlp_mixer/linear",
        "mlp_mixer/linear_adaptive",
        "mlp_mixer/expert_linear",
        "mlp_mixer/expert_linear_adaptive",
    ],
)
def test_image_classifier_can_cluster_its_native_features(key):
    package = model_package(key)
    spec = package.runtime_defaults_spec
    assert spec.current_value("CLUSTER_FLAG") is False
    overrides = spec.parse_overrides(
        {"cluster_flag": True, "cluster_x_axis_total_neurons": 2}
    )
    configuration = package.build_configuration(config_overrides=overrides)
    model = package.build_model(configuration).eval()
    (cluster,) = (m for m in model.modules() if isinstance(m, NeuronCluster))
    assert len(cluster.cluster) == 2
    output = model(torch.randn(2, 1, 28, 28))
    logits = output[0] if isinstance(output, tuple) else output
    assert logits.shape == (2, 10)
    loss = logits.square().mean()
    assert torch.isfinite(loss)
    loss.backward()
    assert any(parameter.grad is not None for parameter in cluster.parameters())


def test_masked_word_mixer_keeps_padding_positions_across_learned_routes():
    package = model_package("mlp_mixer/expert_linear_adaptive")
    overrides = package.runtime_defaults_spec.parse_overrides(
        {
            "sequence_length": 8,
            "cluster_flag": True,
            "cluster_routing_mode": "LEARNED",
            "cluster_x_axis_total_neurons": 2,
        }
    )
    configuration = package.build_configuration(
        dataset=WikiText103BertHierarchical, config_overrides=overrides
    )
    model = package.build_model(configuration).eval()
    assert isinstance(model.transformer, NeuronCluster)
    padding = torch.tensor([[False, True, False, False, True, True, True, True]])
    hidden = torch.randn(1, padding.size(1), configuration.hidden_dim)
    with torch.no_grad():
        output = model.transformer(
            TransformerEncoderLayerState(hidden=hidden, key_padding_mask=padding)
        )
    assert isinstance(output, TransformerEncoderLayerState)
    torch.testing.assert_close(output.key_padding_mask, padding)
