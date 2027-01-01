import pytest
import torch

from emperor.neuron import NeuronCluster
from models.catalog import model_package
from tests.model_packages.test_soft_moe_cli import cli_values


@pytest.mark.parametrize(
    "variant", ["linear", "linear_adaptive", "expert_linear", "expert_linear_adaptive"]
)
def test_bert_cluster_preserves_token_positions_and_heads(variant):
    package = model_package(f"bert/{variant}")
    base = {
        "batch_size": 2,
        "input_dim": 32,
        "output_dim": 32,
        "hidden_dim": 16,
        "sequence_length": 5,
        "stack_num_layers": 1,
        "attn_num_heads": 4,
        "stack_dropout_probability": 0.0,
    }
    clustered = cli_values(
        package,
        "--cluster-flag true --cluster-routing-mode LEARNED "
        "--cluster-x-axis-total-neurons 2".split(),
    )
    plain = package.build_model(package.build_configuration(config_overrides=base))
    config = package.build_configuration(config_overrides=base | clustered)
    model = package.build_model(config).eval()
    assert not isinstance(plain.transformer, NeuronCluster)
    assert isinstance(model.transformer, NeuronCluster)
    assert len(model.transformer.cluster) == 2

    tokens = torch.tensor([[2, 14, 7, 9, 3], [2, 11, 14, 5, 3]])
    mask = tokens != 14
    with torch.no_grad():
        changed = tokens.masked_fill(~mask, 15)
        mlm, nsp, loss = model(tokens, mask, torch.zeros_like(tokens))
        changed_mlm, changed_nsp, _ = model(changed, mask, torch.zeros_like(tokens))
    assert mlm.shape == (2, 5, 32)
    assert nsp.shape == (2, 2)
    assert torch.isfinite(loss)
    torch.testing.assert_close(mlm[mask], changed_mlm[mask])
    torch.testing.assert_close(nsp, changed_nsp)


@pytest.mark.parametrize("enabled", [True, False])
def test_causal_bert_rejects_learned_whole_sequence_routing(enabled):
    package = model_package("bert/linear")
    preset = package.resolve_preset("causal")
    clustered = cli_values(
        package,
        "--cluster-flag true --cluster-routing-mode LEARNED".split(),
        preset="causal",
    )
    with pytest.raises(ValueError, match="Causal attention"):
        package.build_configuration(
            preset, config_overrides={**clustered, "attn_enabled_flag": enabled}
        )
