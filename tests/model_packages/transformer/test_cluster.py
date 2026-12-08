import pytest
import torch

from emperor.neuron import NeuronCluster
from models.catalog import model_package
from tests.model_packages.test_soft_moe_cli import cli_values


@pytest.mark.parametrize(
    "variant", ["linear", "linear_adaptive", "expert_linear", "expert_linear_adaptive"]
)
def test_transformer_cluster_preserves_the_translation_decoder(variant):
    package = model_package(f"transformer/{variant}")
    base = {
        "batch_size": 2,
        "vocab_size": 32,
        "model_dim": 16,
        "source_sequence_length": 5,
        "target_sequence_length": 4,
        "encoder_num_layers": 1,
        "decoder_num_layers": 1,
        "attn_num_heads": 4,
        "ff_stack_hidden_dim": 16,
        "dropout_probability": 0.0,
    }
    clustered = cli_values(
        package,
        "--cluster-flag true --cluster-routing-mode LEARNED "
        "--cluster-x-axis-total-neurons 2".split(),
    )
    plain = package.build_model(package.build_configuration(config_overrides=base))
    config = package.build_configuration(config_overrides=base | clustered)
    model = package.build_model(config).eval()
    assert not isinstance(plain.encoder, NeuronCluster)
    assert isinstance(model.encoder, NeuronCluster)
    assert len(model.encoder.cluster) == 2
    assert type(model.decoder) is type(plain.decoder)

    pad = config.experiment_config.pad_token_id
    source = torch.tensor([[2, pad, 7, 9, 3], [2, 11, pad, 5, 3]])
    target = torch.tensor([[2, 8, 3], [2, 10, 3]])
    with torch.no_grad():
        _, padding, _ = model._encode(source)
        logits, loss = model(source, target)
        changed = target.clone()
        changed[:, -1] = 17
        changed_logits, _ = model(source, changed)
    torch.testing.assert_close(padding, source.eq(pad))
    assert logits.shape == (2, 3, 32)
    assert torch.isfinite(loss)
    torch.testing.assert_close(logits[:, :-1], changed_logits[:, :-1])
