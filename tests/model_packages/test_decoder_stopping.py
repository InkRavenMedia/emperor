import torch

from model_packages.test_attention_source_memory import configuration
from models.catalog import model_package


def test_gpt_stops_after_two_real_decoder_passes():
    package = model_package("gpt/linear")
    cfg = configuration(
        package.catalog_key,
        attn_source_memory_flag=False,
        recurrent_flag=True,
        recurrent_max_steps=4,
        recurrent_initial_iterations=4,
        decoder_token_kl_threshold=100.0,
    )
    model = package.build_model(cfg).eval()
    calls = []
    model.transformer.block_model.register_forward_hook(
        lambda m, x, y: calls.append(y.hidden.detach().clone())
    )
    with torch.no_grad():
        tokens = torch.tensor([[1, 2, 3], [2, 3, 4]])
        result, _ = model(tokens)
    assert len(calls) == 2
    assert result.shape == (2, 3, 16)


def test_translation_decoder_convergence_uses_target_mask():
    from model_packages.test_cluster_local_learning import _small_backbone

    package = model_package("transformer/linear")
    cfg = package.build_configuration(
        config_overrides=dict(
            _small_backbone("transformer"),
            batch_size=2,
            recurrent_flag=True,
            recurrent_max_steps=4,
            recurrent_initial_iterations=4,
            decoder_token_kl_threshold=100.0,
        )
    )
    model = package.build_model(cfg).eval()
    calls = []
    model.decoder.block_model.register_forward_hook(
        lambda m, x, y: calls.append(y.hidden.detach().clone())
    )
    with torch.no_grad():
        result, _ = model(
            torch.tensor([[1, 2, 3], [2, 3, 4]]), torch.tensor([[2, 3, 0], [2, 3, 4]])
        )
    assert len(calls) == 2
    assert result.shape == (2, 3, 32)
