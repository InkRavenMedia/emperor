from dataclasses import replace
from unittest.mock import patch

import pytest
import torch

from emperor.layers import RecurrentCompressionConfig
from model_packages.test_attention_source_memory import configuration
from models._cluster_tensor import _TensorNucleusConfig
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


def _compressed_token_readout():
    package = model_package("gpt/linear")
    config = configuration(
        package.catalog_key,
        attn_source_memory_flag=False,
        recurrent_flag=True,
        recurrent_max_steps=4,
        recurrent_initial_iterations=4,
        decoder_token_kl_threshold=100.0,
    )
    model = package.build_model(config).eval()
    recurrent = model.transformer
    compressed = replace(
        recurrent.cfg.block_config,
        compression_config=RecurrentCompressionConfig(max_slots=2),
    )
    model.transformer = compressed.build().eval()
    model.transformer.layers[0] = recurrent
    head = model_package("linears/linear").build_configuration(
        config_overrides={
            "hidden_dim": 8,
            "batch_size": 2,
            "stack_num_layers": 1,
            "cluster_flag": True,
            "cluster_max_steps": 1,
            "cluster_growth_threshold": 999,
        }
    )
    adapter = _TensorNucleusConfig(
        input_dim=8, output_dim=8, model_config=head.experiment_config.model_config
    ).build()
    model.lm_head = torch.nn.Sequential(adapter, model.lm_head)
    return model, recurrent, adapter.body.cluster


@pytest.mark.parametrize(
    "stopping,eval_child", [(True, False), (False, False), (True, True)]
)
@torch.no_grad()
def test_compressed_decoder_checks_shared_readout_before_skipping_padding(
    stopping, eval_child
):
    model, recurrent, readout = _compressed_token_readout()
    if not stopping:
        recurrent.stopping_config = recurrent.step.stopping_config = None
    if eval_child:
        readout.eval()
    tokens = torch.tensor([[1, 2, 3], [2, 3, 4]])
    with (
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=2),
        patch("torch.distributed.get_rank", return_value=0),
        patch("torch.distributed.all_reduce") as reduced,
        patch.object(recurrent, "forward", wraps=recurrent.forward) as visited,
    ):
        for lengths in ([0, 0], [2, 1], [3, 3]):
            mask = torch.arange(3)[None, :] < torch.tensor(lengths)[:, None]
            if stopping and not eval_child:
                with pytest.raises(ValueError, match="nested"):
                    model(tokens, attention_mask=mask)
                visited.assert_not_called()
            else:
                logits, _ = model(tokens, attention_mask=mask)
                assert logits.shape == (2, 3, 16) and logits.isfinite().all()
        assert reduced.call_count == (0 if stopping else 3)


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
