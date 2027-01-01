import pytest
import torch

from emperor.datasets.text.language_modeling import WikiText103Hierarchical
from emperor.experts import SoftMixtureOfExpertsConfig
from emperor.neuron import NeuronCluster
from emperor.transformer import TransformerDecoderLayerState
from emperor.transformer.hierarchical import HierarchicalLanguageModelBatch
from models.catalog import model_package
from models.cli_selection import resolve_cli_selection
from models.experiment_cli_parser import get_experiment_parser
from tests.model_packages.test_gpt_soft_attention import assert_causal_feed_forward

_GPT_PACKAGES = ("linear", "linear_adaptive", "expert_linear", "expert_linear_adaptive")


def _build(name, *, hierarchical=False, **options):
    package = model_package(f"gpt/{name}")
    preset = "hierarchical" if hierarchical else "baseline"
    args = get_experiment_parser(package).parse_args(
        [
            "--preset",
            preset,
            "--cluster-flag",
            "true",
            "--cluster-x-axis-total-neurons",
            "2",
        ]
    )
    selection = resolve_cli_selection(
        args, package, package.preset_type, build_monitor_callbacks=False
    )
    overrides = {
        **selection.config_overrides,
        "batch_size": 2,
        "sequence_length": 4,
        "hidden_dim": 8,
        "input_dim": 256,
        "output_dim": 256,
        "attn_num_heads": 2,
        "ff_stack_hidden_dim": 8,
        "stack_num_layers": 1,
        "stack_dropout_probability": 0.0,
        "embedding_dropout_probability": 0.0,
    }
    if name.startswith("expert_"):
        overrides.update(
            num_experts=2,
            top_k=1,
            sampler_normalize_probabilities_flag=False,
            capacity_factor=0.0,
            expert_stack_hidden_dim=8,
            router_stack_hidden_dim=8,
        )
    if hierarchical:
        overrides.update(
            hierarchical_byte_embedding_dim=8,
            hierarchical_byte_num_heads=2,
            hierarchical_byte_feed_forward_dim=16,
            hierarchical_max_token_bytes=8,
        )
    config = package.build_configuration(
        package.resolve_preset(preset),
        dataset=WikiText103Hierarchical if hierarchical else None,
        config_overrides={**overrides, **options},
    )
    return package.build_model(config).eval()


@pytest.mark.parametrize("name", _GPT_PACKAGES)
def test_clustered_gpt_preserves_causal_token_logits(name):
    model = _build(name)
    assert isinstance(model.transformer, NeuronCluster)
    assert len(model.transformer.cluster) == 2
    tokens = torch.tensor([[2, 3, 4, 5], [2, 3, 8, 9]])
    logits, loss = model(tokens, attention_mask=torch.ones_like(tokens))
    assert torch.isfinite(loss)
    torch.testing.assert_close(logits[0, :2], logits[1, :2])
    assert not torch.allclose(logits[0, 2:], logits[1, 2:])

    state, trace = model.transformer(
        TransformerDecoderLayerState(hidden=torch.randn(1, 4, 8)), return_trace=True
    )
    assert isinstance(state, TransformerDecoderLayerState)
    assert len(trace.steps) == 1


@pytest.mark.parametrize("name", _GPT_PACKAGES)
def test_clustered_gpt_keeps_causal_soft_moe_without_self_attention(name):
    torch.manual_seed(83)
    model = _build(
        name,
        attn_enabled_flag=False,
        expert_option=SoftMixtureOfExpertsConfig,
        soft_moe_num_experts=2,
        soft_moe_slots_per_expert=2,
    )
    assert isinstance(model.transformer, NeuronCluster)
    assert len(model.transformer.cluster) == 2
    assert_causal_feed_forward(model)


def test_hierarchical_gpt_still_requires_attention_in_its_backbone():
    with pytest.raises(ValueError, match="backbone_config requires .*self-attention"):
        _build("linear", hierarchical=True, attn_enabled_flag=False)


@pytest.mark.parametrize("name", _GPT_PACKAGES)
def test_clustered_hierarchical_gpt_keeps_its_byte_decoder_and_causal_backbone(name):
    model = _build(name, hierarchical=True)
    assert isinstance(model.hierarchical_model.backbone, NeuronCluster)
    batch = HierarchicalLanguageModelBatch.collate(
        [
            {
                "context_texts": ["", "a", "b"],
                "target_texts": ["a", "b", "d"],
                "bos_mask": [True, False, False],
            },
            {
                "context_texts": ["", "a", "c"],
                "target_texts": ["a", "b", "e"],
                "bos_mask": [True, False, False],
            },
        ]
    )
    output = model(batch)
    assert torch.isfinite(output.logits).all()
    assert torch.isfinite(output.loss)
    offsets = output.token_offsets
    torch.testing.assert_close(
        output.logits[offsets[0] : offsets[2]], output.logits[offsets[3] : offsets[5]]
    )
