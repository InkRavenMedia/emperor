"""CLI and real catalog selection across dense, adaptive and expert builders."""

import pytest
import torch

from emperor import attention as A
from emperor.augmentations.adaptive_parameters import AdditiveDynamicBiasConfig
from emperor.linears import LinearLayerConfig
from model_runtime.packages.configuration import serialize_config_value
from models.catalog import model_package
from tests.model_packages.test_attention_source_memory import (
    PACKAGES,
    configuration,
    run_model,
)
from tests.model_packages.test_grouped_attention_memory import parse_overrides


@pytest.mark.parametrize("name", PACKAGES)
def test_catalog_preserves_feed_forward_and_routes_cli_selection(name):
    torch.manual_seed(234)
    package = model_package(name)
    settings = dict(attn_source_memory_flag=False, attn_source_memory_chunk_size=None)
    if "adaptive" in name:
        settings.update(bias_option_flag=True, bias_option=AdditiveDynamicBiasConfig)
    base = package.build_model(configuration(name, **settings))
    template = A.LinearAttentionConfig(epsilon=0.005, chunk_size=3)
    output = LinearLayerConfig(bias_flag=False)
    options = parse_overrides(
        name,
        "--attention-option",
        "LinearAttentionConfig",
        "--attn-variant-config",
        serialize_config_value(template),
        "--attn-output-model-config",
        serialize_config_value(output),
        "--attn-weight-dropout-probability",
        "0",
    )
    assert options["attention_option"] is A.LinearAttentionConfig
    assert options["attn_variant_config"] == template
    assert options["attn_output_model_config"] == output
    model = package.build_model(configuration(name, **settings, **options)).eval()
    baseline = (
        A.SparseTopKAttentionConfig if "expert" in name else A.SelfAttentionConfig
    )
    assert any(type(m) is baseline().registry_owner() for m in base.modules())
    assert not any(type(m) is baseline().registry_owner() for m in model.modules())
    (layer,) = (m for m in model.modules() if type(m) is template.registry_owner())
    assert (
        layer.cfg.epsilon == 0.005
        and layer.cfg.chunk_size == 3
        and layer.cfg.output_model_config == output
    )

    def ff(model):
        return {
            key: tuple(p.shape)
            for key, p in model.named_parameters()
            if "feed_forward" in key
        }

    assert ff(base) and ff(model) == ff(base)
    if "expert" in name:
        assert any("expert" in key for key in ff(model))
    events = []

    def record(module, args, result):
        events.append(module)

    with layer.register_forward_hook(record):
        outputs = run_model(model, name)
    assert events == [layer]
    loss = sum(
        item.square().mean() for item in outputs if isinstance(item, torch.Tensor)
    )
    loss.backward()
    assert loss.isfinite()
    assert layer.projector.output_model.weight_params.grad.isfinite().all()
    assert layer.projector.output_model.weight_params.grad.any()


@pytest.mark.parametrize("name", [name for name in PACKAGES if "expert" in name])
def test_expert_attention_specific_controls_cannot_be_ignored(name):
    with pytest.raises(ValueError, match="expert key/value"):
        configuration(
            name,
            attention_option=A.LinearAttentionConfig,
            attn_source_memory_flag=False,
            expert_attention_use_kv_expert_models_flag=True,
        )


def test_real_bert_projection_losses_are_preserved_exactly_once():
    from tests.unit.test_attention_projection_roles import _penalized_expert

    template, _ = _penalized_expert()
    package = model_package("bert/linear")
    overrides = {
        f"attn_{role}_model_config": template
        for role in ("query", "key", "value", "output")
    }
    model = package.build_model(
        configuration(
            "bert/linear",
            attention_option=A.LinearAttentionConfig,
            attn_source_memory_flag=False,
            **overrides,
        )
    ).eval()
    (layer,) = (
        m
        for m in model.modules()
        if type(m) is A.LinearAttentionConfig().registry_owner()
    )
    terms = []

    def record(module, args, state):
        terms.append(state.loss)

    handles = [
        getattr(layer.projector, name + "_model").register_forward_hook(record)
        for name in ("query", "key", "value", "output")
    ]
    ids = torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1]])
    padding = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]])
    try:
        _, _, loss = model(ids, padding, torch.zeros_like(ids))
    finally:
        for handle in handles:
            handle.remove()
    assert len(terms) == 4 and all(
        term.requires_grad and term.item() > 0 for term in terms
    )
    torch.testing.assert_close(loss, sum(terms))
    derivatives = torch.autograd.grad(loss, terms)
    assert all(t.item() == 1 for t in derivatives)
