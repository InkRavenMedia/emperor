"""Shared validation for padding-only projected methods and self-only token mixers."""

from dataclasses import replace

import pytest
import torch

from emperor import attention
from tests.support.attention import build_attention_config


def selected(kind):
    if kind == "projected":
        return build_attention_config(
            attention.LinearAttentionConfig,
            num_heads=2,
            embedding_dim=4,
            batch_size=2,
            target_sequence_length=5,
            source_sequence_length=5,
            batch_first_flag=True,
            causal_attention_mask_flag=True,
        )
    return attention.FourierMixerConfig(
        embedding_dim=4, sequence_length=5, batch_first_flag=True
    )


@pytest.mark.parametrize("kind", ["token", "projected"])
def test_padding_and_identity_checked_before_execution(kind):
    cfg = selected(kind)
    layer = cfg.build()
    x = torch.randn(2, 5, 4)
    for mask in [
        torch.ones(2, 5) * -0.1,
        torch.full((2, 5), float("nan")),
        torch.ones(2, 5, dtype=torch.long),
        torch.ones(3, 5, dtype=torch.bool),
    ]:
        with pytest.raises((ValueError, TypeError, RuntimeError)):
            layer.validate_attention_masks(x, x, mask, None)
        with pytest.raises((ValueError, TypeError, RuntimeError)):
            layer(x, x, x, k_padding_mask=mask)
    with pytest.raises((ValueError, RuntimeError), match="attention.mask|pair"):
        layer.validate_attention_masks(x, x, None, torch.ones(5, 5, dtype=torch.bool))
    with pytest.raises((ValueError, RuntimeError), match="static"):
        layer(x, x, x, static_k=x)
    with pytest.raises((ValueError, RuntimeError), match="same|shared|self"):
        layer(x, x.clone(), x)


@pytest.mark.parametrize("batch_first", [False, True])
def test_token_mixer_restores_unbatched_layout_and_masks_padding(batch_first):
    cfg = replace(selected("token"), batch_first_flag=batch_first)
    layer = cfg.build()
    x = torch.randn(5, 4, requires_grad=True)
    excluded = torch.tensor([False, False, True, False, True])
    out, weights, loss = layer(x, x, x, k_padding_mask=excluded)
    assert weights is None and loss is None
    batched = x.unsqueeze(0 if batch_first else 1)
    padded = batched.masked_fill(
        (excluded[None, :] if batch_first else excluded[:, None]).unsqueeze(-1),
        float("nan"),
    )
    result = layer(
        padded,
        padded,
        padded,
        k_padding_mask=torch.zeros(1, 5).masked_fill(excluded, -torch.inf),
    )[0]
    torch.testing.assert_close(result.squeeze(0 if batch_first else 1), out)
    assert not out[excluded].any()
    assert not torch.autograd.grad(out.square().sum(), x)[0][excluded].any()


@pytest.mark.parametrize(
    "field,bad",
    [
        ("embedding_dim", True),
        ("sequence_length", -1),
        ("batch_first_flag", 1),
        ("causal_attention_mask_flag", "false"),
        ("target_dtype", torch.int32),
    ],
)
def test_token_mixer_bad_settings_rejected_early(field, bad):
    cfg = replace(selected("token"), **{field: bad})
    before = torch.random.get_rng_state()
    with pytest.raises((ValueError, TypeError), match=field):
        cfg.build()
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize(
    "settings",
    [
        {"dropout_probability": 0.2},
        {"zero_attention_flag": True},
        {"add_key_value_bias_flag": True},
    ],
)
def test_summary_settings_no_dense_fallback(settings):
    cfg = replace(selected("projected"), **settings)
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError):
        cfg.build()
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize("kind", ["token", "projected"])
def test_monitor_reports_actual_outputs_without_fictitious_scores_after_failure_or_reentry(
    kind,
):
    from tests.support.monitor import CaptureLightningModule, TrainerStub

    model = selected(kind).build()
    container = CaptureLightningModule(layer=model)
    monitor = attention.AttentionMonitorCallback(log_every_n_steps=1)
    trainer = TrainerStub()
    baseline_keys = tuple(model.state_dict())
    x = torch.randn(2, 5, 4, requires_grad=True)
    reference = model(x, x, x)[0]
    monitor.on_fit_start(trainer, container)
    try:
        assert monitor._tracker_manager.module_names == ("layer",)
        with pytest.raises((ValueError, RuntimeError)):
            model(x, x, x, attention_mask=torch.ones(5, 5, dtype=torch.bool))
        nested = []

        def reenter(_module, _args):
            hook.remove()
            y = x.detach().clone()
            nested.append(model(y, y, y)[0])

        with model.register_forward_pre_hook(reenter) as hook:
            result = model(x, x, x)[0]
        torch.testing.assert_close(result, reference)
        torch.testing.assert_close(nested[0], reference)
        assert not any(
            ("probability" in tag and "dropout" not in tag)
            or "entropy" in tag
            or "approximate" in tag
            for tag in container.logged_tags
        )
        assert container.logged_tags.count("layer/attention/output_norm") == 2
        assert all(
            not value.requires_grad
            for _, value in container.logged
            if isinstance(value, torch.Tensor)
        )
    finally:
        monitor.on_fit_end(trainer, container)
    assert monitor._tracker_manager.module_names == ()
    assert "forward" not in vars(model)
    assert tuple(model.state_dict()) == baseline_keys
    assert torch.isfinite(torch.autograd.grad(result.sum(), x)[0]).all()


@pytest.mark.parametrize("prefix,pooled", [(0, False), (1, False), (1, True)])
def test_autocast_restores_query_dtype_across_special_token_policies(prefix, pooled):
    model = attention.DepthwiseMixerConfig(
        embedding_dim=3,
        sequence_length=7,
        batch_first_flag=True,
        special_tokens=prefix,
        special_token_pool_flag=pooled,
    ).build()
    x = torch.randn(2, 7, 3, requires_grad=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = model(x, x, x)[0]
    assert out.dtype == x.dtype
    assert torch.autograd.grad(out.sum(), x)[0].isfinite().all()


@pytest.mark.parametrize(
    "kind", [attention.IndependentAttentionConfig, attention.LinearAttentionConfig]
)
def test_projected_mixer_preserves_input_dtype_with_cpu_autocast(kind):
    layer = build_attention_config(
        kind,
        batch_size=2,
        embedding_dim=4,
        num_heads=2,
        target_sequence_length=5,
        source_sequence_length=5,
        batch_first_flag=True,
    ).build()
    x = torch.randn(2, 5, 4, requires_grad=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = layer(x, x, x)[0]
    assert out.dtype == x.dtype
    assert torch.autograd.grad(out.sum(), x)[0].isfinite().all()


@pytest.mark.parametrize(
    "kind", [attention.LinearAttentionConfig, attention.DifferentialAttentionConfig]
)
def test_summary_and_signed_paths_allow_meta_shape_inspection(kind):
    layer = (
        build_attention_config(
            kind,
            batch_size=2,
            num_heads=2,
            embedding_dim=4,
            target_sequence_length=5,
            source_sequence_length=5,
            batch_first_flag=True,
        )
        .build()
        .to("meta")
    )
    x = torch.empty(2, 5, 4, device="meta")
    output, weights, loss = layer(x, x, x)
    assert (
        output.shape == x.shape and output.is_meta and weights is None and loss is None
    )
