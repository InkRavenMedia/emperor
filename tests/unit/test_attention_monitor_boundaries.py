"""Public monitor behavior for real attention, token mixing and nested module calls."""

from contextlib import contextmanager
from dataclasses import replace
from weakref import ref

import pytest
import torch
from torch.nn.modules.module import register_module_forward_pre_hook

from emperor import attention
from emperor.attention._monitoring.diagnostics import (
    AttentionDiagnostics,
    AttentionMonitorAdapter,
    AttentionObservation,
)
from emperor.attention._monitoring.instrumentation import (
    AttentionMethodInstrumentation,
    AttentionMethodObserver,
)
from emperor.attention._monitoring.manager import AttentionDiagnosticsTrackerManager
from tests.support.attention import build_attention_config
from tests.support.monitor import CaptureLightningModule, TrainerStub
from tests.unit.test_attention_model_mixer import _mixer_config


@contextmanager
def observed(layer, **settings):
    host = CaptureLightningModule(layer=layer)
    monitor = attention.AttentionMonitorCallback(**settings)
    trainer = TrainerStub()
    monitor.on_fit_start(trainer, host)
    try:
        yield host
    finally:
        monitor.on_fit_end(trainer, host)
        assert not monitor._tracker_manager.module_names
        assert monitor._tracker_manager.hook_count == 0


def _projected(kind=attention.SelfAttentionConfig, **options):
    config = build_attention_config(
        kind,
        embedding_dim=4,
        batch_size=2,
        num_heads=2,
        target_sequence_length=5,
        source_sequence_length=5,
        return_attention_weights_flag=True,
        batch_first_flag=True,
    )
    return replace(config, **options).build()


@pytest.mark.parametrize("kind", ["mixer", "fourier", "depthwise"])
@pytest.mark.parametrize("batch_first", [False, True])
@pytest.mark.parametrize("positional", [False, True])
@pytest.mark.parametrize("additive", [False, True])
def test_token_padding_is_measured_independently_of_layout_or_mask_spelling(
    kind, batch_first, positional, additive
):
    options = dict(batch_first_flag=batch_first, sequence_length=5, embedding_dim=4)
    layer = {
        "mixer": _mixer_config,
        "fourier": attention.FourierMixerConfig,
        "depthwise": attention.DepthwiseMixerConfig,
    }[kind](**options).build()
    x = torch.randn(2, 5, 4)
    if not batch_first:
        x = x.transpose(0, 1)
    padding = torch.tensor(
        [[False, True, False, False, False], [True, False, False, False, True]]
    )
    mask = (
        torch.zeros_like(padding, dtype=x.dtype).masked_fill(padding, -torch.inf)
        if additive
        else padding
    )
    with observed(layer) as host:
        if positional:
            layer(x, x, x, mask)
        else:
            layer(q=x, k=x, v=x, k_padding_mask=mask)
        torch.testing.assert_close(
            host.logged_value("layer/attention/token_padding_fraction"),
            torch.tensor(0.3),
        )
        torch.testing.assert_close(
            host.logged_value("layer/attention/mask_coverage"), torch.tensor(0.3)
        )
        assert host.logged_value("layer/attention/configured_dropout_probability") == 0
        assert not any(
            term in tag
            for term in ("entropy", "norm_mean", "weight_zero", "dropout_zero")
            for tag in host.logged_tags
        )
        layer(x, x, x)
        assert host.logged_value("layer/attention/mask_coverage").item() == 0
        assert (
            not host.logger.experiment.histograms and not host.logger.experiment.images
        )


@pytest.mark.parametrize("key", ["history_size", "log_every_n_steps"])
@pytest.mark.parametrize("value", [True, False, 1.0, 1.5, -1.5, "3"])
def test_monitor_dimensions_require_integer_counts_before_attachment(key, value):
    with pytest.raises(TypeError, match=key):
        attention.AttentionMonitorCallback(**{key: value})


def test_missing_step_defaults_to_zero_and_missing_logger_keeps_scalars():
    layer = _projected(dropout_probability=0.25).eval()
    x = torch.randn(2, 5, 4)
    with observed(layer) as host:
        del host.global_step
        layer(x, x, x)
        experiment = host.logger.experiment
        assert experiment.histograms and experiment.images
        assert {entry[2] for entry in experiment.histograms + experiment.images} == {0}
        del host.logger
        layer(x, x, x)
        tag = "layer/attention/configured_dropout_probability"
        assert host.logged_tags.count(tag) == 2
        assert host.logged_value(tag) == 0.25


def test_one_token_observation_keeps_single_logit_and_padding_statistics():
    layer = _projected(num_heads=1).eval()
    x = torch.ones(1, 1, 4)
    with observed(layer) as host:
        layer(x, x, x, k_padding_mask=torch.tensor([[False]]))
        assert host.logged_value("layer/attention/token_padding_fraction") == 0
        assert host.logged_value("layer/attention/finite_raw_logit_mean").isfinite()
        assert host.logged_value("layer/attention/finite_raw_logit_std") == 0


def test_dropout_statistics_stay_float32_under_double_default():
    observation = AttentionObservation(
        normalized_attention_weights=torch.tensor([[[0.25, 0.25, 0.5]]]),
        exact_attention_weights=torch.tensor([[[0.0, 0.5, 1.0]]]),
    )
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        metrics = AttentionDiagnostics().calculate(
            observation, num_heads=1, configured_dropout_probability=0.5
        )
    finally:
        torch.set_default_dtype(previous)
    torch.testing.assert_close(
        metrics.dropout_zero_fraction, torch.tensor(1 / 3, dtype=torch.float32)
    )


@pytest.mark.parametrize("training", [False, True])
@pytest.mark.parametrize(
    "norm",
    [
        attention.AttentionNormalizerOptions.SOFTMAX,
        attention.AttentionNormalizerOptions.SPARSEMAX,
    ],
)
def test_observed_dropout_counts_only_eligible_probabilities_and_keeps_raw_zeros(
    training, norm
):
    torch.manual_seed(322)
    layer = _projected(
        causal_attention_mask_flag=True, normalizer=norm, dropout_probability=0.4
    )
    x = torch.randn(2, 5, 4, requires_grad=True)
    mask = torch.tensor([[0, -torch.inf, 0, -0.75, 0], [0, 0, 0, 0, 0]], dtype=x.dtype)
    pair = torch.zeros(5, 5)
    pair[1, 0] = -torch.inf
    pair[1, 1] = -torch.inf
    pair[3, 0] = 1_000  # Force zero softmax probabilities even on unmasked positions.
    layer.eval()
    before = layer(x, x, x, mask, pair)[1].detach()
    layer.train(training)
    torch.manual_seed(100)
    expected = layer(x, x, x, mask, pair)
    cotangent = torch.randn_like(x)
    leaves = (x, *layer.parameters())
    expected_gradient = torch.autograd.grad(expected[0], leaves, cotangent)
    with observed(layer) as host:
        torch.manual_seed(100)
        measured = layer(x, x, x, mask, pair)
        torch.testing.assert_close(measured, expected, rtol=0, atol=0)
        torch.testing.assert_close(
            torch.autograd.grad(measured[0], leaves, cotangent),
            expected_gradient,
            rtol=0,
            atol=0,
        )
        support = before > 0
        assert not bool(support[:, :, 3, 2].any())
        after = measured[1].detach()
        observed_fraction = (after[support] == 0).float().mean()
        assert bool(observed_fraction > 0) == training
        torch.testing.assert_close(
            host.logged_value("layer/attention/dropout_zero_fraction"),
            observed_fraction,
        )
        torch.testing.assert_close(
            host.logged_value("layer/attention/weight_zero_fraction"),
            (after == 0).float().mean(),
        )
        torch.testing.assert_close(
            host.logged_value("layer/attention/token_padding_fraction"),
            torch.tensor(0.1),
        )
        merged = (pair != 0) | torch.ones_like(pair, dtype=torch.bool).triu(diagonal=1)
        affected = merged.unsqueeze(0) | (mask != 0).unsqueeze(1)
        torch.testing.assert_close(
            host.logged_value("layer/attention/mask_coverage"), affected.float().mean()
        )


def test_unavailable_dropout_support_is_omitted_and_raw_zero_fraction_is_reported():
    layer = _projected(dropout_probability=0.75)
    x = torch.randn(2, 5, 4)
    with observed(layer) as host:
        layer(x, x, x, k_padding_mask=torch.ones(2, 5, dtype=torch.bool))
        assert "layer/attention/dropout_zero_fraction" not in host.logged_tags
        assert host.logged_value("layer/attention/weight_zero_fraction").item() == 1
        assert host.logged_value("layer/attention/mask_coverage").item() == 1


def test_complete_dropout_still_has_measurable_support():
    layer = _projected(dropout_probability=1.0, return_attention_weights_flag=False)
    x = torch.randn(2, 5, 4)
    with observed(layer) as host:
        _, weights, _ = layer(x, x, x)
        assert weights is None
        assert host.logged_value("layer/attention/dropout_zero_fraction").item() == 1
        assert host.logged_value("layer/attention/weight_zero_fraction").item() == 1


@pytest.mark.parametrize(
    "kind",
    [
        attention.SelfAttentionConfig,
        attention.LinearAttentionConfig,
        attention.FourierMixerConfig,
    ],
)
@pytest.mark.parametrize("positional", [False, True])
def test_earlier_rejected_nested_pre_hook_preserves_both_active_observers(
    kind, positional
):
    if kind is attention.FourierMixerConfig:
        layer = kind(embedding_dim=4, sequence_length=5, batch_first_flag=True).build()
    else:
        layer = _projected(kind)
    x = torch.randn(2, 5, 4)
    replacement = x * 2
    padding = torch.zeros(2, 5, dtype=torch.bool)
    padding[1, 3] = True
    expected = layer(replacement, replacement, replacement, padding)[0]

    def reject(module, args):
        raise RuntimeError("before nested capture")

    def reenter(module, args, kwargs):
        with module.register_forward_pre_hook(reject, prepend=True):
            with pytest.raises(RuntimeError, match="before nested capture"):
                module(*args, **kwargs)
        return (replacement, replacement, replacement), {"k_padding_mask": padding}

    with (
        observed(layer, log_every_n_steps=1) as first,
        observed(layer, log_every_n_steps=2) as second,
    ):
        with layer.register_forward_pre_hook(reenter, with_kwargs=True):
            if positional:
                output = layer(x, x, x)[0]
            else:
                output = layer(q=x, k=x, v=x)[0]
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        for host in (first, second):
            assert host.logged_tags.count("layer/attention/output_norm") == 1
            torch.testing.assert_close(
                host.logged_value("layer/attention/output_norm"), expected.norm()
            )
            torch.testing.assert_close(
                host.logged_value("layer/attention/token_padding_fraction"),
                torch.tensor(0.1),
            )
            host.global_step = 1
        layer.forward(x, x, x)
        layer(x, x, x)
        assert first.logged_tags.count("layer/attention/output_norm") == 2
        assert second.logged_tags.count("layer/attention/output_norm") == 1
    assert "forward" not in vars(layer)


@pytest.mark.parametrize("stage", ["before", "during", "after"])
def test_failed_calls_cannot_consume_or_orphan_an_observer(stage):
    layer = _projected()
    x = torch.randn(2, 5, 4)
    padding = torch.zeros(2, 5, dtype=torch.bool)
    reference = layer(x, x, x)[0]
    samples = []
    observations = []

    def sample():
        samples.append(True)
        return True

    def record(name, module, observation):
        observations.append(observation)

    def replace_arguments(module, args, kwargs):
        return (x, x, x), {"k_padding_mask": padding}

    def reject(module, args):
        raise RuntimeError("rejected nested call")

    def reject_after_replacement(*unused):
        with (
            layer.register_forward_pre_hook(replace_arguments, with_kwargs=True),
            layer.register_forward_pre_hook(reject),
            pytest.raises(RuntimeError, match="rejected nested call"),
        ):
            layer(x, x, x)

    def reject_before_observer(module, args, output):
        with (
            layer.register_forward_pre_hook(reject, prepend=True),
            pytest.raises(RuntimeError, match="rejected nested call"),
        ):
            layer(x, x, x)

    manager = AttentionDiagnosticsTrackerManager()
    post_hook = (
        layer.register_forward_hook(reject_before_observer)
        if stage == "after"
        else None
    )
    try:
        manager.attach("layer", layer, sample, record)
        if stage == "before":
            reject_after_replacement()
            assert not observations
        elif stage == "during":
            with layer.projector.qkv_model.register_forward_pre_hook(
                reject_after_replacement
            ):
                layer(x, x, x)
        else:
            layer(x, x, x)
        if stage != "before":
            assert len(observations) == 1
            torch.testing.assert_close(observations[0].restored_output, reference)
        sample_count = len(samples)
        layer.forward(x, x, x)
        assert len(samples) == sample_count
        layer(x, x, x)
        assert len(samples) == sample_count + 1
        assert len(observations) == (1 if stage == "before" else 2)
    finally:
        if post_hook is not None:
            post_hook.remove()
        manager.detach()


def test_rejection_before_global_capture_preserves_in_progress_forward():
    layer = _projected()
    manager = AttentionDiagnosticsTrackerManager()
    x = torch.randn(2, 5, 4)
    padding = torch.zeros(2, 5, dtype=torch.bool)
    padding[1, 0] = True
    expected = layer(x, x, x, padding)[0]
    observations = []
    nested = x.clone()

    def reject_nested(module, args):
        if module is layer and args[0] is nested:
            raise RuntimeError("before nested global capture")

    def call_again(module, args):
        with pytest.raises(RuntimeError, match="before nested global capture"):
            layer(nested, nested, nested)

    try:
        # This global hook predates the monitor, so a failed nested invocation
        # reaches its finalizer without getting a fresh capture.
        with register_module_forward_pre_hook(reject_nested):
            manager.attach(
                "layer",
                layer,
                lambda: True,
                lambda name, module, observation: observations.append(observation),
            )
            with layer.projector.qkv_model.register_forward_pre_hook(call_again):
                actual = layer(x, x, x, padding)[0]
        torch.testing.assert_close(actual, expected)
        assert len(observations) == 1
        torch.testing.assert_close(observations[0].restored_output, expected)
        torch.testing.assert_close(observations[0].key_padding_mask, padding)
    finally:
        manager.detach()


def test_three_shared_observers_keep_distinct_stage_subscriptions_and_cleanup():
    layer = _projected()
    linear = _projected(attention.LinearAttentionConfig)
    instrumentation = AttentionMethodInstrumentation()
    manager = AttentionDiagnosticsTrackerManager(instrumentation)
    x = torch.randn(2, 5, 4)
    records = {}

    def record(name, module, observation):
        records[name] = observation

    try:
        for name in ("first", "second", "third"):
            manager.attach(name, layer, lambda: True, record)
        # The same projection, processor and three weight stages serve each
        # observer. Linear attention has just the projection and processor.
        assert manager.subscription_count == 3 * 5
        manager.attach("linear", linear, lambda: True, record)
        assert manager.subscription_count == 3 * 5 + 2
        assert manager.hook_count == 5
        expected = layer(x, x, x)[0]
        linear(x, x, x)
        assert set(records) == {"first", "second", "third", "linear"}
        for name in ("first", "second", "third"):
            torch.testing.assert_close(records[name].restored_output, expected)
            assert records[name].raw_attention_logits is not None
            assert records[name].normalized_attention_weights is not None
            assert records[name].exact_attention_weights is not None
        adapter = AttentionMonitorAdapter.for_module(linear)
        assert adapter.allow_approximation is False
        metrics = AttentionDiagnostics(adapter).calculate(
            records["linear"], num_heads=2, configured_dropout_probability=0.0
        )
        assert metrics.weight_source is None and metrics.per_head_entropy is None
    finally:
        manager.detach()
    assert (
        manager.subscription_count
        == manager.hook_count
        == instrumentation.probe_count
        == 0
    )


def test_noncallable_observation_target_reports_owner_and_leaves_no_probe():
    layer = _projected()
    instrumentation = AttentionMethodInstrumentation()
    observer = AttentionMethodObserver(before_call=lambda args, kwargs: None)
    with pytest.raises(AttributeError) as error:
        instrumentation.subscribe(layer, "num_heads", observer)
    assert (
        str(error.value)
        == "SelfAttention.num_heads must be callable for attention monitoring."
    )
    assert instrumentation.probe_count == 0


def test_two_nested_monitored_layers_keep_their_own_masks_and_release_all_hooks():
    outer = _projected()
    inner = attention.FourierMixerConfig(
        embedding_dim=4, sequence_length=5, batch_first_flag=True
    ).build()
    other = torch.nn.Identity()
    x = torch.randn(2, 5, 4)
    outer_mask = torch.zeros(2, 5, dtype=torch.bool)
    outer_mask[0, 0] = True
    inner_mask = torch.logical_not(outer_mask)
    host = CaptureLightningModule(outer=outer, inner=inner)
    callback = attention.AttentionMonitorCallback()
    trainer = TrainerStub()

    def reject_first(module, args):
        if module is inner:
            raise RuntimeError("before any local hooks")

    def invoke_nested(module, args):
        other(x)
        inner(x, x, x, inner_mask)

    try:
        with register_module_forward_pre_hook(reject_first):
            callback.on_fit_start(trainer, host)
            with pytest.raises(RuntimeError, match="before any local hooks"):
                inner(x, x, x)
        assert not host.logged_tags
        with outer.projector.qkv_model.register_forward_pre_hook(invoke_nested):
            outer(x, x, x, outer_mask)
        assert [tag for tag in host.logged_tags if tag.endswith("output_norm")] == [
            "inner/attention/output_norm",
            "outer/attention/output_norm",
        ]
        torch.testing.assert_close(
            host.logged_value("inner/attention/token_padding_fraction"),
            torch.tensor(0.9),
        )
        torch.testing.assert_close(
            host.logged_value("outer/attention/token_padding_fraction"),
            torch.tensor(0.1),
        )
    finally:
        callback.on_exception(trainer, host, RuntimeError("cleanup"))
    manager = ref(callback._tracker_manager)
    del callback
    assert manager() is None
    assert "forward" not in vars(outer)
    assert "forward" not in vars(inner)


@pytest.mark.parametrize("mode", list(attention.SynthesizerModeOptions))
def test_synthesizer_reports_only_real_projectors_and_exact_score_statistics(mode):
    layer = _projected(
        attention.SynthesizerAttentionConfig,
        mode=mode,
        return_attention_weights_flag=True,
    )
    x = torch.randn(2, 5, 4)
    assert AttentionMonitorAdapter.for_module(layer).allow_approximation is False
    with observed(layer) as host:
        _, weights, _ = layer(x, x, x)
        assert ("layer/attention/q_norm_mean" in host.logged_tags) == (
            mode is attention.SynthesizerModeOptions.QUERY_CONDITIONED
        )
        assert "layer/attention/k_norm_mean" not in host.logged_tags
        assert "layer/attention/v_norm_mean" in host.logged_tags
        assert "layer/attention/finite_raw_logit_mean" in host.logged_tags
        assert not any("approximate" in tag for tag in host.logged_tags)
        entropy = -(weights * weights.clamp_min(1e-12).log()).sum(-1).mean()
        torch.testing.assert_close(
            host.logged_value("layer/attention/entropy_mean"), entropy
        )


@pytest.mark.parametrize("before", [None, torch.ones(1, 1, 1)])
def test_zero_statistics_without_matching_pre_dropout_map_are_not_inferred(before):
    observation = AttentionObservation(
        normalized_attention_weights=before,
        exact_attention_weights=torch.tensor([[[0.0, 0.25, 0.75]]]),
    )
    metrics = AttentionDiagnostics().calculate(
        observation, num_heads=1, configured_dropout_probability=0.5
    )
    assert metrics.dropout_zero_fraction is None
    torch.testing.assert_close(metrics.weight_zero_fraction, torch.tensor(1 / 3))


@pytest.mark.parametrize("p", [0.0, 0.4])
def test_half_underflow_during_weight_cast_is_not_reported_as_dropout(p):
    layer = _projected(
        projection_strategy=attention.SelfAttentionProjectionStrategy.SEPARATE,
        dropout_probability=p,
        target_dtype=torch.float16,
    ).eval()
    with torch.no_grad():
        for param in layer.projector.parameters():
            if param.ndim == 2:
                torch.nn.init.eye_(param)
            else:
                param.zero_()
    q = torch.ones(1, 1, 4, dtype=torch.float16)
    context = torch.tensor([20.0, -20.0], dtype=q.dtype).view(1, 2, 1).expand(1, 2, 4)
    with observed(layer) as host:
        _, w, _ = layer(q, context, context)
        assert torch.equal(w[..., 1], torch.zeros_like(w[..., 1]))
        assert host.logged_value("layer/attention/dropout_zero_fraction") == 0.0
        assert host.logged_value("layer/attention/weight_zero_fraction") == 0.5


@pytest.mark.parametrize("view", ["detached", "different_stride", "cast", "dropped"])
def test_monitor_reuses_entropy_only_for_identical_weight_views(view):
    from torch.utils._python_dispatch import TorchDispatchMode

    class EntropyTrace(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.shapes = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func is torch.ops.aten.log.default:
                self.shapes.append(tuple(args[0].shape))
            return func(*args, **(kwargs or {}))

    before = torch.tensor([[[0.8, 0.2], [0.35, 0.65]]], requires_grad=True)
    after = before.detach()
    if view == "different_stride":
        after = after.transpose(-1, -2)
    elif view == "cast":
        after = after.bfloat16()
    elif view == "dropped":
        after = after * torch.tensor([[2.0, 0.0], [0.0, 2.0]])
    observation = AttentionObservation(
        normalized_attention_weights=before, exact_attention_weights=after
    )
    with EntropyTrace() as trace:
        metrics = AttentionDiagnostics().calculate(
            observation, num_heads=1, configured_dropout_probability=0.5
        )
    assert len(trace.shapes) == (1 if view == "detached" else 2)
    for weights, entropy, maxima in (
        (
            before,
            metrics.pre_dropout_per_head_entropy,
            metrics.pre_dropout_per_head_max_probability,
        ),
        (after, metrics.per_head_entropy, metrics.per_head_max_probability),
    ):
        probabilities = weights.detach().float()
        probabilities = probabilities / probabilities.sum(-1, keepdim=True)
        reference = torch.special.entr(probabilities).sum(-1).mean(-1)
        torch.testing.assert_close(entropy, reference)
        torch.testing.assert_close(maxima, probabilities.amax(-1).mean(-1))
        assert not entropy.requires_grad and not maxima.requires_grad
