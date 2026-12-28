"""Blockwise reverse flow, strict historical visibility and the separate feature codec."""

from dataclasses import dataclass, replace

import pytest
import torch

from emperor.attention import AttentionLayerState
from emperor.experiments import DenoisedBlocksObjective
from emperor.layers import (
    AttentionResidualConfig,
    DenoisedBlocksLayerState,
    DenoisedBlocksRecurrentConfig,
    LayerNormPositionOptions,
    LayerState,
    NormalizationOptions,
)
from emperor.transformer import TransformerDecoderLayerState
from model_runtime.runs.checkpoints import (
    InvalidCheckpointContinuation,
    _strict_preload_model_state,
)
from support.hierarchical_embedding import adaptive_stack, embedding_config, moe_config
from support.layers import linear_stack_config
from support.recurrent import FailingStochasticStateBlockConfig, RecordingBlockConfig


@dataclass
class _SequenceFirst(RecordingBlockConfig):
    batch_first_flag: bool = False
    target_sequence_length: int = 5


def _config(width=1, **changes):
    return replace(
        DenoisedBlocksRecurrentConfig(
            input_dim=width,
            output_dim=width,
            block_config=RecordingBlockConfig(),
            initial_iterations=2,
            max_steps=2,
            iteration_increment=1,
            forward_calls_before_iteration_increment=1,
            block_slots=2,
            intervals_per_block=2,
            recurrent_normalization=NormalizationOptions.RMS_NORM,
            recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
        ),
        **changes,
    )


def _identity(**options):
    model = _config(**options).build().double()
    step = model.step
    with torch.no_grad():
        for projection in (
            step.codec.encoder,
            step.codec.decoder,
            step.velocity_projection,
        ):
            projection.model.weight_params.fill_(1)
            projection.model.bias_params.zero_()
        step.time_projection.model.weight_params.zero_()
        step.time_projection.model.bias_params.zero_()
        step.slot_positions.zero_()
        step.block_positions.zero_()
    return model


def test_reverse_euler_order_simultaneous_slots_and_unchanged_commits(monkeypatch):
    model = _identity()
    noise = torch.tensor(
        [[[[2.0], [0.0]], [[0.0], [4.0]]]], dtype=torch.double, requires_grad=True
    )
    calls = []

    def swap(state, block, noise_fraction):
        calls.append(
            (len(state.committed), noise_fraction, block.detach().reshape(-1).tolist())
        )
        return block.flip(1) * noise_fraction, None

    monkeypatch.setattr(model.step, "evaluate_velocity", swap)
    history = []
    with model.step.register_forward_hook(lambda m, i, out: history.append(out)):
        result = model(
            DenoisedBlocksLayerState(noise.new_zeros(1, 1), initial_noise=noise)
        )
    assert calls == [
        (0, 1.0, [2, 0]),
        (0, 0.5, [2, -1]),
        (1, 1.0, [0, 4]),
        (1, 0.5, [-2, 4]),
    ]
    assert result.committed_blocks.flatten().tolist() == [2.25, -1.5, -3, 4.5]
    assert history[0].committed[0] is history[1].committed[0]
    assert noise.flatten().tolist() == [2, 0, 0, 4]
    # The zero prompt reads a uniform mixture, with a differentiable earlier block.
    assert result.hidden.item() == pytest.approx(0.5625)
    gradient = torch.autograd.grad(result.hidden.sum(), noise)[0]
    torch.testing.assert_close(gradient, torch.full_like(noise, 0.09375))


def test_real_joint_attention_across_slots_and_one_way_block_dependence():
    model = _identity(intervals_per_block=1)
    noise = torch.tensor(
        [[[[0.0], [3.0]], [[0.0], [0.0]]]], dtype=torch.double, requires_grad=True
    )
    x = noise.new_zeros(1, 1)
    out = model(DenoisedBlocksLayerState(x, initial_noise=noise))
    first = out.committed_blocks[0, 0, 0, 0]
    # Query zero attends uniformly to the zero prompt, itself and slot two.
    assert first.item() == pytest.approx(-1)
    g = torch.autograd.grad(first, noise, retain_graph=True)[0]
    assert g[0, 0, 1, 0].item() == pytest.approx(-1 / 3)
    assert g[:, 1].count_nonzero() == 0
    second = out.committed_blocks[0, 1, 0, 0]
    assert second.item() == pytest.approx(-out.committed_blocks[0, 0].sum().item() / 5)
    later = torch.autograd.grad(second, noise)[0]
    assert later[:, 0].abs().sum() > 0
    revised = noise.detach().clone()
    revised[:, 1].fill_(5)
    other = model(DenoisedBlocksLayerState(x, initial_noise=revised))
    torch.testing.assert_close(
        out.committed_blocks[:, 0], other.committed_blocks[:, 0], rtol=0, atol=0
    )
    assert not torch.allclose(out.committed_blocks[:, 1], other.committed_blocks[:, 1])


def test_fresh_independent_draws_shared_roles_and_call_cost(monkeypatch):
    model = _identity(intervals_per_block=3)
    with torch.no_grad():
        model.step.velocity_projection.model.weight_params.zero_()
        model.step.velocity_projection.model.bias_params.fill_(2)
    draws = []

    def noise_like(reference):
        draws.append(reference.shape)
        return torch.full_like(reference, 3 * len(draws))

    monkeypatch.setattr(torch, "randn_like", noise_like)
    times = []
    source = torch.tensor([[1.0], [2.0]], dtype=torch.double, requires_grad=True)
    seed = source.new_tensor(4.0, requires_grad=True)
    with model.step.time_projection.register_forward_pre_hook(
        lambda m, i: times.append(i[0].flatten()[0].item())
    ):
        result = model(DenoisedBlocksLayerState(source, loss=seed))
    assert draws == [(2, 2, 1)] * 2
    assert times == pytest.approx([1, 2 / 3, 1 / 3] * 2)
    assert len(model.block_model.calls) == 6
    assert all(call.hidden.shape == (2, 2, 1) for call in model.block_model.calls)
    expected = source.new_tensor([1, 4]).reshape(1, 2, 1, 1).expand(2, 2, 2, 1)
    torch.testing.assert_close(result.committed_blocks, expected)
    assert (
        result.loss.item() == 5.5
        and torch.autograd.grad(result.loss, seed)[0].item() == 1
    )
    repeated = model(DenoisedBlocksLayerState(source))
    torch.testing.assert_close(repeated.committed_blocks, expected + 6)


def test_separate_interpolation_target_and_teacher_forced_codec_loss():
    model = _identity()
    clean = torch.tensor([[[[1.0], [2.0]]]], dtype=torch.double)
    noise = torch.tensor([[[[3.0], [1.0]]]], dtype=torch.double)
    noisy, target = DenoisedBlocksObjective.interpolation(
        clean, noise, noise_fraction=0.5
    )
    assert noisy.flatten().tolist() == [2, 1.5]
    assert target.flatten().tolist() == [2, -1]
    with torch.no_grad():
        model.step.velocity_projection.model.weight_params.zero_()
        model.step.velocity_projection.model.bias_params.fill_(0.25)
    state = LayerState(torch.zeros(1, 1, dtype=torch.double))
    loss = DenoisedBlocksObjective.flow_matching(
        model, state, clean, noise_fraction=0.5, noise=noise
    )
    assert loss.item() == pytest.approx((1.75**2 + 1.25**2) / 2)
    assert torch.autograd.grad(loss, model.step.velocity_projection.model.bias_params)[
        0
    ].item() == pytest.approx(-0.5)
    assert len(model.block_model.calls) == 1
    assert state.hidden.item() == 0 and state.loss is None
    # Inference knows the prompt and controlled noise only.
    controlled = noise.expand(-1, 2, -1, -1)
    first = model(DenoisedBlocksLayerState(state.hidden, initial_noise=controlled))
    DenoisedBlocksObjective.flow_matching(
        model, state, -clean, noise_fraction=0.3, noise=noise
    )
    repeat = model(DenoisedBlocksLayerState(state.hidden, initial_noise=controlled))
    torch.testing.assert_close(first.hidden, repeat.hidden)
    torch.testing.assert_close(first.committed_blocks, repeat.committed_blocks)


@pytest.mark.parametrize("variational", [False, True])
def test_codec_reconstruction_velocity_objective_and_schedule_isolation(variational):
    torch.manual_seed(691)
    template = _config(
        width=8, latent_dim=3, variational_codec_flag=variational, max_steps=3
    )
    model = template.build()
    codec = model.step.codec
    prompt = torch.randn(2, 3, 8, requires_grad=True)
    target = torch.randn(2, 2, 2, 8)
    means = codec.encode(target)
    assert means.shape == (2, 2, 2, 3)
    assert codec.decode(means).shape == target.shape
    controls = means.detach().clone()
    loss = DenoisedBlocksObjective.flow_matching(
        model,
        LayerState(prompt),
        target,
        noise_fraction=0.4,
        noise=torch.randn_like(means),
        kl_weight=0.1,
    )
    assert loss.isfinite() and loss.item() > 0
    loss.backward()
    assert model.recurrent_iteration_schedule.active_iterations == 2
    assert len(model.block_model.calls) == 2
    assert (codec.log_variance is not None) == variational
    for role in (
        codec.encoder,
        codec.decoder,
        codec.log_variance,
        model.step.time_projection,
        model.step.velocity_projection,
        model.block_model,
    ):
        if role is not None:
            assert any(
                p.grad is not None
                and p.grad.isfinite().all()
                and p.grad.abs().sum() > 0
                for p in role.parameters()
            )
    assert prompt.grad.abs().sum() > 0
    torch.testing.assert_close(codec.encode(target), controls)


@pytest.mark.parametrize(
    "adaptive,expert", [(False, False), (True, False), (False, True), (True, True)]
)
def test_processor_swaps_reuse_shared_weights_and_strictly_resume(expert, adaptive):
    torch.manual_seed(1594)
    block = (
        moe_config(32, 32, adaptive=adaptive)
        if expert
        else adaptive_stack(32, 32)
        if adaptive
        else linear_stack_config(32)
    )
    template = _config(
        width=32,
        block_config=block,
        latent_dim=8,
        max_steps=3,
        codec_encoder_config=linear_stack_config(32, output_dim=8),
    )
    model = template.build().eval()
    x = torch.randn(2, 32, requires_grad=True)
    noise = torch.randn(2, 3, 2, 8, requires_grad=True)
    calls = []
    with model.block_model.register_forward_hook(lambda m, i, out: calls.append(id(m))):
        out = model(DenoisedBlocksLayerState(x, initial_noise=noise))
    assert calls == [id(model.block_model)] * 4
    assert out.committed_blocks.shape == (2, 2, 2, 8)
    out.hidden[0].square().sum().backward()
    assert noise.grad[0, 0].abs().sum() > 0 and noise.grad[0, 1].abs().sum() > 0
    assert noise.grad[1].count_nonzero() == 0 and noise.grad[0, 2].count_nonzero() == 0
    for role in (
        model.step.codec,
        model.step.time_projection,
        model.step.velocity_projection,
        model.block_model,
    ):
        assert any(
            p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum() > 0
            for p in role.parameters()
        )
    saved = model.state_dict()
    fresh = template.build().eval()
    _strict_preload_model_state(saved, fresh)
    assert fresh.recurrent_iteration_schedule.active_iterations == 3
    with pytest.raises(InvalidCheckpointContinuation):
        _strict_preload_model_state(
            saved, replace(template, intervals_per_block=1).build()
        )
    with torch.inference_mode():
        expected = model(DenoisedBlocksLayerState(x, initial_noise=noise))
        restored = fresh(DenoisedBlocksLayerState(x, initial_noise=noise))
    assert restored.committed_blocks.shape == (2, 3, 2, 8)
    torch.testing.assert_close(expected.hidden, restored.hidden)
    torch.testing.assert_close(expected.committed_blocks, restored.committed_blocks)


def test_real_encoder_receives_bidirectional_active_slots_and_no_prompt_padding():
    torch.manual_seed(762)
    block = embedding_config(
        dim=8, max_bytes=4, max_batch=2
    ).encoder_config.encoder_stack_config
    model = _config(width=8, block_config=block, latent_dim=3).build().eval()
    x = torch.randn(2, 4, 8, requires_grad=True)
    mask = torch.tensor([[False, True, False, True], [True] * 4])
    noise = torch.randn(2, 2, 2, 3, requires_grad=True)
    calls = []
    with model.block_model.register_forward_pre_hook(lambda m, i: calls.append(i[0])):
        out = model(
            DenoisedBlocksLayerState(x, key_padding_mask=mask, initial_noise=noise)
        )
    assert len(calls) == 4
    assert all(
        call.hidden.shape == (2, 2, 8) and getattr(call, "attention_mask", None) is None
        for call in calls
    )
    assert (
        out.hidden[mask].count_nonzero() == 0
        and out.committed_blocks[1].count_nonzero() == 0
    )
    trimmed = model(DenoisedBlocksLayerState(x[:1, ::2], initial_noise=noise[:1]))
    torch.testing.assert_close(
        trimmed.hidden, out.hidden[:1, ::2], atol=2e-6, rtol=2e-5
    )
    torch.testing.assert_close(
        trimmed.committed_blocks, out.committed_blocks[:1], atol=2e-6, rtol=2e-5
    )
    out.hidden.square().sum().backward()
    assert x.grad[mask].count_nonzero() == 0 and x.grad.isfinite().all()
    assert noise.grad[1].count_nonzero() == 0 and noise.grad[0].abs().sum() > 0


def test_gradient_suffix_cuts_committed_history_but_leaves_the_fixed_prompt():
    model = _identity(gradient_transition_count=1)
    x = torch.tensor([[0.5]], dtype=torch.double, requires_grad=True)
    noise = torch.randn(1, 2, 2, 1, dtype=torch.double, requires_grad=True)
    out = model(DenoisedBlocksLayerState(x, initial_noise=noise))
    assert model.block_model.grad_modes == [False, False, True, True]
    gx, gn = torch.autograd.grad(out.hidden.sum(), (x, noise))
    assert (
        gx.abs().sum() > 0
        and gn[:, 0].count_nonzero() == 0
        and gn[:, 1].abs().sum() > 0
    )


def test_failure_reverts_random_draws_buffers_caller_and_depth():
    model = _config(
        block_config=FailingStochasticStateBlockConfig(fail_on_transition_step=3),
        max_steps=3,
    ).build()
    x = torch.randn(2, 3, 1)
    before = torch.get_rng_state()
    state = DenoisedBlocksLayerState(x)
    with pytest.raises(RuntimeError, match="target transition failed"):
        model(state)
    assert torch.equal(torch.get_rng_state(), before)
    assert model.block_model.transition_step.item() == 0
    assert model.recurrent_iteration_schedule.active_iterations == 2
    assert state.hidden is x and state.committed_blocks is None


@pytest.mark.parametrize(
    "changes,field",
    [
        ({"latent_dim": 0}, "latent_dim"),
        ({"block_slots": 0}, "block_slots"),
        ({"intervals_per_block": True}, "intervals_per_block"),
        ({"variational_codec_flag": 1}, "variational_codec_flag"),
        ({"max_denoiser_calls": 3}, "max_denoiser_calls"),
        ({"max_block_elements": 5}, "max_block_elements"),
        ({"residual_config": AttentionResidualConfig()}, "residual"),
        (
            {"smooth_iteration_growth_flag": True, "no_gradient_transition_count": 0},
            "smooth",
        ),
    ],
)
def test_invalid_blocks_rejected_before_weights_or_noise(changes, field):
    before = torch.get_rng_state()
    with pytest.raises((ValueError, TypeError), match=field):
        _config(**changes).build()
    assert torch.equal(torch.get_rng_state(), before)


def test_runtime_limits_causal_masks_and_invalid_supervision():
    x = torch.ones(2, 3, 1)
    model = _config(max_block_elements=20).build()
    with pytest.raises(ValueError, match="max_block_elements"):
        model(DenoisedBlocksLayerState(x))
    model = _config().build()
    with pytest.raises(ValueError, match="initial_noise"):
        model(DenoisedBlocksLayerState(x, initial_noise=torch.zeros(2, 2, 1)))
    with pytest.raises(ValueError, match="causal"):
        model(
            AttentionLayerState(
                x, attention_mask=torch.ones(3, 3, dtype=torch.bool).triu(1)
            )
        )
    with pytest.raises(ValueError, match="causal"):
        model(TransformerDecoderLayerState(x))
    with pytest.raises(ValueError, match="noise_fraction"):
        DenoisedBlocksObjective.flow_matching(
            model, LayerState(x), torch.ones(2, 1, 2, 1), noise_fraction=-0.2
        )
    with pytest.raises(ValueError, match="block"):
        DenoisedBlocksObjective.flow_matching(
            model, LayerState(x), torch.ones(2, 3, 2, 1), noise_fraction=0.2
        )
    assert not model.block_model.calls


def test_layout_neutral_noise_and_teacher_targets_in_a_sequence_first_processor():
    torch.manual_seed(716)
    model = _identity(block_config=_SequenceFirst())
    x = torch.randn(4, 3, 1, dtype=torch.double)
    mask = torch.tensor(
        [[False, True, False, True], [True, False, False, True], [False] * 4]
    )
    noise = torch.randn(3, 2, 2, 1, dtype=torch.double)
    targets = torch.randn_like(noise)
    observed = model(
        DenoisedBlocksLayerState(x, key_padding_mask=mask, initial_noise=noise)
    )
    assert (
        observed.hidden.shape == x.shape
        and observed.committed_blocks.shape == noise.shape
    )
    assert all(call.hidden.shape == (2, 3, 1) for call in model.block_model.calls)
    reference = _identity()
    ref = reference(
        DenoisedBlocksLayerState(
            x.transpose(0, 1), key_padding_mask=mask, initial_noise=noise
        )
    )
    torch.testing.assert_close(observed.hidden.transpose(0, 1), ref.hidden)
    torch.testing.assert_close(observed.committed_blocks, ref.committed_blocks)
    costs = []
    for layer, features in ((model, x), (reference, x.transpose(0, 1))):
        costs.append(
            DenoisedBlocksObjective.flow_matching(
                layer,
                DenoisedBlocksLayerState(features, key_padding_mask=mask),
                targets,
                noise_fraction=0.25,
                noise=noise,
            )
        )
    torch.testing.assert_close(*costs)


def test_capacity_failure_precedes_initialization_and_nonfinite_noise_cannot_commit():
    rng = torch.get_rng_state()
    with pytest.raises(ValueError, match="target_sequence_length"):
        _config(block_config=_SequenceFirst(), block_slots=6).build()
    assert torch.equal(torch.get_rng_state(), rng)
    model = _identity(max_steps=3)
    x = torch.zeros(1, 1, dtype=torch.double)
    noise = torch.zeros(1, 3, 2, 1, dtype=torch.double)
    noise[:, 1, 0] = float("nan")
    caller = DenoisedBlocksLayerState(x, initial_noise=noise)
    with pytest.raises(FloatingPointError, match="block"):
        model(caller)
    assert caller.hidden is x and caller.committed_blocks is None
    assert model.recurrent_iteration_schedule.active_iterations == 2


def test_bfloat16_variational_reconstruction_and_differentiable_rollout():
    torch.manual_seed(712)
    model = (
        _config(width=8, latent_dim=3, variational_codec_flag=True).build().bfloat16()
    )
    x = torch.randn(2, 3, 8, dtype=torch.bfloat16, requires_grad=True)
    truth = torch.randn(2, 1, 2, 8, dtype=torch.bfloat16)
    cost = DenoisedBlocksObjective.flow_matching(
        model, LayerState(x), truth, noise_fraction=0.2
    )
    out = model(DenoisedBlocksLayerState(x))
    assert cost.dtype == torch.float32 and cost.isfinite()
    assert out.hidden.dtype == x.dtype and out.committed_blocks.dtype == x.dtype
    (cost + out.hidden.float().square().mean()).backward()
    assert x.grad.isfinite().all() and x.grad.abs().sum() > 0
