import math
import pickle
from contextlib import ExitStack
from dataclasses import replace
from fractions import Fraction

import pytest
import torch

from emperor.layers import AttentionResidualConfig
from emperor.linears import LinearLayerConfig
from emperor.neuron import (
    DirectInputGradientConfig,
    FixedRoundsExitConfig,
    IndependentFeedbackConfig,
    InputReconstructionConfig,
    LocalLearningBatch,
    LocalSequenceLearningConfig,
    NeuronClusterConfig,
    NeuronFeedbackConfig,
    NeuronFeedbackOptions,
    NeuronSequenceRoutingOptions,
    NeuronUpdateOptions,
    PreviousVisitSumConfig,
    SharedFeedbackConfig,
    VisitOptimizerConfig,
    WeightedReadinessVoteConfig,
)
from emperor.transformer import TransformerEncoderLayerState
from unit.test_neuron import NeuronTestCase, ScriptedSampler
from unit.test_transformer import encoder_stack


@pytest.mark.parametrize(
    ("policy", "reason"),
    [
        (FixedRoundsExitConfig(rounds=True), "rounds"),
        (FixedRoundsExitConfig(rounds=0), "rounds"),
        (FixedRoundsExitConfig(rounds=4), "rounds"),
        (WeightedReadinessVoteConfig(min_rounds=4), "min_rounds"),
        (WeightedReadinessVoteConfig(threshold=-0.1), "threshold"),
        (WeightedReadinessVoteConfig(threshold=float("nan")), "threshold"),
        (
            WeightedReadinessVoteConfig(target_threshold=float("inf")),
            "target_threshold",
        ),
        (WeightedReadinessVoteConfig(loss_weight=0.0), "loss_weight"),
        (WeightedReadinessVoteConfig(shared_summary_flag=1), "shared_summary_flag"),
    ],
)
def test_exit_settings_validate_round_budget_and_numeric_ranges(policy, reason):
    with pytest.raises((TypeError, ValueError), match=reason):
        policy.validate(max_steps=2)


def test_only_learned_voting_builds_a_per_receiver_logit():
    fixed = FixedRoundsExitConfig(rounds=3)
    fixed.validate(max_steps=2)
    assert fixed.build_readiness(7) is None
    voting = WeightedReadinessVoteConfig(min_rounds=1)
    voting.validate(max_steps=2)
    head = voting.build_readiness(7)
    assert head(torch.zeros(5, 7)).shape == (5, 1)


@pytest.mark.parametrize(
    "option", [NeuronFeedbackOptions.MEMORY, NeuronFeedbackOptions.SYNTHETIC]
)
def test_typed_readiness_requires_reconstruction_before_allocating_neurons(option):
    linear = LinearLayerConfig(bias_flag=True)
    feedback = NeuronFeedbackConfig(
        feedback_option=option,
        projections=IndependentFeedbackConfig(
            memory=linear if option.uses_memory else None,
            synthetic=linear if option.uses_synthetic else None,
        ),
        memory=PreviousVisitSumConfig() if option.uses_memory else None,
        synthetic=DirectInputGradientConfig() if option.uses_synthetic else None,
    )
    config = _local_tensor_config(
        feedback=feedback, policy=WeightedReadinessVoteConfig()
    )
    before = torch.get_rng_state()
    with pytest.raises(ValueError, match="readiness.*reconstruction"):
        config.build()
    torch.testing.assert_close(torch.get_rng_state(), before)


def test_fixed_exit_ties_use_lowest_coordinate_and_ignore_escapes():
    policy = FixedRoundsExitConfig(rounds=2).build_policy()
    probabilities = torch.tensor([[0.2, 0.6, 0.2], [0.2, 0.9, 0.1]])
    coordinates = torch.tensor([[[2, 1, 1], [4, 1, 1], [1, 1, 1]]]).expand(2, 3, 3)
    valid = torch.tensor([[True, False, True], [True, False, True]])
    best = policy.best_receiver(probabilities, coordinates, valid)
    assert best.tolist() == [2, 0]


def _local_cluster(
    policy,
    *,
    count=2,
    steps=2,
    history=False,
    feedback=None,
    update_option=NeuronUpdateOptions.BATCH,
):
    model = encoder_stack(embedding_dim=4, num_layers=1)
    attention = model.layer_config.layer_model_config.attention_config
    attention.target_sequence_length = attention.source_sequence_length = 4
    neuron_config = NeuronTestCase().full_sampler_neuron_config(model_config=model)
    if history:
        neuron_config = replace(
            neuron_config,
            sequence_residual_config=AttentionResidualConfig(
                residual_dim=4, block_size=1, rms_norm_epsilon=1e-6
            ),
        )
    feedback = feedback or NeuronFeedbackConfig(
        feedback_option=NeuronFeedbackOptions.RECONSTRUCTION,
        reconstruction=InputReconstructionConfig(),
        projections=IndependentFeedbackConfig(LinearLayerConfig(bias_flag=True)),
    )
    config = NeuronClusterConfig(
        x_axis_total_neurons=count,
        y_axis_total_neurons=1,
        z_axis_total_neurons=1,
        max_steps=steps,
        beam_width=1,
        sequence_preserve_positions=True,
        sequence_routing_mode=NeuronSequenceRoutingOptions.LEARNED,
        neuron_config=neuron_config,
        learning_config=LocalSequenceLearningConfig(
            feedback=feedback, exit=policy, update_option=update_option
        ),
    )
    cluster = config.build().eval()
    for neuron in cluster.cluster.values():
        neuron.nucleus.model = torch.nn.Identity()
    return cluster


def test_preweight_once_then_send_the_sum_and_report_the_single_final_receiver():
    cluster = _local_cluster(FixedRoundsExitConfig(rounds=2))
    cluster.entry_sampler = ScriptedSampler([0, 1], [0.75, 0.25], auxiliary_loss=42.0)
    first, second = cluster.cluster.values()
    to_second = first.terminal.neuron_connections.tolist().index([2, 1, 1])
    first.terminal.sampler = ScriptedSampler([to_second], [0.5], auxiliary_loss=9.0)
    visits = []
    for neuron in [first, second]:
        neuron.nucleus.register_forward_pre_hook(
            lambda module, args: visits.append(args[0].hidden)
        )
    hidden = torch.randn(2, 4, 4)
    state = TransformerEncoderLayerState(hidden, loss=torch.tensor(3.0))
    result, trace = cluster(state, return_trace=True)
    torch.testing.assert_close(visits[0], hidden * 0.75)
    torch.testing.assert_close(visits[1], hidden * 0.25)
    torch.testing.assert_close(visits[2], hidden * 0.5)
    torch.testing.assert_close(result.hidden, hidden * 0.5)
    assert result.loss.item() == 3.0
    assert trace.exit_coordinates.tolist() == [[2, 1, 1], [2, 1, 1]]
    assert trace.exit_rounds.tolist() == [2, 2]
    assert len(trace.steps) == 1


def _set_logit(neuron, coefficient, bias):
    with torch.no_grad():
        neuron.readiness.weight_params.zero_()
        neuron.readiness.weight_params[0, 0] = coefficient
        neuron.readiness.bias_params.fill_(bias)


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_readiness_uses_a_finite_mean_when_the_token_sum_overflows(shared, dtype):
    policy = WeightedReadinessVoteConfig(
        threshold=0.4, loss_weight=0.4, shared_summary_flag=shared
    )
    cluster = _local_cluster(policy, count=1, steps=1).train().to(dtype)
    cluster.entry_sampler = ScriptedSampler([0], [1.0])
    neuron = next(iter(cluster.cluster.values()))
    _set_logit(neuron, 0.0, 0.0)
    layer = neuron.feedback.projections.reconstruction.layer
    with torch.no_grad():
        layer.weight_params.copy_(torch.eye(4, dtype=dtype))
        layer.bias_params.zero_()
    hidden = torch.full((1, 2, 4), torch.finfo(dtype).max * 0.625, dtype=dtype)
    result, trace = cluster(TransformerEncoderLayerState(hidden), return_trace=True)
    (bias_gradient,) = torch.autograd.grad(result.loss, neuron.readiness.bias_params)
    torch.testing.assert_close(result.hidden, hidden)
    torch.testing.assert_close(result.loss, hidden.new_tensor(0.4 * math.log(2)))
    torch.testing.assert_close(bias_gradient, hidden.new_tensor([-0.2]))
    assert trace.exit_rounds.item() == 1


@pytest.mark.parametrize("shared", [False, True])
def test_readiness_receives_the_chosen_summary_and_halts_images_independently(shared):
    policy = WeightedReadinessVoteConfig(shared_summary_flag=shared, threshold=0.7)
    cluster = _local_cluster(policy, steps=1)
    cluster.entry_sampler = ScriptedSampler([0, 1], [0.75, 0.25])
    first, second = cluster.cluster.values()
    to_self = first.terminal.neuron_connections.tolist().index([1, 1, 1])
    first.terminal.sampler = ScriptedSampler([to_self], [1.0])
    _set_logit(first, 8, 0)
    _set_logit(second, 2, 0)
    seen = []
    first.readiness.register_forward_pre_hook(lambda module, args: seen.append(args[0]))
    hidden = torch.stack([torch.ones(4, 4), -torch.ones(4, 4)]).requires_grad_()
    padding = torch.tensor([[False, True, False, True], [False] * 4])
    state = TransformerEncoderLayerState(hidden, key_padding_mask=padding)
    result, trace = cluster(state, return_trace=True)
    assert not seen[0].requires_grad
    torch.testing.assert_close(seen[0], hidden[:, 0] * (1 if shared else 0.75))
    assert trace.entry_active_mask.tolist() == [False, True]
    assert trace.exit_rounds.tolist() == [1, 2]
    assert trace.steps[0].valid_mask.tolist() == [[False], [True]]
    assert trace.steps[0].active_mask.tolist() == [False, False]
    assert trace.steps[0].halt_mask.tolist() == [True, False]
    assert result.loss.item() == 0
    torch.testing.assert_close(result.key_padding_mask, padding)
    expected = hidden.detach().masked_fill(padding[:, :, None], 0)
    expected[0] *= 0.75
    torch.testing.assert_close(result.hidden, expected)


class _Scale(torch.nn.Module):
    def __init__(self, value):
        super().__init__()
        self.gain = torch.nn.Parameter(torch.tensor(value, dtype=torch.float64))

    def forward(self, state):
        return replace(state, hidden=state.hidden * self.gain)


def _branching_cluster(
    top_k,
    *,
    history=False,
    rounds=2,
    count=3,
    feedback=None,
    update_option=NeuronUpdateOptions.BATCH,
):
    cluster = (
        _local_cluster(
            FixedRoundsExitConfig(rounds=rounds),
            count=count,
            history=history,
            feedback=feedback,
            update_option=update_option,
        )
        .train()
        .double()
    )
    cluster.entry_sampler = ScriptedSampler([1], [1.0])
    left, source, right, *_ = cluster.cluster.values()
    for neuron, gain in zip((source, left, right), (1.3, 0.6, 1.4), strict=True):
        neuron.nucleus.model = _Scale(gain)
    sampler = NeuronTestCase().sampler_config(top_k=top_k)
    sampler.normalize_probabilities_flag = top_k > 1
    source.terminal.sampler = sampler.build().double()
    layer = source.terminal.sampler.router.model.layers[0].model
    indices = [
        source.terminal.neuron_connections.tolist().index([x, 1, 1]) for x in (1, 3, 2)
    ]
    with torch.no_grad():
        layer.weight_params.zero_()
        layer.bias_params.fill_(-5.0)
        layer.bias_params[indices] = layer.bias_params.new_tensor([2.0, 1.0, 0.0])
    return cluster, source, left, right, layer, indices


def _reconstruction(neuron, hidden, target):
    layer = neuron.feedback.projections.reconstruction.layer
    return (
        (hidden @ layer.weight_params + layer.bias_params - target.detach())
        .square()
        .sum()
    )


def _local_tensor_config(*, feedback=None, policy=None, **options):
    feedback = feedback or NeuronFeedbackConfig(
        feedback_option=NeuronFeedbackOptions.RECONSTRUCTION,
        reconstruction=InputReconstructionConfig(),
        projections=IndependentFeedbackConfig(LinearLayerConfig(bias_flag=True)),
    )
    return NeuronClusterConfig(
        x_axis_total_neurons=2,
        y_axis_total_neurons=1,
        z_axis_total_neurons=1,
        max_steps=1,
        neuron_config=NeuronTestCase().neuron_config(coordinate_embedding_flag=True),
        learning_config=LocalSequenceLearningConfig(
            feedback=feedback, exit=policy or FixedRoundsExitConfig(rounds=1)
        ),
        **options,
    )


def test_missing_feedback_does_not_poison_a_retry(monkeypatch):
    cluster = _local_cluster(FixedRoundsExitConfig(rounds=1), count=1).train()
    cluster.entry_sampler = ScriptedSampler([0], [1.0])
    site = next(iter(cluster.cluster.values()))
    inputs = TransformerEncoderLayerState(torch.randn(2, 3, 4))
    with monkeypatch.context() as missing:

        def detach_feedback(module, args, result):
            missing.setattr(module, "feedback", None)

        with (
            site.register_forward_hook(detach_feedback),
            pytest.raises(RuntimeError, match="requires a registered feedback"),
        ):
            cluster(inputs)
    result = cluster(inputs)
    assert result.loss.isfinite()
    result.loss.backward()
    assert next(site.feedback.parameters()).grad is not None


def test_local_learning_rejects_invalid_entry_sampler_before_allocation():
    config = _local_tensor_config(entry_sampler_config=object())
    before = torch.get_rng_state()
    with pytest.raises(TypeError, match="entry_sampler_config must be a SamplerConfig"):
        config.build()
    torch.testing.assert_close(torch.get_rng_state(), before)


@pytest.mark.parametrize(
    ("settings", "error", "reason"),
    [
        ({"feedback": "ALL"}, TypeError, "feedback must be a NeuronFeedbackConfig"),
        ({"exit": 1}, TypeError, "exit must be a concrete ExitConfig"),
        ({"update_option": "PER_VISIT"}, TypeError, "NeuronUpdateOptions"),
        (
            {"optimizer_config": VisitOptimizerConfig()},
            ValueError,
            "requires PER_VISIT",
        ),
        (
            {"update_option": NeuronUpdateOptions.PER_VISIT, "optimizer_config": {}},
            TypeError,
            "requires a VisitOptimizerConfig",
        ),
    ],
)
def test_invalid_learning_components_fail_before_neuron_allocation(
    settings, error, reason
):
    config = _local_tensor_config()
    config.learning_config = replace(config.learning_config, **settings)
    before = torch.get_rng_state()
    with pytest.raises(error, match=reason):
        config.build()
    torch.testing.assert_close(torch.get_rng_state(), before)


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("optimizer_option", "ADAM", TypeError),
        ("warmup_steps", True, ValueError),
        ("warmup_steps", -1, ValueError),
        ("learning_rate", None, ValueError),
        ("learning_rate", float("nan"), ValueError),
        ("weight_decay", -0.5, ValueError),
        ("gradient_clip_val", float("inf"), ValueError),
        ("decay_rate", 0.0, ValueError),
        ("decay_rate", 1.01, ValueError),
    ],
)
def test_invalid_visit_optimizer_rejected_before_neuron_allocation(field, value, error):
    config = _local_tensor_config()
    config.learning_config = replace(
        config.learning_config,
        update_option=NeuronUpdateOptions.PER_VISIT,
        optimizer_config=VisitOptimizerConfig(**{field: value}),
    )
    before = torch.get_rng_state()
    with pytest.raises(error, match=field):
        config.build()
    torch.testing.assert_close(torch.get_rng_state(), before)


@pytest.mark.parametrize(
    ("learning_rate", "warmup", "decay", "step"),
    [
        (1e308, 3, 0.5, 2),
        (1e308, 3, 0.5, 3),
        (1e308, 0, 1e-200, 3),
        (1e308, 2, 1e-200, 5),
        (1e308, 0, 1e-160, 3),
        (1e308, 0, 1e-200, 5),
        (0.0, 0, 1e-200, 3),
    ],
)
def test_finite_visit_rate_survives_extreme_intermediate_values(
    learning_rate, warmup, decay, step
):
    config = VisitOptimizerConfig(
        learning_rate=learning_rate, warmup_steps=warmup, decay_rate=decay
    )
    config.validate()
    factor = (
        Fraction(step, warmup)
        if step <= warmup
        else Fraction(decay) ** (step - max(1, warmup))
    )
    expected = float(Fraction(learning_rate) * factor)
    assert math.isclose(config.rate(step), expected, rel_tol=5e-16)


@pytest.mark.parametrize("role", ["entry", "terminal"])
def test_local_learning_rejects_routing_sampler_penalties(role):
    entry = NeuronTestCase().sampler_config(num_experts=2)
    config = _local_tensor_config(entry_sampler_config=entry)
    terminal = config.neuron_config.terminal_config.sampler_config
    sampler = entry if role == "entry" else terminal
    sampler.switch_loss_weight = 0.1
    before = torch.get_rng_state()
    with pytest.raises(ValueError, match="zero routing sampler penalties"):
        config.build()
    torch.testing.assert_close(torch.get_rng_state(), before)


def test_reusing_learning_template_preserves_exit_and_checkpoint_identity():
    torch.manual_seed(520)
    cfg = _local_tensor_config()
    learning = cfg.learning_config
    cluster = cfg.build().eval()
    assert cluster.cfg is cfg
    inputs = torch.ones(2, 4)
    expected, expected_loss, trace = cluster(inputs, return_trace=True)
    assert trace.exit_rounds.tolist() == [1, 1]
    identity = cluster.learning_identity.clone()

    cfg.learning_config = replace(learning, exit=FixedRoundsExitConfig(rounds=2))
    changed = cfg.build().eval()
    with pytest.raises(RuntimeError, match="local learning policy"):
        changed.load_state_dict(cluster.state_dict(), strict=True)
    for policy in (cfg.learning_config, None):
        cfg.learning_config = policy
        output, loss, trace = cluster(inputs, return_trace=True)
        assert trace.exit_rounds.tolist() == [1, 1]
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        torch.testing.assert_close(loss, expected_loss, rtol=0, atol=0)
        torch.testing.assert_close(cluster.learning_identity, identity)

    restored = _local_tensor_config().build().eval()
    restored.load_state_dict(cluster.state_dict(), strict=True)
    torch.testing.assert_close(restored(inputs)[0], expected, rtol=0, atol=0)


def test_reusing_plain_template_cannot_enable_local_learning_after_build():
    cfg = _local_tensor_config()
    learning, cfg.learning_config = cfg.learning_config, None
    cluster = cfg.build().eval()
    inputs = torch.ones(2, 4)
    expected = cluster(inputs)
    cfg.learning_config = learning
    torch.testing.assert_close(cluster(inputs), expected, rtol=0, atol=0)
    assert "learning_identity" not in cluster.state_dict()
    assert cluster.initialize_neuron(2, 1, 1).feedback is None


def test_inspection_reports_the_built_update_policy_after_template_reuse():
    from model_runtime.inspection.model_graph import module_details

    cfg = _local_tensor_config()
    cluster = cfg.build()
    cfg.learning_config = None
    ordinary = cfg.build()
    cfg.learning_config = _local_tensor_config().learning_config
    assert "updateOption" not in module_details(ordinary)
    cfg.learning_config = None
    assert module_details(cluster)["updateOption"] == "BATCH"


def test_legacy_cluster_recovers_only_a_matching_learning_policy():
    cfg = _local_tensor_config()
    cluster = cfg.build().eval()
    # Old whole-model saves have the identity buffer but no separate policy.
    vars(cluster).pop("learning_config", None)
    restored = pickle.loads(pickle.dumps(cluster))
    inputs = torch.ones(2, 4)
    assert restored(inputs, return_trace=True)[2].exit_rounds.tolist() == [1, 1]

    original = cfg.learning_config
    for policy in (replace(original, exit=FixedRoundsExitConfig(rounds=2)), None):
        cfg.learning_config = policy
        with pytest.raises(RuntimeError, match="learning policy"):
            pickle.loads(pickle.dumps(cluster))
    ordinary = cfg.build()
    vars(ordinary).pop("learning_config", None)
    ordinary.cfg.learning_config = original
    with pytest.raises(RuntimeError, match="learning policy"):
        pickle.loads(pickle.dumps(ordinary))


def test_new_site_uses_original_feedback_dimensions_and_bias_from_override():
    cfg = _local_tensor_config(initial_x_axis_total_neurons=1, growth_threshold=1)
    learning = cfg.learning_config
    cfg.learning_config = None
    override = NeuronClusterConfig(learning_config=learning)
    cluster = cfg.build(overrides=override)
    projection = learning.feedback.projections.reconstruction
    projection.bias_flag = False
    new_site = cluster.initialize_neuron(2, 1, 1)
    existing_site = next(iter(cluster.cluster.values()))
    assert (
        existing_site.feedback.projections.reconstruction.layer.bias_params is not None
    )
    assert new_site.feedback.projections.reconstruction.layer.bias_params is not None
    new_site.feedback.load_state_dict(existing_site.feedback.state_dict(), strict=True)


def test_tensor_local_feedback_matches_fp64_before_axons_and_exits_one_receiver():
    torch.manual_seed(520)
    cluster = _local_tensor_config().build().train().double()
    cluster.entry_sampler = ScriptedSampler([0, 1], [0.75, 0.25])
    hidden = torch.randn(2, 3, 4, dtype=torch.double, requires_grad=True)
    parameters = [hidden, *cluster.parameters()]
    values = []
    errors = []
    for neuron, weight in zip(cluster.cluster.values(), (0.75, 0.25), strict=True):
        neuron.axons.register_forward_hook(lambda _, args, output: 2 * output)
        edge = hidden.flatten(0, 1) * weight
        value = (edge + neuron.coordinate_embedding) @ neuron.nucleus.model.weight
        values.append(
            (edge.detach() + neuron.coordinate_embedding) @ neuron.nucleus.model.weight
        )
        errors.append(_reconstruction(neuron, value, edge))
    expected_output = (2 * values[0]).reshape_as(hidden)
    expected_loss = sum(errors) / (2 * hidden.numel())
    gradients = torch.autograd.grad(
        expected_loss + expected_output.square().mean(), parameters, allow_unused=True
    )
    output, loss, trace = cluster(hidden, return_trace=True)
    assert trace.input_shape == hidden.shape
    assert trace.exit_coordinates.tolist() == [[1, 1, 1]] * 6
    assert trace.exit_rounds.tolist() == [1] * 6
    torch.testing.assert_close(output, expected_output)
    torch.testing.assert_close(loss, expected_loss)
    (loss + output.square().mean()).backward()
    for parameter, reference in zip(parameters, gradients, strict=True):
        torch.testing.assert_close(parameter.grad, reference)


@pytest.mark.parametrize("rounds", [1, 2])
@pytest.mark.parametrize(
    ("weights", "winner"), [([0.75, 0.25], 0), ([0.25, 0.75], 1), ([0.5, 0.5], 0)]
)
def test_local_exit_keeps_the_selected_slot_when_a_receiver_repeats(
    rounds, weights, winner
):
    torch.manual_seed(520)
    cluster = _local_tensor_config(policy=FixedRoundsExitConfig(rounds=rounds)).build()
    receiver = next(iter(cluster.cluster.values()))
    if rounds == 1:
        cluster.entry_sampler = ScriptedSampler([0, 0], weights)
    else:
        cluster.entry_sampler = ScriptedSampler([0], [1.0])
        slot = receiver.terminal.neuron_connections.tolist().index([1, 1, 1])
        receiver.terminal.sampler = ScriptedSampler([slot, slot], weights)

    hidden = torch.randn(3, 4)
    values = []
    receiver.axons.register_forward_hook(lambda _, args, output: values.append(output))
    result, _, trace = cluster(hidden, return_trace=True)
    branches = values[-1].reshape(3, 2, 4)
    torch.testing.assert_close(result, branches[:, winner])
    assert trace.exit_coordinates.tolist() == [[1, 1, 1]] * 3
    assert trace.exit_rounds.tolist() == [rounds] * 3
    selected = (
        trace.entry_chosen_branch_indices
        if rounds == 1
        else trace.steps[-1].exit_branch_indices
    )
    assert selected.tolist() == [winner] * 3

    gradient = torch.autograd.grad(result.sum(), values[-1])[0]
    expected = torch.zeros_like(branches)
    expected[:, winner] = 1
    torch.testing.assert_close(gradient.reshape_as(branches), expected)


def test_tensor_revisit_trains_its_sender_and_readiness_with_memory_per_row():
    torch.manual_seed(928)
    linear = LinearLayerConfig(bias_flag=True)
    feedback = NeuronFeedbackConfig(
        feedback_option=NeuronFeedbackOptions.ALL,
        reconstruction=InputReconstructionConfig(),
        projections=SharedFeedbackConfig(linear, linear, linear, linear),
        memory=PreviousVisitSumConfig(),
        synthetic=DirectInputGradientConfig(),
    )
    cluster = (
        _local_tensor_config(
            feedback=feedback, policy=WeightedReadinessVoteConfig(min_rounds=2)
        )
        .build()
        .train()
    )
    cluster.entry_sampler = ScriptedSampler([0], [1.0])
    sender, other = cluster.cluster.values()
    _set_logit(sender, 0, -2)
    _set_logit(other, 0, 2)
    router = sender.terminal.sampler.router.model.layers[0].model
    connections = sender.terminal.neuron_connections.tolist()
    with torch.no_grad():
        router.weight_params.zero_()
        router.bias_params.fill_(-5)
        router.bias_params[connections.index([1, 1, 1])] = 2
        router.bias_params[connections.index([2, 1, 1])] = 1
    hidden = torch.randn(4, 4)
    visits = []
    sender.feedback.register_forward_pre_hook(lambda _, args: visits.append(args))
    output, loss, trace = cluster(hidden, return_trace=True)
    assert trace.exit_coordinates.tolist() == [[2, 1, 1]] * 4
    assert trace.exit_rounds.tolist() == [2] * 4
    assert visits[0][2] is None
    assert visits[1][3].all()
    probability = trace.steps[0].probabilities[:, :1]
    signal = (hidden + sender.coordinate_embedding) @ sender.nucleus.model.weight
    torch.testing.assert_close(
        visits[1][2], (hidden + probability * signal).unsqueeze(1)
    )
    (loss + output.square().mean()).backward()
    for role in (
        router,
        sender.feedback.projections.memory,
        sender.feedback.projections.synthetic,
        sender.readiness,
        other.readiness,
    ):
        assert any(p.grad is not None and p.grad.abs().sum() for p in role.parameters())
    assert all(p.grad is None for p in other.feedback.projections.memory.parameters())
    with torch.no_grad():
        evaluated, auxiliary = cluster.eval()(hidden)
    torch.testing.assert_close(evaluated, output)
    assert auxiliary.item() == 0
    assert len(visits) == 2


def test_tensor_growth_warms_against_parent_without_a_second_parent_feedback_visit():
    cluster = (
        _local_tensor_config(
            policy=FixedRoundsExitConfig(rounds=2),
            initial_x_axis_total_neurons=1,
            growth_threshold=1,
            growth_local_maturity_flag=True,
            growth_warmup_steps=3,
        )
        .build()
        .train()
    )
    cluster.entry_sampler = ScriptedSampler([0], [1.0])
    parent = cluster.cluster["neuron_1_1_1"]
    calls = []
    parent.feedback.register_forward_hook(lambda *_: calls.append("parent"))
    slot = parent.terminal.neuron_connections.tolist().index([2, 1, 1])
    parent.terminal.sampler = ScriptedSampler([slot], [1.0])
    inputs = torch.randn(3, 4)
    cluster(inputs)[1].backward()
    child = cluster.cluster["neuron_2_1_1"]
    assert child.feedback is not parent.feedback
    assert child.warmup_remaining_steps.item() == 3
    child.feedback.register_forward_hook(lambda *_: calls.append("child"))
    cluster.zero_grad(set_to_none=True)
    output, loss, trace = cluster(inputs, return_trace=True)
    assert calls == ["parent", "parent", "child"]
    assert child.routed_training_calls.item() == 1
    assert parent.routed_training_calls.item() == 2
    assert child.warmup_remaining_steps.item() == 2
    assert trace.exit_coordinates.tolist() == [[2, 1, 1]] * 3
    relay = (inputs + parent.coordinate_embedding) @ parent.nucleus.model.weight
    reference = (relay + parent.coordinate_embedding) @ parent.nucleus.model.weight
    candidate = (relay + child.coordinate_embedding) @ child.nucleus.model.weight
    torch.testing.assert_close(output, (2 * reference + candidate) / 3)
    (loss + output.square().mean()).backward()
    assert all(p.grad is not None for p in child.feedback.parameters())


def test_tensor_empty_batches_and_invalid_precision_skip_every_visit():
    cluster = _local_tensor_config().build().train()
    with pytest.raises(ValueError, match="FP32"):
        cluster(torch.randn(4, 4).half())
    with torch.autocast(device_type="cpu"), pytest.raises(ValueError, match="FP32"):
        cluster(torch.ones(4, 4))
    hidden = torch.empty(3, 0, 4, requires_grad=True)
    output, loss, trace = cluster(hidden, return_trace=True)
    assert output.shape == hidden.shape
    assert loss.item() == 0
    assert trace.exit_coordinates.shape == (0, 3)
    loss.backward()
    assert all(site.batch_counter.item() == 0 for site in cluster.cluster.values())
    assert all(p.grad is None for p in cluster.parameters())


def test_evaluation_receiver_reports_zero_visits_in_a_private_training_batch():
    config = _local_tensor_config(initial_x_axis_total_neurons=1)
    config.learning_config = replace(
        config.learning_config, update_option=NeuronUpdateOptions.PER_VISIT
    )
    cluster = config.build().train()
    (site,) = cluster.cluster.values()
    site.eval()
    with LocalLearningBatch.capture() as recording:
        output, _ = cluster(torch.ones(2, 4, requires_grad=True))
        assert recording.loss() is None
    assert not output.requires_grad
    assert recording.metrics["visits"] == 0
    assert recording.supervise() == 0
    assert site.updates.optimizer is None
    assert site.updates.visits == site.batch_counter.item() == 0


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        ("missing", "aligned restored Nucleus output"),
        ("reentrant", "two Nucleus responses"),
        ("readiness", "requires a reconstruction prediction"),
    ],
)
def test_invalid_capture_releases_the_batch_and_allows_retry(
    monkeypatch, failure, message
):
    cluster = _local_tensor_config(
        initial_x_axis_total_neurons=1, policy=WeightedReadinessVoteConfig()
    ).build()
    (site,) = cluster.cluster.values()
    inputs = torch.arange(8.0).reshape(2, 4).requires_grad_()

    def reenter_once(module, args):
        handle.remove()
        site.process_signal_state(inputs)

    def drop_prediction(module, args, result):
        return replace(result, reconstruction=None)

    with monkeypatch.context() as patch, ExitStack() as hooks:
        if failure == "missing":
            patch.setattr(site, "feedback", None)
        elif failure == "reentrant":
            handle = hooks.enter_context(
                site.nucleus.register_forward_pre_hook(reenter_once)
            )
        else:
            hooks.enter_context(site.feedback.register_forward_hook(drop_prediction))
        with pytest.raises(RuntimeError, match=message):
            with LocalLearningBatch.capture() as failed:
                failed.supervised_rows = torch.tensor([True, False])
                cluster(inputs)
    assert not LocalLearningBatch.is_active()
    assert failed.supervised_rows is None and not failed.metrics
    with pytest.raises(RuntimeError, match="Expected local feedback"):
        failed.loss()
    assert inputs.grad is None and all(p.grad is None for p in cluster.parameters())

    with LocalLearningBatch.capture() as retry:
        cluster(inputs)
        loss = retry.loss()
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(inputs.grad).all()
    assert retry.metrics["readiness_loss"].isfinite()
    assert all(p.grad is not None for p in site.feedback.parameters())


def test_tensor_processing_keeps_each_auxiliary_once_and_checks_signal_width():
    cluster = _local_tensor_config().build().eval()
    cluster.entry_sampler = ScriptedSampler([0, 1], [0.6, 0.4], auxiliary_loss=42.0)
    first, second = cluster.cluster.values()
    first.nucleus.model.get_auxiliary_loss = lambda: torch.tensor(3.0)
    second.nucleus.model.get_auxiliary_loss = lambda: torch.tensor(5.0)
    inputs = torch.randn(4, 4)
    _, loss = cluster(inputs)
    assert loss.item() == 8.0
    first.axons.register_forward_hook(lambda _, args, output: output[:, :-1])
    with pytest.raises(ValueError, match="unchanged signal dimensions"):
        cluster(inputs)


@pytest.mark.parametrize("top_k", [1, 2, 3])
def test_local_edges_match_connected_fp64_reference_and_restricted_exit_update(top_k):
    torch.manual_seed(211)
    cluster, source, left, right, layer, indices = _branching_cluster(top_k)
    hidden = torch.randn(2, 4, 4, dtype=torch.double, requires_grad=True)
    signal = hidden * source.nucleus.model.gain
    local = _reconstruction(source, signal, hidden)
    summary = signal.detach().mean(1)
    logits = summary @ layer.weight_params + layer.bias_params
    gates = logits.softmax(1)[:, indices[:top_k]]
    if top_k > 1:
        gates = gates / (gates.sum(1, keepdim=True).detach() + 1e-6)
    count = hidden.numel() * (1 + top_k)
    contributions = []
    for slot, receiver in enumerate((left, right, source)[:top_k]):
        edge = gates[:, slot, None, None] * signal.detach()
        value = edge * receiver.nucleus.model.gain
        error = _reconstruction(receiver, value, edge)
        local = local + error
        routed, incoming, terminal = torch.autograd.grad(
            error / count, (gates, edge, layer.bias_params), retain_graph=True
        )
        expected = (incoming * signal.detach()).sum((1, 2))
        torch.testing.assert_close(routed[:, slot], expected)
        assert expected.abs().max().item() > 1e-6
        contributions.append(terminal)
    local = local / count
    target = (
        gates[:, 0, None, None] * signal.detach()
    ).detach() * left.nucleus.model.gain
    parameters = [hidden, *cluster.parameters()]
    expected = torch.autograd.grad(
        local + target.square().mean(), parameters, allow_unused=True
    )
    result, trace = cluster(TransformerEncoderLayerState(hidden), return_trace=True)
    torch.testing.assert_close(trace.steps[0].probabilities, gates)
    torch.testing.assert_close(result.hidden, target)
    torch.testing.assert_close(result.loss, local)
    (result.loss + result.hidden.square().mean()).backward()
    torch.testing.assert_close(
        layer.bias_params.grad, torch.stack(contributions).sum(0)
    )
    for parameter, reference in zip(parameters, expected, strict=True):
        if reference is None:
            assert parameter.grad is None
        else:
            torch.testing.assert_close(parameter.grad, reference, rtol=1e-7, atol=1e-9)


def _linear(projection, value):
    return value @ projection.layer.weight_params + projection.layer.bias_params


def test_all_roles_match_direct_backward_with_revisit_and_restricted_exit():
    torch.manual_seed(912)
    linear = LinearLayerConfig(bias_flag=True)
    feedback = NeuronFeedbackConfig(
        feedback_option=NeuronFeedbackOptions.ALL,
        reconstruction=InputReconstructionConfig(),
        projections=SharedFeedbackConfig(linear, linear, linear, linear),
        memory=PreviousVisitSumConfig(weight=0.4),
        synthetic=DirectInputGradientConfig(injection_weight=0.2, return_weight=0.6),
    )
    cluster, source, left, right, router, indices = _branching_cluster(
        top_k=3, feedback=feedback
    )
    hidden = torch.randn(2, 4, 4, dtype=torch.double, requires_grad=True)
    signal = (hidden * source.nucleus.model.gain).detach()
    logits = signal.mean(1) @ router.weight_params + router.bias_params
    gates = logits.softmax(1)[:, indices]
    gates = gates / (gates.sum(1, keepdim=True).detach() + 1e-6)
    inputs = [hidden, *(gate[:, None, None] * signal for gate in gates.unbind(1))]
    count = hidden.numel() * len(inputs)
    local = hidden.new_zeros(())
    seeds = []
    predictions = []
    outputs = []
    for index, (neuron, incoming) in enumerate(
        zip((source, left, right, source), inputs, strict=True)
    ):
        heads = neuron.feedback.projections
        incoming.retain_grad()
        output = incoming * neuron.nucleus.model.gain
        reconstruction = _linear(heads.reconstruction, _linear(heads.trunk, output))
        local = local + (reconstruction - incoming.detach()).square().sum() / count
        if index == 3:
            memory = _linear(
                heads.memory, _linear(heads.trunk, (hidden + incoming).detach())
            )
            local = local + 0.4 * (memory - output).square().mean()
        prediction = _linear(heads.synthetic, _linear(heads.trunk, output.detach()))
        outputs.append(output)
        predictions.append(prediction)
        seeds.append(0.2 * prediction.detach() / count)
    torch.autograd.backward([local, *outputs], [None, *seeds])
    torch.autograd.backward(predictions, [0.6 * x.grad.detach() for x in inputs])
    (inputs[1].detach() * left.nucleus.model.gain).square().mean().backward()
    parameters = [hidden, *cluster.parameters()]
    expected = [parameter.grad for parameter in parameters]
    cluster.zero_grad(set_to_none=True)
    hidden.grad = None

    result = cluster(TransformerEncoderLayerState(hidden))
    torch.testing.assert_close(result.loss, local)
    assert all(parameter.grad is None for parameter in parameters)
    (result.loss + result.hidden.square().mean()).backward()
    for parameter, reference in zip(parameters, expected, strict=True):
        torch.testing.assert_close(parameter.grad, reference, rtol=1e-7, atol=1e-9)


def test_classifier_does_not_update_the_sender_when_the_exit_receiver_is_frozen():
    cluster, source, left, _, layer, _ = _branching_cluster(top_k=2)
    left.eval()
    hidden = torch.randn(2, 4, 4, dtype=torch.float64, requires_grad=True)
    output = cluster(TransformerEncoderLayerState(hidden))
    output.hidden.sum().backward()
    assert layer.weight_params.grad is None
    assert source.nucleus.model.gain.grad is None
    assert hidden.grad is None


def test_readiness_bce_trains_only_heads_against_detached_reconstruction_quality():
    cluster = (
        _local_cluster(WeightedReadinessVoteConfig(loss_weight=0.4, threshold=0.4))
        .train()
        .double()
    )
    cluster.entry_sampler = ScriptedSampler([0, 1], [0.75, 0.25])
    first, second = cluster.cluster.values()
    for neuron in (first, second):
        _set_logit(neuron, 0, 0)
        layer = neuron.feedback.projections.reconstruction.layer
        with torch.no_grad():
            layer.bias_params.zero_()
            if neuron is first:
                layer.weight_params.copy_(torch.eye(4))
            else:
                layer.weight_params.zero_()
    hidden = torch.ones(3, 4, 4, dtype=torch.double, requires_grad=True)
    result = cluster(TransformerEncoderLayerState(hidden))
    result.loss.backward()
    expected = hidden.new_tensor([0.1])
    torch.testing.assert_close(first.readiness.bias_params.grad, -expected)
    torch.testing.assert_close(second.readiness.bias_params.grad, expected)
    torch.testing.assert_close(hidden.grad, torch.zeros_like(hidden))


@pytest.mark.parametrize(
    ("dtype", "tokens", "signal", "threshold"),
    [
        (torch.float32, 1, 1e-23, 1e-38),
        (torch.float64, 1, 1e-162, 1e-316),
        (torch.float32, 128, 1e-27, 1e-44),
        (torch.float64, 128, 8e-167, 1e-322),
    ],
)
def test_readiness_compares_tiny_residuals_after_epsilon_normalization(
    dtype, tokens, signal, threshold
):
    policy = WeightedReadinessVoteConfig(
        loss_weight=0.4, threshold=0.4, target_threshold=threshold
    )
    cluster = _local_cluster(policy, count=1).train().to(dtype)
    cluster.entry_sampler = ScriptedSampler([0], [1.0])
    neuron = next(iter(cluster.cluster.values()))
    _set_logit(neuron, 0, 0)
    layer = neuron.feedback.projections.reconstruction.layer
    with torch.no_grad():
        layer.bias_params.zero_()
        layer.weight_params.zero_()
    hidden = torch.full((1, tokens, 4), signal, dtype=dtype)
    result = cluster(TransformerEncoderLayerState(hidden))
    (gradient,) = torch.autograd.grad(result.loss, neuron.readiness.bias_params)
    # Across all tokens, 4 * tokens * signal² / 1e-8 exceeds the threshold
    # even when one token alone would be classified as ready.
    torch.testing.assert_close(gradient, hidden.new_tensor([0.2]))


@pytest.mark.parametrize(
    ("dtype", "margin", "weight"),
    [
        (torch.float32, 103.0, 1.0),
        (torch.float64, 744.25, 1.0),
        (torch.float64, 740.0, 2.0),
        (torch.float64, 1449.0, 1e308),
    ],
)
def test_readiness_tail_mean_remains_nonzero_for_many_confident_votes(
    dtype, margin, weight
):
    from emperor.neuron._learning.gradients import LocalGradientCoordinator

    logits = torch.full((1024,), margin, dtype=dtype, requires_grad=True)
    loss = LocalGradientCoordinator.readiness_loss([(logits, weight)])
    loss.backward()
    expected = logits.new_tensor(math.exp(math.log(weight) - margin))
    assert loss.item() == expected.item() > 0
    assert not logits.grad.any()


@pytest.mark.parametrize("weight", [1.0, torch.finfo(torch.float64).tiny / 100])
def test_readiness_mean_counts_rows_across_unequal_branches_at_the_dtype_limit(weight):
    from emperor.neuron._learning.gradients import LocalGradientCoordinator

    largest = torch.finfo(torch.float64).max
    branches = [
        (torch.full((size,), -largest, dtype=torch.float64, requires_grad=True), weight)
        for size in (1, 2)
    ]
    loss = LocalGradientCoordinator.readiness_loss(branches)
    loss.backward()
    assert loss.item() == pytest.approx(largest * weight, rel=1e-15)
    for margin, _ in branches:
        torch.testing.assert_close(
            margin.grad, torch.full_like(margin, -weight / 3), rtol=1e-12, atol=0
        )


@pytest.mark.parametrize(
    ("dtype", "bias", "target", "weight"),
    [
        (torch.float32, 1e38, False, 0.1),
        (torch.float64, 1e308, False, 0.1),
        (torch.float32, 0.0, False, 1e38),
        (torch.float64, 0.0, False, 1e308),
        (torch.float32, -20.0, False, 1e12),
        (torch.float32, 125.0, True, 1e40),
        (torch.float64, 750.0, True, 1e308),
    ],
)
def test_readiness_weighted_mean_and_head_gradient_keep_representable_values(
    dtype, bias, target, weight
):
    policy = WeightedReadinessVoteConfig(
        loss_weight=weight, threshold=1e-10, target_threshold=2.0 if target else 0.25
    )
    cluster = _local_cluster(policy, count=1).train().to(dtype)
    cluster.entry_sampler = ScriptedSampler([0], [1.0])
    neuron = next(iter(cluster.cluster.values()))
    _set_logit(neuron, 0, bias)
    layer = neuron.feedback.projections.reconstruction.layer
    with torch.no_grad():
        layer.bias_params.zero_()
        layer.weight_params.zero_()
    hidden = torch.ones(8, 2, 4, dtype=dtype)
    with LocalLearningBatch.capture() as recording:
        cluster(TransformerEncoderLayerState(hidden))
        objective = recording.loss()
    objective.backward()

    if target:
        # At margins above 100 both the loss and the magnitude of its
        # derivative equal exp(-margin) to double precision.
        loss = math.exp(math.log(weight) - bias)
        gradient = -loss
    else:
        loss = weight * (max(bias, 0.0) + math.log1p(math.exp(-abs(bias))))
        gradient = weight / (1 + math.exp(-bias))
    assert torch.isfinite(objective)
    tolerance = 2e-6 if dtype == torch.float32 else 2e-13
    torch.testing.assert_close(
        recording.metrics["readiness_loss"],
        hidden.new_tensor(loss),
        rtol=tolerance,
        atol=0,
    )
    torch.testing.assert_close(
        neuron.readiness.bias_params.grad,
        hidden.new_tensor([gradient]),
        rtol=tolerance,
        atol=0,
    )


@pytest.mark.parametrize(
    ("dtype", "large"), [(torch.float32, 1e20), (torch.float64, 1e155)]
)
@pytest.mark.parametrize("case", ["overflow", "opposite", "equal", "next"])
def test_readiness_target_preserves_relative_error_range_epsilon_and_strict_threshold(
    dtype, large, case
):
    if case == "overflow":
        signal, gain, threshold = large, 0.99, 1e-5
    elif case == "opposite":
        signal, gain, threshold = torch.finfo(dtype).max, -1.0, 4.1
    else:
        signal, gain = 1e-4, 0.5
        energy = torch.full((4,), signal, dtype=dtype).square().sum()
        ratio = (0.25 * energy) / (energy + 1e-8)
        if case == "next":
            ratio = ratio.nextafter(torch.ones_like(ratio))
        threshold = ratio.item()
    policy = WeightedReadinessVoteConfig(
        loss_weight=0.4, threshold=0.4, target_threshold=threshold
    )
    cluster = _local_cluster(policy, count=1).train().to(dtype)
    cluster.entry_sampler = ScriptedSampler([0], [1.0])
    neuron = next(iter(cluster.cluster.values()))
    _set_logit(neuron, 0, 0)
    layer = neuron.feedback.projections.reconstruction.layer
    with torch.no_grad():
        layer.bias_params.zero_()
        layer.weight_params.copy_(torch.eye(4, dtype=dtype) * gain)
    hidden = torch.full((1, 2, 4), signal, dtype=dtype)
    hidden[:, 1] = torch.finfo(dtype).max
    padding = torch.tensor([[False, True]])
    result = cluster(TransformerEncoderLayerState(hidden, key_padding_mask=padding))
    expected = -0.2 if case in ("opposite", "next") else 0.2
    (gradient,) = torch.autograd.grad(result.loss, neuron.readiness.bias_params)
    torch.testing.assert_close(gradient, hidden.new_tensor([expected]))


def _constant_feedback(
    dtype, weight, residual, update_option=NeuronUpdateOptions.BATCH
):
    projection = LinearLayerConfig(bias_flag=True)
    feedback = NeuronFeedbackConfig(
        feedback_option=NeuronFeedbackOptions.ALL,
        reconstruction=InputReconstructionConfig(weight),
        memory=PreviousVisitSumConfig(weight),
        synthetic=DirectInputGradientConfig(0, 0),
        projections=IndependentFeedbackConfig(projection, projection, projection),
    )
    cluster = (
        _local_cluster(
            FixedRoundsExitConfig(rounds=2),
            count=1,
            feedback=feedback,
            update_option=update_option,
        )
        .train()
        .to(dtype)
    )
    cluster.entry_sampler = ScriptedSampler([0], [1.0])
    neuron = next(iter(cluster.cluster.values()))
    slot = neuron.terminal.neuron_connections.tolist().index([1, 1, 1])
    neuron.terminal.sampler = ScriptedSampler([slot], [1.0])
    heads = neuron.feedback.projections
    with torch.no_grad():
        for head in (heads.reconstruction, heads.memory, heads.synthetic):
            head.layer.weight_params.zero_()
            head.layer.bias_params.fill_(residual)
    return cluster, heads


@pytest.mark.parametrize(
    ("dtype", "weight", "residual"),
    [
        (torch.float32, 0, 1e20),
        (torch.float64, 0, 1e155),
        (torch.float32, 0.01, 8e19),
        (torch.float64, 0.01, 8e154),
        (torch.float32, 1, 8e18),
        (torch.float64, 1, 8e153),
        (torch.float32, 2, 2.0**-75),
        (torch.float64, 2, 1.25 * 2.0**-538),
        (torch.float32, 4, 4e18),
        (torch.float64, 4, 4e153),
        (torch.float32, 1e78, 0),
        (torch.float32, 1e78, 1e-40),
        (torch.float32, 1e-100, 1e38),
    ],
)
def test_feedback_means_scale_before_squaring_and_retain_disabled_head_gradients(
    dtype, weight, residual
):
    cluster, heads = _constant_feedback(dtype, weight, residual)
    hidden = torch.zeros(1, 2, 4, dtype=dtype, requires_grad=True)
    padding = torch.tensor([[False, True]])
    with LocalLearningBatch.capture() as recording:
        cluster(TransformerEncoderLayerState(hidden, key_padding_mask=padding))
        loss = recording.loss()
    residual = hidden.new_tensor(residual).item()
    # For weight two the unweighted square rounds to zero. Apply the
    # weight before rounding to the head's precision.
    expected = hidden.new_tensor(float(Fraction(weight) * Fraction(residual) ** 2))
    for metric in ("memory_loss", "reconstruction_loss"):
        torch.testing.assert_close(
            recording.metrics[metric], expected, atol=0, rtol=1e-6
        )
    torch.testing.assert_close(loss, 2 * expected, atol=0, rtol=1e-6)
    loss.backward()
    for head in (heads.reconstruction, heads.memory):
        torch.testing.assert_close(
            head.layer.bias_params.grad,
            hidden.new_full((4,), weight * residual / 2),
            rtol=1e-6,
            atol=0,
        )
        assert not head.layer.weight_params.grad.any()
    assert all(parameter.grad is None for parameter in heads.synthetic.parameters())
    assert not hidden.grad.any()


@pytest.mark.parametrize(
    ("dtype", "weight", "tokens", "control"),
    [
        (torch.float32, 2, 1, 0.0),
        (torch.float64, 2, 1, 0.0),
        (torch.float32, 2048, 128, 0.5),
        (torch.float64, 2048, 128, 0.5),
        (torch.float32, 2, 1, 2.0**63),
        (torch.float64, 2, 1, 2.0**510),
    ],
)
def test_reconstruction_preserves_tiny_bias_gradients_after_normalization(
    dtype, weight, tokens, control
):
    feedback = NeuronFeedbackConfig(
        feedback_option=NeuronFeedbackOptions.RECONSTRUCTION,
        reconstruction=InputReconstructionConfig(weight),
        projections=IndependentFeedbackConfig(LinearLayerConfig(bias_flag=True)),
    )
    cluster = (
        _local_cluster(FixedRoundsExitConfig(rounds=1), count=1, feedback=feedback)
        .train()
        .to(dtype)
    )
    cluster.entry_sampler = ScriptedSampler([0], [1.0])
    neuron = next(iter(cluster.cluster.values()))
    layer = neuron.feedback.projections.reconstruction.layer
    smallest = torch.finfo(dtype).tiny * torch.finfo(dtype).eps
    bias = torch.tensor([smallest, -smallest, control, -control], dtype=dtype)
    with torch.no_grad():
        layer.weight_params.zero_()
        layer.bias_params.copy_(bias)
    hidden = torch.zeros(1, tokens, 4, dtype=dtype)
    result = cluster(TransformerEncoderLayerState(hidden))
    assert result.loss.item() == weight * control**2 / 2
    # Each valid token contributes an exactly representable gradient,
    # even when the squared residual itself rounds to zero.
    (gradient,) = torch.autograd.grad(result.loss, layer.bias_params)
    torch.testing.assert_close(gradient, bias * (weight / 2), rtol=0, atol=0)


def test_feedback_means_skip_disabled_heads_entirely_in_per_visit_mode():
    cluster, heads = _constant_feedback(
        torch.float32, 0, 1e20, NeuronUpdateOptions.PER_VISIT
    )
    hidden = torch.zeros(1, 1, 4, requires_grad=True)
    with LocalLearningBatch.capture() as recording:
        cluster(TransformerEncoderLayerState(hidden))
        assert recording.loss() is None
        assert recording.metrics["skipped_updates"] == 2
        recording.abort()
    assert hidden.grad is None
    assert all(parameter.grad is None for parameter in heads.parameters())


@pytest.mark.parametrize("has_real_branch", [False, True])
def test_winning_escape_keeps_last_real_output_and_gradient(has_real_branch):
    cluster = _local_cluster(FixedRoundsExitConfig(rounds=3)).train().double()
    cluster.entry_sampler = ScriptedSampler([0], [1.0])
    first, second = cluster.cluster.values()
    first.nucleus.model = _Scale(1.5)
    second.nucleus.model = _Scale(2.0)
    candidates = first.terminal.neuron_connections.tolist()
    escape = candidates.index([0, 1, 1])
    actual = candidates.index([2, 1, 1])
    other_escape = candidates.index([0, 0, 0])
    first.terminal.sampler = ScriptedSampler(
        [escape, actual if has_real_branch else other_escape], [0.75, 0.25]
    )
    hidden = torch.ones(2, 4, 4, dtype=torch.double, requires_grad=True)
    result, trace = cluster(TransformerEncoderLayerState(hidden), return_trace=True)
    result.hidden.sum().backward()
    assert len(trace.steps) == 1
    assert not trace.steps[0].active_mask.any()
    assert hidden.grad is None
    if has_real_branch:
        assert trace.exit_rounds.tolist() == [2, 2]
        assert trace.exit_coordinates.tolist() == [[2, 1, 1]] * 2
        assert first.nucleus.model.gain.grad is None
        assert second.nucleus.model.gain.grad.abs().item() > 0
        torch.testing.assert_close(result.hidden, hidden * 0.75)
    else:
        assert trace.exit_rounds.tolist() == [1, 1]
        assert trace.exit_coordinates.tolist() == [[1, 1, 1]] * 2
        assert first.nucleus.model.gain.grad.abs().item() > 0
        assert second.nucleus.model.gain.grad is None
        torch.testing.assert_close(result.hidden, hidden * 1.5)


def test_invalid_local_exit_never_reads_another_rows_producer():
    cluster = _local_cluster(FixedRoundsExitConfig(rounds=2), count=1)
    cluster.entry_sampler = ScriptedSampler([0], [1.0])
    receiver = next(iter(cluster.cluster.values()))
    candidates = receiver.terminal.neuron_connections.tolist()
    # A nonfinite gate can leave the exit policy without a ranked candidate.
    receiver.terminal.sampler = ScriptedSampler(
        [candidates.index([0, 1, 1]), candidates.index([1, 1, 1])],
        [0.75, float("nan")],
    )
    hidden = torch.arange(1.0, 4.0).view(3, 1, 1).expand(3, 4, 4)
    result, trace = cluster(TransformerEncoderLayerState(hidden), return_trace=True)
    torch.testing.assert_close(result.hidden, hidden)
    assert trace.exit_coordinates.tolist() == [[1, 1, 1]] * 3
    assert trace.exit_rounds.tolist() == [1, 1, 1]
    assert trace.steps[-1].exit_branch_indices.tolist() == [-1, -1, -1]


def test_different_exit_labels_cannot_change_prior_terminal_or_residual_sources():
    cluster, source, left, right, layer, _ = _branching_cluster(2, history=True)
    hidden = torch.randn(2, 4, 4, dtype=torch.double, requires_grad=True)
    snapshots = []
    for label in (0, 1):
        cluster.zero_grad(set_to_none=True)
        hidden.grad = None
        result = cluster(TransformerEncoderLayerState(hidden))
        classes = torch.full((2,), label, dtype=torch.long)
        task = torch.nn.functional.cross_entropy(result.hidden[:, 0], classes)
        (result.loss + task).backward()
        assert source.sequence_residual.query.grad is None
        assert left.sequence_residual.query.grad is not None
        assert right.sequence_residual.query.grad is None
        snapshots.append(
            (
                layer.weight_params.grad,
                source.nucleus.model.gain.grad,
                hidden.grad,
                right.nucleus.model.gain.grad,
                left.nucleus.model.gain.grad,
            )
        )
    torch.testing.assert_close(snapshots[0][:-1], snapshots[1][:-1], rtol=0, atol=0)
    assert not torch.equal(snapshots[0][-1], snapshots[1][-1])


def test_receiver_two_hops_away_changes_only_its_direct_senders_router():
    cluster, _, _, winner, layer, indices = _branching_cluster(2, rounds=3, count=4)
    last = list(cluster.cluster.values())[-1]
    sampler = NeuronTestCase().sampler_config(top_k=1)
    winner.terminal.sampler = sampler.build().double()
    direct = winner.terminal.sampler.router.model.layers[0].model
    destination = winner.terminal.neuron_connections.tolist().index([4, 1, 1])
    with torch.no_grad():
        layer.bias_params[indices[1]] = 3.0
        direct.weight_params.zero_()
        direct.bias_params.fill_(-0.2)
        direct.bias_params[destination] = 2.0
    state = TransformerEncoderLayerState(torch.randn(2, 4, 4, dtype=torch.float64))
    snapshots = []
    for bias in (0.0, 3.0):
        with torch.no_grad():
            last.feedback.projections.reconstruction.layer.bias_params.fill_(bias)
        cluster.zero_grad(set_to_none=True)
        result, trace = cluster(state, return_trace=True)
        assert trace.exit_coordinates.tolist() == [[4, 1, 1]] * 2
        result.loss.backward()
        snapshots.append((layer.bias_params.grad, direct.bias_params.grad))
    torch.testing.assert_close(snapshots[0][0], snapshots[1][0], rtol=0, atol=0)
    assert not torch.equal(snapshots[0][1], snapshots[1][1])


class _Normalize(torch.nn.Module):
    def forward(self, state):
        return replace(
            state, hidden=torch.nn.functional.normalize(state.hidden, dim=-1)
        )


@pytest.mark.parametrize("cause", ["scale_invariance", "saturation"])
def test_connected_terminal_can_receive_a_zero_directional_derivative(cause):
    cluster, _, left, _, layer, indices = _branching_cluster(1)
    if cause == "scale_invariance":
        left.nucleus.model = _Normalize()
    else:
        with torch.no_grad():
            layer.bias_params[indices[0]] = 1000
    result = cluster(
        TransformerEncoderLayerState(torch.randn(2, 4, 4, dtype=torch.float64))
    )
    result.loss.backward()
    assert layer.bias_params.grad is not None
    assert layer.bias_params.grad.abs().max().item() < 1e-12


def test_single_entry_still_updates_the_stem_while_gate_logit_gradient_is_zero():
    cluster = _local_cluster(FixedRoundsExitConfig(rounds=1), count=1).train()
    hidden = torch.randn(2, 4, 4, requires_grad=True)
    result = cluster(TransformerEncoderLayerState(hidden))
    result.loss.backward()
    assert hidden.grad.abs().max().item() > 0
    layer = cluster.entry_sampler.router.model.layers[0].model
    assert layer.bias_params.grad.abs().max().item() == 0


def test_empty_batch_and_invalid_rows_do_not_process_receivers():
    cluster = _local_cluster(WeightedReadinessVoteConfig()).train()
    samples = []
    cluster.entry_sampler.router.register_forward_pre_hook(
        lambda module, args: samples.append(args)
    )
    empty = TransformerEncoderLayerState(
        torch.empty(0, 4, 4, requires_grad=True), loss=torch.tensor(2.0)
    )
    result, trace = cluster(empty, return_trace=True)
    assert not samples
    assert result.hidden.shape == (0, 4, 4)
    assert result.loss.item() == 2.0
    result.loss.backward()
    assert empty.hidden.grad.shape == (0, 4, 4)
    assert trace.entry_probabilities.shape == (0, 2)
    assert trace.entry_selected_coordinates.shape == (0, 2, 3)
    assert not trace.steps
    assert trace.exit_coordinates.shape == (0, 3)
    assert cluster(empty).hidden is empty.hidden
    assert not samples
    with pytest.raises(ValueError, match="valid token"):
        cluster(
            TransformerEncoderLayerState(
                torch.ones(1, 4, 4), key_padding_mask=torch.ones(1, 4, dtype=torch.bool)
            )
        )
    assert all(neuron.batch_counter.item() == 0 for neuron in cluster.cluster.values())


def test_winner_continues_but_most_ready_real_neuron_exits_on_the_following_vote():
    policy = WeightedReadinessVoteConfig(min_rounds=2, threshold=0.1)
    cluster = _local_cluster(policy)
    first, second = cluster.cluster.values()
    _set_logit(first, 0, 0)
    _set_logit(second, 0, 1)
    cluster.entry_sampler = ScriptedSampler([0, 1], [0.75, 0.25])
    destinations = first.terminal.neuron_connections.tolist()
    first.terminal.sampler = ScriptedSampler(
        [destinations.index([1, 1, 1]), destinations.index([2, 1, 1])], [0.75, 0.25]
    )
    hidden = torch.ones(2, 4, 4)
    with torch.no_grad():
        result, trace = cluster(TransformerEncoderLayerState(hidden), return_trace=True)
    assert trace.entry_active_mask.all()
    assert trace.exit_rounds.tolist() == [2, 2]
    assert trace.exit_coordinates.tolist() == [[2, 1, 1]] * 2
    assert trace.steps[0].chosen_branch_indices.tolist() == [0, 0]
    assert trace.steps[0].exit_branch_indices.tolist() == [1, 1]
    torch.testing.assert_close(result.hidden, hidden * 0.25)


def test_real_encoder_receivers_provide_finite_direct_gate_derivatives(record_property):
    torch.manual_seed(322)
    cluster, source, left, right, _, _ = _branching_cluster(top_k=2)
    for receiver in (left, right):
        receiver.nucleus.model = receiver.nucleus.model_config.build().double()
    observed = []

    def capture_probabilities(module, args, output):
        gates = output[1]
        gates.retain_grad()
        observed.append(gates)

    source.terminal.register_forward_hook(capture_probabilities)
    result = cluster(
        TransformerEncoderLayerState(torch.randn(2, 4, 4, dtype=torch.float64))
    )
    result.loss.backward()
    (gates,) = observed
    assert torch.isfinite(gates.grad).all()
    assert gates.grad.abs().min().item() > 0
    record_property("gate_derivatives", gates.grad.tolist())


def test_permuted_images_get_their_matching_producer_and_keep_mask_slots():
    cluster = (
        _local_cluster(WeightedReadinessVoteConfig(threshold=0.4)).train().double()
    )
    left, right = cluster.cluster.values()
    cluster.entry_sampler = ScriptedSampler([0, 1], [0.5, 0.5])
    left.nucleus.model = _Scale(1.0)
    right.nucleus.model = _Scale(2.0)
    _set_logit(left, 2, 0)
    _set_logit(right, -1, 0)
    values = torch.tensor([-1.0, 0.5, -0.5, 1.0], dtype=torch.double)
    features = values[:, None, None].expand(-1, 4, 4)
    padding = torch.eye(4, dtype=torch.bool)
    state = TransformerEncoderLayerState(features, key_padding_mask=padding)
    result, trace = cluster(state, return_trace=True)
    expected = values * torch.where(values < 0, 1.0, 0.5)
    expected = (
        expected[:, None, None].expand_as(features).masked_fill(padding[:, :, None], 0)
    )
    torch.testing.assert_close(result.hidden, expected)
    assert trace.exit_coordinates[:, 0].tolist() == [2, 1, 2, 1]
    result.hidden.sum().backward()
    assert left.nucleus.model.gain.grad.item() == 9
    assert right.nucleus.model.gain.grad.item() == -9


def test_rejects_missing_entry_and_unalignable_feature_sequences():
    cluster = _local_cluster(FixedRoundsExitConfig(rounds=1))
    first, _ = cluster.cluster.values()
    cluster.entry_sampler = ScriptedSampler([0], [1.0])
    state = TransformerEncoderLayerState(torch.randn(1, 4, 4))
    first.nucleus.model = _ShortSequence()
    with pytest.raises(ValueError, match="unchanged token positions"):
        cluster(state)
    del cluster.cluster[next(iter(cluster.cluster))]
    with pytest.raises(ValueError, match="real entry receiver"):
        cluster(state)


class _ShortSequence(torch.nn.Module):
    def forward(self, state):
        return replace(state, hidden=state.hidden[:, :-1])


class _PerSampleEntry(ScriptedSampler):
    def sample_probabilities_and_indices(self, input):
        return (
            input.new_ones((2, 1)),
            torch.tensor([[0], [1]], device=input.device),
            None,
            input.new_zeros(()),
        )


class _ScalarGate(ScriptedSampler):
    def __init__(self, destination):
        super().__init__([destination], [1.0])
        self.weight = torch.nn.Parameter(torch.tensor([0.3], dtype=torch.double))

    def sample_probabilities_and_indices(self, input):
        _, indices, _, auxiliary = super().sample_probabilities_and_indices(input)
        return self.weight.sigmoid().expand(len(input), 1), indices, None, auxiliary


@pytest.mark.parametrize("second_destination", [1, 2, 3])
def test_memory_updates_only_senders_with_revisits(second_destination):
    torch.manual_seed(173)
    feedback = NeuronFeedbackConfig(
        feedback_option=NeuronFeedbackOptions.MEMORY,
        projections=IndependentFeedbackConfig(memory=LinearLayerConfig(bias_flag=True)),
        memory=PreviousVisitSumConfig(),
    )
    cluster = (
        _local_cluster(FixedRoundsExitConfig(rounds=2), count=3, feedback=feedback)
        .train()
        .double()
    )
    cluster.entry_sampler = _PerSampleEntry([0], [1.0])
    first, second, third = cluster.cluster.values()
    for neuron, destination in zip(
        (first, second, third), (1, second_destination, 3), strict=True
    ):
        neuron.nucleus.model = _Scale(1.0)
        connections = neuron.terminal.neuron_connections.tolist()
        neuron.terminal.sampler = _ScalarGate(connections.index([destination, 1, 1]))
    state = TransformerEncoderLayerState(torch.randn((2, 4, 4), dtype=torch.double))
    result, trace = cluster(state, return_trace=True)
    assert trace.exit_coordinates[:, 0].tolist() == [1, second_destination]
    (result.hidden.sum() + result.loss).backward()
    assert first.terminal.sampler.weight.grad.abs().item() > 0
    second_gradient = second.terminal.sampler.weight.grad
    if second_destination == 2:
        assert second_gradient.abs().item() > 0
    else:
        assert second_gradient is None
    assert third.terminal.sampler.weight.grad is None


class _TwoReceiverEntry(ScriptedSampler):
    def __init__(self, both_eligible):
        super().__init__([0, 1], [0.7, 0.3])
        self.both_eligible = both_eligible

    def sample_probabilities_and_indices(self, input):
        probabilities, _, _, auxiliary = super().sample_probabilities_and_indices(input)
        destinations = [[0, 1], [2, 1 if self.both_eligible else 3]]
        return (
            probabilities,
            torch.tensor(destinations, device=input.device),
            None,
            auxiliary,
        )


@pytest.mark.parametrize("both_eligible", [False, True])
def test_memory_two_senders_share_one_packed_receiver(both_eligible):
    torch.manual_seed(173)
    feedback = NeuronFeedbackConfig(
        feedback_option=NeuronFeedbackOptions.MEMORY,
        projections=IndependentFeedbackConfig(memory=LinearLayerConfig(bias_flag=True)),
        memory=PreviousVisitSumConfig(),
    )
    cluster = (
        _local_cluster(FixedRoundsExitConfig(rounds=2), count=4, feedback=feedback)
        .train()
        .double()
    )
    cluster.entry_sampler = _TwoReceiverEntry(both_eligible)
    first, receiver, second, _ = cluster.cluster.values()
    for neuron in (first, second):
        connections = neuron.terminal.neuron_connections.tolist()
        neuron.terminal.sampler = _ScalarGate(connections.index([2, 1, 1]))
    for neuron in cluster.cluster.values():
        neuron.nucleus.model = _Scale(1.0)
    state = TransformerEncoderLayerState(torch.randn((2, 4, 4), dtype=torch.double))
    result, trace = cluster(state, return_trace=True)
    assert trace.exit_coordinates[:, 0].tolist() == [2, 2]
    (result.hidden.sum() + result.loss).backward()
    assert first.terminal.sampler.weight.grad.abs().item() > 0
    second_gradient = second.terminal.sampler.weight.grad
    if both_eligible:
        assert second_gradient.abs().item() > 0
    else:
        assert second_gradient is None


def test_failed_revisit_releases_memory_and_visit_graphs(monkeypatch):
    from emperor.neuron._learning import LocalLearningPass

    linear = LinearLayerConfig(bias_flag=True)
    feedback = NeuronFeedbackConfig(
        feedback_option=NeuronFeedbackOptions.ALL,
        reconstruction=InputReconstructionConfig(),
        projections=IndependentFeedbackConfig(linear, linear, linear),
        memory=PreviousVisitSumConfig(),
        synthetic=DirectInputGradientConfig(),
    )
    cluster = _local_cluster(
        WeightedReadinessVoteConfig(min_rounds=2), feedback=feedback
    ).train()
    cluster.entry_sampler = ScriptedSampler([0], [1.0])
    site, _ = cluster.cluster.values()
    index = site.terminal.neuron_connections.tolist().index([1, 1, 1])
    site.terminal.sampler = ScriptedSampler([index], [1.0])
    routes = []
    visit = LocalLearningPass.visit

    def observe(route, *args):
        routes.append(route)
        return visit(route, *args)

    def abort_on_revisit(module, args):
        if args[2] is not None:
            raise RuntimeError("abort revisit")

    monkeypatch.setattr(LocalLearningPass, "visit", observe)
    with site.feedback.register_forward_pre_hook(abort_on_revisit):
        with pytest.raises(RuntimeError, match="abort revisit"):
            cluster(TransformerEncoderLayerState(torch.randn(2, 4, 4)))
    assert len(routes) == 2
    assert routes[0].memory is None
    assert not routes[0].visits and not routes[0].readiness
