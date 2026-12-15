from dataclasses import replace

import pytest
import torch

from emperor.linears import LinearLayerConfig
from emperor.neuron import IndependentFeedbackConfig, NeuronFeedbackConfig
from emperor.neuron._feedback import NeuronFeedback


def test_reconstruction_uses_its_own_projection_and_only_valid_rows():
    projection = LinearLayerConfig(bias_flag=True)
    config = NeuronFeedbackConfig(
        projections=IndependentFeedbackConfig(reconstruction=projection)
    )
    first = NeuronFeedback(config, width=3)
    second = NeuronFeedback(config, width=3)
    assert projection.input_dim is None and projection.output_dim is None
    assert not {id(p) for p in first.parameters()} & {
        id(p) for p in second.parameters()
    }
    assert len(list(first.parameters())) == 2

    values = torch.randn(2, 4, 3).transpose(0, 1).requires_grad_()
    valid = torch.tensor([[False, True], [True, True], [True, False], [False, False]])
    result = first(values, valid)
    assert result.memory is result.synthetic is result.auxiliary is None
    assert result.reconstruction.shape == values.shape
    projection = first.projections.reconstruction.layer
    torch.testing.assert_close(result.reconstruction[valid], projection(values[valid]))
    assert result.reconstruction[~valid].count_nonzero() == 0
    result.reconstruction.sum().backward()
    assert values.grad[~valid].count_nonzero() == 0
    assert all(p.grad is not None for p in first.parameters())


def shared_config():
    from emperor.augmentations.adaptive_parameters import (
        AdaptiveLinearLayerConfig,
        AdaptiveParameterAugmentationConfig,
        LinearDecayConfig,
    )
    from emperor.neuron import (
        DirectInputGradientConfig,
        PreviousVisitSumConfig,
        SharedFeedbackConfig,
    )
    from support.adaptive_generation import weight_mixture_config

    trunk = AdaptiveLinearLayerConfig(
        bias_flag=True,
        adaptive_augmentation_config=AdaptiveParameterAugmentationConfig(
            weight_config=weight_mixture_config(
                output_dim=2,
                decay_config=LinearDecayConfig(decay_rate=0.1, decay_warmup_batches=0),
            )
        ),
    )
    readout = LinearLayerConfig(bias_flag=True)
    return NeuronFeedbackConfig(
        projections=SharedFeedbackConfig(
            trunk=trunk,
            reconstruction_readout=readout,
            memory_readout=readout,
            synthetic_readout=readout,
        ),
        memory=PreviousVisitSumConfig(),
        synthetic=DirectInputGradientConfig(),
    )


def test_trunk_shares_features_and_schedule_without_tying_role_outputs():
    feedback = NeuronFeedback(shared_config(), width=2).double()
    projections = feedback.projections
    assert len({id(p) for p in feedback.parameters()}) == len(
        list(feedback.named_parameters(remove_duplicate=False))
    )
    readouts = (projections.reconstruction, projections.synthetic, projections.memory)
    assert len({id(m.layer.weight_params) for m in readouts}) == 3
    calls = []
    trunk = projections.trunk.layer
    hook = trunk.register_forward_hook(lambda _, inputs, result: calls.append(result))
    decay = trunk.adaptive_behaviour.weight_model._decay_policy.decay_step
    current = torch.randn(3, 5, 2, dtype=torch.float64, requires_grad=True)
    valid = torch.ones(3, 5, dtype=torch.bool)
    first = feedback(current, valid)
    assert first.memory is None and len(calls) == 1
    assert decay.item() == 1
    previous = torch.randn_like(current, requires_grad=True)
    eligible = valid.clone()
    eligible[1] = False
    next_visit = feedback(current, valid, previous + current, eligible)
    hook.remove()
    assert decay.item() == 2 and len(calls) == 3
    features = calls[1]
    torch.testing.assert_close(
        next_visit.reconstruction[valid], projections.reconstruction.layer(features)
    )
    torch.testing.assert_close(
        next_visit.synthetic[valid], projections.synthetic.layer(features)
    )
    torch.testing.assert_close(
        next_visit.memory[eligible], projections.memory.layer(calls[2])
    )
    assert next_visit.memory[~eligible].count_nonzero() == 0
    (
        next_visit.reconstruction.sum()
        + next_visit.synthetic.sum()
        + next_visit.memory.sum()
    ).backward()
    assert previous.grad is None
    assert all(p.grad is not None for p in feedback.parameters())


def test_invalid_feedback_settings_fail_before_projection_builds():
    config = shared_config()
    dense = LinearLayerConfig(bias_flag=True)
    for invalid, match in (
        (replace(config, reconstruction=None), "reconstruction"),
        (replace(config, synthetic=None), "synthetic"),
        (replace(config, memory=None), "memory"),
        (replace(config, projections=replace(config.projections, trunk=None)), "trunk"),
        (replace(config, memory=replace(config.memory, weight=float("nan"))), "weight"),
        (
            replace(config, synthetic=replace(config.synthetic, return_weight=-1)),
            "return_weight",
        ),
        (
            replace(
                config,
                projections=IndependentFeedbackConfig(
                    dense, dense, replace(dense, input_dim=1)
                ),
            ),
            "input_dim",
        ),
    ):
        before = torch.random.get_rng_state()
        with pytest.raises((ValueError, TypeError), match=match):
            NeuronFeedback(invalid, width=2)
        assert torch.equal(before, torch.random.get_rng_state())


def test_independent_heads_use_distinct_registered_weights_and_call_schedules():
    shared = shared_config()
    projection = shared.projections.trunk
    config = replace(
        shared,
        projections=IndependentFeedbackConfig(projection, projection, projection),
    )
    config.validate(width=2)
    feedback = NeuronFeedback(config, width=2)
    h = torch.randn(2, 4, 2)
    valid = torch.ones(2, 4, dtype=torch.bool)
    output = feedback(h, valid, h, ~valid)
    assert output.memory is None
    assert output.synthetic is not None
    decays = {
        name.split(".")[1]: counter.item()
        for name, counter in feedback.named_buffers()
        if name.endswith("decay_step")
    }
    assert decays == {"reconstruction": 1, "memory": 0, "synthetic": 1}
    assert len({id(p) for p in feedback.parameters()}) == len(
        list(feedback.named_parameters(remove_duplicate=False))
    )


def grouped_template(grouping):
    trunk = shared_config().projections.trunk
    augmentation = replace(trunk.adaptive_augmentation_config, grouping_config=grouping)
    return NeuronFeedbackConfig(
        projections=IndependentFeedbackConfig(
            reconstruction=replace(trunk, adaptive_augmentation_config=augmentation)
        )
    )


@pytest.mark.parametrize("order", ["BATCH_FIRST", "SEQUENCE_FIRST"])
@pytest.mark.parametrize("layout", [{"chunk_size": 3}, {"group_count": 2}])
def test_grouped_feedback_respects_image_boundaries_valid_lengths_and_order(
    order, layout
):
    from emperor.augmentations.adaptive_parameters import (
        AdaptiveParameterGroupingScopeOptions as Scope,
    )
    from emperor.augmentations.adaptive_parameters import (
        AdaptiveParameterInputOrderOptions as Order,
    )
    from emperor.augmentations.adaptive_parameters import (
        MeanGroupingConfig,
    )

    template = MeanGroupingConfig(
        scope=Scope.SEQUENCE, sequence_length=6, input_order=Order[order], **layout
    )
    feedback = NeuronFeedback(grouped_template(template), width=2)
    values = torch.randn(4, 6, 2, requires_grad=True)
    lengths = torch.tensor([6, 3, 0, 6])
    valid = torch.arange(6)[None, :] < lengths[:, None]
    result = feedback(values, valid).reconstruction
    assert result[~valid].count_nonzero() == 0
    assert (
        feedback.projections.reconstruction.layer.adaptive_behaviour.weight_model._decay_policy.decay_step.item()
        == 1
    )
    assert template.effective_sequence_length() == 6
    result[0].sum().backward()
    assert values.grad[1:].count_nonzero() == 0
    feedback.eval()
    changed = values.detach().clone()
    changed[1:] += 30
    reference = feedback(values, valid).reconstruction
    torch.testing.assert_close(feedback(changed, valid).reconstruction[0], reference[0])
    changed = values.detach().clone()
    changed[~valid] = float("nan")
    torch.testing.assert_close(feedback(changed, valid).reconstruction, reference)
    valid[0, 2] = False
    with pytest.raises(ValueError, match="padding"):
        feedback(values, valid)


def test_grouped_feedback_rejects_flattened_rows_even_if_count_divides_evenly():
    from emperor.augmentations.adaptive_parameters import (
        AdaptiveParameterGroupingScopeOptions as Scope,
    )
    from emperor.augmentations.adaptive_parameters import (
        MeanGroupingConfig,
    )

    config = grouped_template(MeanGroupingConfig(scope=Scope.ROWS, chunk_size=2))
    with pytest.raises(ValueError, match="SEQUENCE"):
        NeuronFeedback(config, width=2)


def adaptive_weights():
    from emperor.augmentations.adaptive_parameters import (
        BankExpansionFactorOptions,
        BroadcastSumDynamicWeightConfig,
        HypernetworkDynamicWeightConfig,
        LayeredWeightedBankDynamicWeightConfig,
        LowRankDynamicWeightConfig,
        OuterProductDynamicWeightConfig,
        SoftWeightedBankDynamicWeightConfig,
        WeightNormalizationConfig,
        WeightNormalizationOptions,
        WeightNormalizationPositionOptions,
    )
    from support.adaptive_generation import modulated_config, weight_mixture_config
    from support.adaptive_grouping import linear_stack_config

    model = linear_stack_config(2, 2)
    common = dict(model_config=model, generator_depth=1)
    factor = BankExpansionFactorOptions.FACTOR_OF_TWO
    normalization = WeightNormalizationConfig(
        normalization_option=WeightNormalizationOptions.SOFTSIGN,
        normalization_learnable_scale_flag=False,
        normalization_position_option=WeightNormalizationPositionOptions.DISABLED,
    )
    return (
        OuterProductDynamicWeightConfig(share_generator_flag=True, **common),
        BroadcastSumDynamicWeightConfig(
            share_generator_flag=True, normalization_config=normalization, **common
        ),
        LowRankDynamicWeightConfig(share_generator_flag=False, **common),
        modulated_config(input_dim=2, output_dim=2, model_config=model),
        HypernetworkDynamicWeightConfig(**common),
        LayeredWeightedBankDynamicWeightConfig(bank_expansion_factor=factor, **common),
        SoftWeightedBankDynamicWeightConfig(bank_expansion_factor=factor, **common),
        weight_mixture_config(output_dim=2),
    )


def adaptive_biases():
    from emperor.augmentations.adaptive_parameters import (
        AdditiveDynamicBiasConfig,
        AffineTransformDynamicBiasConfig,
        BankExpansionFactorOptions,
        GeneratorDynamicBiasConfig,
        MultiplicativeDynamicBiasConfig,
        WeightedBankDynamicBiasConfig,
    )
    from emperor.layers import ActivationOptions
    from support.adaptive_generation import bias_mixture_config
    from support.adaptive_grouping import linear_stack_config

    model = linear_stack_config(2, 2)
    gated = dict(model_config=model, gate_activation=ActivationOptions.DISABLED)
    return (
        AdditiveDynamicBiasConfig(**gated),
        AffineTransformDynamicBiasConfig(model_config=model),
        MultiplicativeDynamicBiasConfig(**gated),
        GeneratorDynamicBiasConfig(model_config=model),
        WeightedBankDynamicBiasConfig(
            model_config=model,
            bank_expansion_factor=BankExpansionFactorOptions.FACTOR_OF_TWO,
        ),
        bias_mixture_config(output_dim=2),
    )


def combined_components():
    from emperor.augmentations.adaptive_parameters import (
        MaskDimensionOptions,
        PerAxisScoreMaskConfig,
        StandardDynamicDiagonalConfig,
    )
    from emperor.layers import ActivationOptions
    from support.adaptive_grouping import linear_stack_config

    return {
        "weight_config": adaptive_weights()[0],
        "bias_config": adaptive_biases()[0],
        "diagonal_config": StandardDynamicDiagonalConfig(
            model_config=linear_stack_config(2, 2),
            output_activation=ActivationOptions.DISABLED,
        ),
        "mask_config": PerAxisScoreMaskConfig(
            mask_dimension_option=MaskDimensionOptions.COLUMN,
            mask_threshold=0.5,
            mask_surrogate_scale=1.0,
            mask_floor=0.0,
            model_config=linear_stack_config(2, 2),
        ),
    }


@pytest.mark.parametrize(
    "components",
    [
        *(
            pytest.param({"weight_config": w}, id=type(w).__name__)
            for w in adaptive_weights()
        ),
        *(
            pytest.param({"bias_config": b}, id=type(b).__name__)
            for b in adaptive_biases()
        ),
        pytest.param(combined_components(), id="combined_adaptive_components"),
    ],
)
def test_projection_variants_match_direct_builds(components):
    from emperor.augmentations.adaptive_parameters import (
        AdaptiveLinearLayerConfig,
        AdaptiveParameterAugmentationConfig,
    )

    template = AdaptiveLinearLayerConfig(
        bias_flag=True,
        adaptive_augmentation_config=AdaptiveParameterAugmentationConfig(**components),
    )
    config = NeuronFeedbackConfig(IndependentFeedbackConfig(template))
    feedback = NeuronFeedback(config, width=2)
    direct = template.build(LinearLayerConfig(input_dim=2, output_dim=2))
    direct.load_state_dict(feedback.projections.reconstruction.layer.state_dict())
    h = torch.randn(4, 3, 2, requires_grad=True)
    mask = torch.tensor(
        [
            [False, True, True],
            [True, True, True],
            [True, False, True],
            [True, False, False],
        ]
    )
    out = feedback(h, mask).reconstruction
    ref = direct(h[mask])
    torch.testing.assert_close(out[mask], ref)
    torch.testing.assert_close(
        torch.autograd.grad(out.sum(), h)[0],
        torch.autograd.grad(ref.sum(), h)[0],
    )


def test_feedback_skips_empty_roles_and_preserves_counters_after_error():
    feedback = NeuronFeedback(shared_config(), width=2)
    values = torch.randn(3, 5, 2)
    valid = torch.zeros(3, 5, dtype=torch.bool)
    output = feedback(values, valid, values, valid)
    assert output.memory is None
    assert (
        output.reconstruction.count_nonzero() == output.synthetic.count_nonzero() == 0
    )
    counter = feedback.projections.trunk.layer.adaptive_behaviour.weight_model._decay_policy.decay_step
    assert counter.item() == 0

    def fail_projection(module, inputs, output):
        raise RuntimeError("interrupted feedback")

    hook = feedback.projections.memory.register_forward_hook(fail_projection)
    try:
        with pytest.raises(RuntimeError, match="interrupted feedback"):
            feedback(values, ~valid, values, ~valid)
    finally:
        hook.remove()
    assert counter.item() == 0
    feedback(values, ~valid, values, ~valid)
    assert counter.item() == 1


def test_empty_feedback_keeps_the_input_derivative_without_touching_parameters():
    feedback = NeuronFeedback(shared_config(), width=2)
    features = torch.randn(2, 4, 2, requires_grad=True)
    none_valid = torch.zeros(2, 4, dtype=torch.bool)
    output = feedback(features, none_valid)
    output.reconstruction.sum().backward()
    torch.testing.assert_close(features.grad, torch.zeros_like(features))
    assert all(parameter.grad is None for parameter in feedback.parameters())


@pytest.mark.parametrize("return_mode", ["direct", "zero", "frozen", "shuffled"])
def test_shared_gradient_matches_sum_of_independent_adaptive_calls(return_mode):
    from copy import deepcopy

    torch.manual_seed(120)
    feedback = NeuronFeedback(shared_config(), width=2).double()
    heads = feedback.projections
    if return_mode == "frozen":
        heads.synthetic.requires_grad_(False)
    current = torch.randn(3, 5, 2, dtype=torch.float64, requires_grad=True)
    valid = torch.arange(5) < torch.tensor([4, 3, 5])[:, None]
    overlap = valid.clone()
    overlap[1] = False
    context = torch.randn_like(current)
    seed = torch.randn_like(current)
    if return_mode == "shuffled":
        seed = seed.roll(1, (0,))
    if return_mode == "zero":
        seed = torch.zeros_like(seed)
    roles = (heads.reconstruction, heads.memory, heads.synthetic)
    trunks = [deepcopy(heads.trunk.layer) for _ in roles]
    readouts = [deepcopy(role.layer) for role in roles]
    prediction = feedback(current, valid, context, overlap)
    torch.autograd.backward(
        [prediction.reconstruction, prediction.memory, prediction.synthetic],
        [current.detach(), context, seed],
    )
    for source, mask, incoming, trunk, readout in zip(
        (current.detach(), context, current.detach()),
        (valid, overlap, valid),
        (current.detach(), context, seed),
        trunks,
        readouts,
        strict=True,
    ):
        readout(trunk(source[mask])).backward(incoming[mask])
    for parameter, copies in zip(
        heads.trunk.layer.parameters(),
        zip(*(trunk.parameters() for trunk in trunks), strict=True),
        strict=True,
    ):
        torch.testing.assert_close(parameter.grad, sum(p.grad for p in copies))
    for role, reference in zip(roles, readouts, strict=True):
        for parameter, expected in zip(
            role.layer.parameters(), reference.parameters(), strict=True
        ):
            torch.testing.assert_close(parameter.grad, expected.grad)


def test_shared_auxiliary_is_collected_once_per_real_call(monkeypatch):
    feedback = NeuronFeedback(shared_config(), width=2)
    trunk = feedback.projections.trunk.layer
    contributions = iter([torch.tensor(0.25), torch.tensor(0.5), torch.tensor(0.75)])
    monkeypatch.setattr(trunk, "get_auxiliary_loss", lambda: next(contributions))
    values = torch.randn(4, 3, 2)
    valid = torch.ones(4, 3, dtype=torch.bool)
    first = feedback(values, valid)
    torch.testing.assert_close(first.auxiliary, torch.tensor(0.25))
    second = feedback(values, valid, values, valid)
    torch.testing.assert_close(second.auxiliary, torch.tensor(1.25))
