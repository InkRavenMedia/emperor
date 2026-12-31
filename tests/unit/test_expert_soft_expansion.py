"""Numerical contracts for widening an existing Soft MoE at a stage boundary."""

import copy

import pytest
import torch
from torch import nn

from emperor.experts import SoftExpertExpansion
from emperor.transformer import TransformerEncoderLayerState
from tests.unit.test_attention_soft_moe import attention_config
from tests.unit.test_expert_soft_moe import expert_config
from tests.unit.test_neuron_region_encoders import encoder_template


def encoder(experts, weight="MatrixWeightsMixtureConfig", bank=3):
    template = encoder_template(
        experts,
        attention_option="SoftMixtureAttentionConfig",
        stack_num_layers=1,
        soft_moe_slots_per_expert=2,
        weight_option_flag=True,
        weight_option=weight,
        weight_mixture_num_experts=bank,
        bias_option_flag=True,
        bias_option="GeneratorDynamicBiasConfig",
    )
    return template.neuron_config.nucleus_config.build().eval()


@pytest.mark.parametrize("copy_from", [None, 1])
@pytest.mark.parametrize(
    "weight", ["MatrixWeightsMixtureConfig", "HypernetworkDynamicWeightConfig"]
)
def test_vit_expansion_preserves_every_original_and_extends_slots_by_role(
    weight, copy_from
):
    source, candidate = [encoder(n, weight) for n in (2, 4)]
    with torch.no_grad():
        for value in source.parameters():
            value.uniform_(-0.2, 0.2)
    original = copy.deepcopy(source.state_dict())
    rng = torch.get_rng_state()
    before = tuple(candidate.parameters())
    assert SoftExpertExpansion.initialize(source, candidate, copy_from=copy_from) == 2
    assert torch.equal(rng, torch.get_rng_state())
    torch.testing.assert_close(original, source.state_dict(), rtol=0, atol=0)
    assert tuple(candidate.parameters()) == before
    storage = {value.untyped_storage() for value in before}
    assert len(storage) == len(before)
    assert all(value.untyped_storage() not in storage for value in source.parameters())

    def expected(values):
        return torch.stack(values).mean(0) if copy_from is None else values[copy_from]

    expanded = candidate.state_dict()
    widened = []
    for path, old in original.items():
        new = expanded[path]
        if old.shape == new.shape:
            torch.testing.assert_close(new, old, rtol=0, atol=0)
            continue
        assert ".soft_router." in path
        widened.append(path)
        # One row per projection or generated matrix row. The slots stay paired.
        old_rows = old.reshape(-1, 2, 2)
        new_rows = new.reshape(-1, 4, 2)
        torch.testing.assert_close(new_rows[:, :2], old_rows, rtol=0, atol=0)
        for i in (2, 3):
            torch.testing.assert_close(new_rows[:, i], expected(old_rows.unbind(1)))
    assert any("bias_model" in path for path in widened)
    assert any("weight_model" in path for path in widened)
    if weight == "MatrixWeightsMixtureConfig":
        assert any("parameter_bank" in path for path in widened)

    roles = set()
    for name, old_group in source.named_modules():
        role = name.split(".")[-1]
        if role not in {"expert_modules", "query_model", "output_model"}:
            continue
        roles.add(role)
        new_group = candidate.get_submodule(name)
        assert len(new_group) == 4
        for key in old_group[0].state_dict():
            seed = expected([expert.state_dict()[key] for expert in old_group])
            for i in (2, 3):
                torch.testing.assert_close(new_group[i].state_dict()[key], seed)
    assert roles == {"expert_modules", "query_model", "output_model"}
    SoftExpertExpansion.set_contribution(candidate, 2, 0.1)
    state = TransformerEncoderLayerState(hidden=torch.randn(1, 5, 8))
    assert torch.isfinite(candidate(state).hidden).all()


@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("attention", [True, False])
def test_bounded_ramp_interpolates_real_outputs_and_preserves_dispatch(
    attention, causal
):
    torch.manual_seed(24)
    if attention:
        source, candidate = [
            attention_config(experts=n, causal_attention_mask_flag=causal)
            .build()
            .eval()
            for n in (2, 4)
        ]
        router = candidate.projector.soft_router
    else:
        source, candidate = [
            expert_config(experts=n, scoring_layers=2).build() for n in (2, 4)
        ]
        router = candidate.soft_router
    SoftExpertExpansion.initialize(source, candidate)
    inputs = torch.randn(2, 5, 8 if attention else 3)
    padding = torch.tensor([[False] * 3 + [True, True], [True] * 5])
    mask = (~padding).unsqueeze(-1)

    def output(model):
        if attention:
            return model(inputs, inputs, inputs, padding)[0]
        return model(inputs, skip_mask=mask, causal_prefix_flag=causal)[0]

    original, full = output(source), output(candidate)
    full_dispatch, full_combine = router(
        inputs, mask, causal_prefix_flag=causal
    ).weights
    for alpha in (0.01, 0.5, 1.0):
        SoftExpertExpansion.set_contribution(candidate, 2, alpha)
        actual = output(candidate)
        torch.testing.assert_close(actual, torch.lerp(original, full, alpha))
        assert torch.isfinite(actual).all() and actual[padding].count_nonzero() == 0
        dispatch, combine = router(inputs, mask, causal_prefix_flag=causal).weights
        torch.testing.assert_close(dispatch, full_dispatch, atol=0, rtol=0)
        torch.testing.assert_close(combine.flatten(2).sum(-1), (~padding).float())
        torch.testing.assert_close(combine[:, :, 2:], alpha * full_combine[:, :, 2:])
        if alpha == 1:
            assert torch.equal(actual, full)


@pytest.mark.training
def test_first_positive_contribution_trains_new_experts_and_slot_logits():
    torch.manual_seed(3)
    source, candidate = [expert_config(experts=n).build() for n in (2, 3)]
    SoftExpertExpansion.initialize(source, candidate)
    SoftExpertExpansion.set_contribution(candidate, 2, 0.01)
    optimizer = torch.optim.SGD(candidate.parameters(), lr=0.1)
    projection = candidate.soft_router.router.model.layers[-1].model.weight_params
    new_weight = candidate.expert_modules[2].layers[0].model.weight_params
    before = new_weight.detach().clone()
    candidate(torch.randn(2, 5, 3))[0].square().sum().backward()
    assert projection.grad[:, 4:].abs().sum() > 0
    assert new_weight.grad.abs().sum() > 0
    assert all(value.grad is None for value in source.parameters())
    optimizer.step()
    assert not torch.equal(before, new_weight)


@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
def test_finite_mean_at_dtype_limit(dtype):
    source, candidate = [expert_config(experts=n).build().to(dtype) for n in (2, 3)]
    limit = torch.finfo(dtype).max
    with torch.no_grad():
        for value in source.parameters():
            value.fill_(limit)
    SoftExpertExpansion.initialize(source, candidate)
    assert all((value == limit).all() for value in candidate.parameters())


@pytest.mark.parametrize(
    "case",
    [
        "missing",
        "same",
        "shrink",
        "slots",
        "scoring",
        "dtype",
        "alias",
        "shared",
        "shape",
        "projection",
        "role",
        "bank",
        "copy",
        "nonfinite",
    ],
)
def test_incompatible_expansion_is_rejected_before_copying(case):
    source = expert_config().build()
    options = dict(experts=3)
    if case == "same":
        options["experts"] = 2
    if case == "shrink":
        options["experts"] = 1
    if case == "slots":
        options["slots"] = 3
    if case == "scoring":
        options["scoring_layers"] = 2
    candidate = expert_config(**options).build()
    if case == "missing":
        source, candidate = nn.Linear(3, 3), nn.Linear(3, 3)
    if case == "dtype":
        candidate.double()
    if case == "alias":
        candidate.expert_modules[2] = source.expert_modules[0]
    if case == "shared":
        candidate.expert_modules[2] = candidate.expert_modules[0]
    if case == "shape":
        candidate.expert_modules[2].layers[1].model.bias_params = nn.Parameter(
            torch.zeros(4)
        )
    if case == "projection":
        head = candidate.soft_router.router.model.layers[-1].model
        head.bias_params = nn.Parameter(torch.zeros(4))
    if case == "role":
        last = candidate.expert_modules[2].layers[1].model
        del last.bias_params
        last.register_buffer("bias_params", torch.zeros(3))
    if case == "bank":
        source, candidate = encoder(2), encoder(3, bank=5)
    if case == "nonfinite":
        with torch.no_grad():
            source.expert_modules[1].layers[1].model.bias_params.fill_(float("inf"))
    before = copy.deepcopy(candidate.state_dict())
    rng = torch.get_rng_state()
    with pytest.raises(ValueError):
        SoftExpertExpansion.initialize(
            source, candidate, copy_from=2 if case == "copy" else None
        )
    torch.testing.assert_close(candidate.state_dict(), before, rtol=0, atol=0)
    assert torch.equal(torch.get_rng_state(), rng)


@pytest.mark.parametrize(
    "old,alpha",
    [
        (0, 0.2),
        (3, 0.1),
        (True, 0.3),
        (2, 0),
        (2, -0.5),
        (2, 1.01),
        (2, float("nan")),
        (2, True),
    ],
)
def test_contribution_requires_live_experts_and_positive_bounded_mass(old, alpha):
    candidate = expert_config(experts=3).build()
    with pytest.raises(ValueError):
        SoftExpertExpansion.set_contribution(candidate, old, alpha)


@pytest.mark.parametrize("view", [False, True])
def test_expansion_cannot_silently_untie_source_experts(view):
    old, new = [expert_config(experts=n).build() for n in (2, 3)]
    p = old.expert_modules[0].layers[0].model.weight_params
    old.expert_modules[1].layers[0].model.weight_params = (
        nn.Parameter(p.detach().view_as(p)) if view else p
    )
    before = copy.deepcopy(new.state_dict())
    with pytest.raises(ValueError, match="storage"):
        SoftExpertExpansion.initialize(old, new)
    torch.testing.assert_close(new.state_dict(), before, rtol=0, atol=0)
