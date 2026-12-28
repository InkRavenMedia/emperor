"""Directional targets require an active update on both sides of each difference."""

from dataclasses import replace

import pytest
import torch
from torch import Tensor, nn

from emperor.supervision import (
    FrequencyOptions,
    JacobianMatchingSupervisionConfig,
    SupervisedPass,
    SupervisionContext,
    SupervisionLossOptions,
)
from emperor.supervision import SupervisionSite as Site
from tests.unit.test_supervision_local import (
    adaptive_halting,
    batch,
    guidance,
    halting_stack,
    recurrent,
)


def directional_step(
    model: nn.Module, site: Site, path: str, tokens: Tensor, clean: Tensor, step: int
) -> SupervisedPass:
    config = JacobianMatchingSupervisionConfig(
        path=path,
        epsilon=0.125,
        weight=1.0,
        loss=SupervisionLossOptions.MSE,
        frequency=FrequencyOptions.SELECTED,
        steps=(step,),
    )
    plan = guidance(model, site, config)
    # The first visible coordinate receives +epsilon, identically in both views.
    plan.mask_seed = 1
    metadata = replace(batch(tokens), input_mask=tokens != clean)
    return plan(model, tokens, clean, batch=metadata)


def threshold_gate(model: nn.Module, path: str, threshold: float) -> None:
    weight, bias = model.get_submodule(path).parameters()
    with torch.no_grad():
        weight.copy_(torch.tensor([[64.0], [-64.0]]))
        nn.init.constant_(bias, -64.0 * threshold)


@pytest.mark.parametrize(
    "site,path",
    [
        (Site.RECURRENT, "encoder.step"),
        (Site.LINEAR, "encoder.step.block_model.layers.0.model"),
    ],
)
@pytest.mark.parametrize("full_halt", [False, True])
@pytest.mark.parametrize("teacher_halts", [False, True])
def test_shifted_act_trajectory_excludes_frozen_tokens_from_the_next_difference(
    site: Site, path: str, full_halt: bool, teacher_halts: bool
):
    model = recurrent(halting=adaptive_halting())
    # Every transition adds (1, 1), preserving x - y. A gate logit of zero
    # leaves the token active after step 1. Adding 1/8 gives logit 8 and
    # halts only the perturbed token in the designated view.
    threshold_gate(
        model, "encoder.step.pipeline.halting.model", 3 if teacher_halts else 1
    )
    tokens = torch.tensor([[[1.0, 0.0], [-8.0, 0.0]]])
    if full_halt:
        tokens = tokens[:, :1]
    clean = tokens.clone()
    clean[..., 1] = -2 if teacher_halts else 2
    result = directional_step(model, site, path, tokens, clean, 2)
    loss = result.loss()
    assert loss is not None
    # The optional second token always survives and has identical slopes.
    # Without the activity intersection, the first token adds a 1/epsilon error.
    torch.testing.assert_close(loss, torch.tensor(0.0))
    (coverage,) = result.coverage.values()
    assert coverage == (0.0 if full_halt else 1.0)
    weight = next(model.get_submodule("encoder.step.block_model").parameters())
    (gradient,) = torch.autograd.grad(loss, weight)
    assert not gradient.count_nonzero()


def test_fully_halted_layer_may_omit_its_projection_in_the_shifted_view():
    model = halting_stack()
    threshold_gate(model, "encoder.layers.0.pipeline.halting.model", 1)
    tokens = torch.tensor([[[1.0, 0.0]]])
    clean = torch.tensor([[[1.0, 2.0]]])
    result = directional_step(
        model, Site.LINEAR, "encoder.layers.1.model", tokens, clean, 1
    )
    torch.testing.assert_close(result.loss(), torch.tensor(0.0))
    (coverage,) = result.coverage.values()
    assert coverage == 0


class ConditionalProjection(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.branch = nn.Linear(2, 2)

    def forward(self, tokens: Tensor) -> Tensor:
        return self.branch(tokens) if tokens[0, 0, 0] <= 1 else tokens


def test_missing_projection_without_a_halt_is_a_route_change():
    tokens = torch.tensor([[[1.0, 0.0]]])
    clean = torch.tensor([[[1.0, 2.0]]])
    with pytest.raises(ValueError, match="branch requires the same route and shape"):
        directional_step(
            ConditionalProjection(), Site.LINEAR, "branch", tokens, clean, 1
        )


class RoutedProjection(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.branch = nn.Linear(2, 2)

    def forward(self, tokens: Tensor) -> Tensor:
        context = SupervisionContext.current()
        assert context is not None
        rows = tokens[:, 0, 0].argsort()
        with context.select_rows(rows, visit=1):
            output = self.branch(tokens[rows])
        return output[rows.argsort()]


def test_perturbation_cannot_pair_different_rows_with_the_same_shape():
    # Row 0 moves ahead of row 1 in value when perturbed. Row 1's first
    # feature is masked and stays fixed between the two runs.
    tokens = torch.tensor([[[1.0, 0.0]], [[1.0625, 0.0]]])
    clean = torch.tensor([[[1.0, 2.0]], [[3.0, 0.0]]])
    with pytest.raises(ValueError, match="branch requires the same route and shape"):
        directional_step(RoutedProjection(), Site.LINEAR, "branch", tokens, clean, 1)
