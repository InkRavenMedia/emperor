"""Exercise every independent level combination with nonzero existing switch loss."""

from itertools import product

import pytest
import torch

from emperor.supervision import (
    ClassificationConsistencySupervisionConfig,
    EmbeddingReconstructionSupervisionConfig,
    FrequencyOptions,
    FuturePredictionSupervisionConfig,
    ImprovementPredictionSupervisionConfig,
    PredictorConfig,
    PredictorOptions,
    RelationalDistillationSupervisionConfig,
    SupervisionLossOptions,
)
from tests.model_packages.vit.test_supervision import joint_model, labeled_pair
from tests.model_packages.vit.test_supervision_neuron import cluster


def run_cluster(levels, images):
    layer, recurrent, neuron = levels
    options = {}
    if layer:
        options["layer_supervision_configs"] = [
            EmbeddingReconstructionSupervisionConfig(
                loss=SupervisionLossOptions.MSE, weight=0.13, diagnostics_flag=True
            ),
            RelationalDistillationSupervisionConfig(weight=0.04, diagnostics_flag=True),
        ]
    if recurrent:
        options["recurrent_supervision_configs"] = [
            FuturePredictionSupervisionConfig(
                loss=SupervisionLossOptions.MSE,
                predictor_config=PredictorConfig(option=PredictorOptions.DIRECT),
                weight=0.05,
                diagnostics_flag=True,
            ),
            ClassificationConsistencySupervisionConfig(
                frequency=FrequencyOptions.LAST, weight=0.03, diagnostics_flag=True
            ),
        ]
    if neuron:
        options["neuron_supervision_configs"] = [
            EmbeddingReconstructionSupervisionConfig(
                loss=SupervisionLossOptions.L1, weight=0.21, diagnostics_flag=True
            )
        ]
    torch.manual_seed(19)
    network = cluster(cluster_terminal_sampler_switch_loss_weight=0.01, **options)
    mask = network.spatial_mask(images, deterministic=True)
    torch.manual_seed(71)
    calls = []
    with network.encoder.register_forward_pre_hook(
        lambda _, args: calls.append((torch.is_grad_enabled(), len(args[0])))
    ):
        logits, decoded, aux = network(images, mask=mask)
    assert calls == [(True, len(images) * (2 if layer or recurrent or neuron else 1))]
    stats = network.supervision.diagnostics if any(levels) else {}
    terms = {
        key.split(".", 1)[1]: value
        for key, value in stats.items()
        if key.endswith(".loss")
    }
    assert len(terms) == 2 * layer + 2 * recurrent + neuron
    assert all(value > 0 and not value.requires_grad for value in terms.values())
    gradient = torch.autograd.grad(aux, images)[0]
    return logits.detach(), decoded.detach(), aux.detach(), gradient, terms


@pytest.fixture(scope="module")
def all_levels():
    torch.manual_seed(7)
    images = torch.randn(4, 3, 32, 32, requires_grad=True)
    return {
        options: run_cluster(options, images)
        for options in product((False, True), repeat=3)
    }


@pytest.mark.parametrize(
    "layer,recurrent,neuron", list(product((False, True), repeat=3))
)
def test_nested_level_combinations_are_additive(all_levels, layer, recurrent, neuron):
    levels = layer, recurrent, neuron
    baseline_logits, baseline_decoder, existing, initial_grad, _ = all_levels[
        False, False, False
    ]
    logits, decoded, aux, gradient, terms = all_levels[levels]
    assert existing > 0
    torch.testing.assert_close(logits, baseline_logits, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(decoded, baseline_decoder, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(aux, existing + sum(terms.values()))
    expected = initial_grad.clone()
    for i, enabled in enumerate(levels):
        if enabled:
            independent = all_levels[tuple(j == i for j in range(3))]
            for key, amount in independent[-1].items():
                torch.testing.assert_close(terms[key], amount)
            expected += independent[3] - initial_grad
    torch.testing.assert_close(gradient, expected)
    if any(levels):
        assert not torch.equal(gradient, initial_grad)


def test_real_improvement_head_uses_only_training_error_and_keeps_classifier_stopped():
    torch.manual_seed(13)
    model = joint_model(
        recurrent_flag=True,
        recurrent_initial_iterations=3,
        recurrent_max_steps=3,
        recurrent_no_gradient_transition_count=0,
        recurrent_supervision_configs=[
            ImprovementPredictionSupervisionConfig(diagnostics_flag=True)
        ],
    )
    values = []
    with model.network.register_forward_hook(
        lambda _, args, out: values.append(out[2])
    ):
        model.training_step(labeled_pair(), 0)
    (loss,) = values
    assert torch.isfinite(loss) and loss > 0
    loss.backward()
    assert model.network.supervision.objectives[0].predictor.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.network.classifier.parameters())
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in model.network.encoder.parameters()
    )
