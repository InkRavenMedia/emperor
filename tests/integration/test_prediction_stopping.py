import pytest
import torch

from emperor.halting import ConfidenceStabilityConfig
from emperor.neuron import NeuronCluster
from model_packages.test_cluster_local_learning import _prefer_revisit, _small_backbone
from models.catalog import model_package


def classifier(policy, family="vit", local=False):
    package = model_package(f"{family}/linear")
    settings = dict(
        _small_backbone(family),
        batch_size=2,
        cluster_flag=True,
        cluster_routing_mode="LEARNED",
        cluster_max_steps=3,
    )
    if local:
        settings["feedback_option"] = "RECONSTRUCTION"
    cfg = package.build_configuration(
        config_overrides=package.runtime_defaults_spec.parse_overrides(settings)
    )
    cfg.experiment_config.encoder_config.stopping_config = policy
    model = package.build_model(cfg).eval()
    cluster = next(c for c in model.modules() if isinstance(c, NeuronCluster))
    neuron = next(iter(cluster.cluster.values()))
    _prefer_revisit(neuron.terminal)
    calls = []
    neuron.register_forward_hook(lambda m, x, y: calls.append(x[0].hidden.size(0)))
    return model, calls


def test_confident_unstable_and_stable_uncertain():
    policy = ConfidenceStabilityConfig(entropy_threshold=0.1, kl_threshold=0.5)
    before = torch.tensor([[0.7, 0.3], [0.01, 0.99], [0.5, 0.5]]).log()
    now = torch.tensor([[0.99, 0.01], [0.99, 0.01], [0.5, 0.5]]).log()
    run = policy.start()
    assert not run.observe(before).any()
    assert run.observe(now).tolist() == [True, False, False]
    assert run.observe(now).tolist() == [True, True, False]


@pytest.mark.parametrize("family", ["vit", "mlp_mixer"])
@pytest.mark.parametrize("local", [False, True])
def test_stops_real_classifier_on_second_readout(family, local):
    model, calls = classifier(
        ConfidenceStabilityConfig(entropy_threshold=10.0, kl_threshold=100.0),
        family,
        local,
    )
    x = torch.randn(2, 1, 28, 28)
    with torch.no_grad():
        result = model(x)
    assert calls == [2, 2]
    assert torch.isfinite(result[0] if isinstance(result, tuple) else result).all()


def test_raven_stops_at_first_round():
    from emperor.halting import RavenConfig

    model, calls = classifier(RavenConfig(kl_threshold=100.0))
    model(torch.ones(2, 1, 28, 28))
    assert calls == [2]


@pytest.mark.parametrize("kind", ["cate", "dynamic"])
def test_temporal_rules_use_single_task_prediction(kind):
    from emperor.halting import CATEConfig, DynamicConfidenceConfig

    policy = (
        CATEConfig(initial_threshold=0.0)
        if kind == "cate"
        else DynamicConfidenceConfig(scale=2.0, threshold=0.0)
    )
    model, calls = classifier(policy, local=True)
    result = model(torch.ones(2, 1, 28, 28))
    assert calls == [2]
    logits = result[0] if isinstance(result, tuple) else result
    assert logits.requires_grad
    logits.sum().backward()
    assert any(p.grad is not None for p in model.output.parameters())


def test_answer_window_real_classifier():
    from emperor.halting import AnswerConvergenceConfig

    model, calls = classifier(
        AnswerConvergenceConfig(confidence_threshold=0.0, js_threshold=1.0)
    )
    model(torch.ones(2, 1, 28, 28))
    assert calls == [2, 2, 2]


@pytest.mark.parametrize("name", ["vit/linear", "linears/linear", "mlp_mixer/linear"])
def test_masked_readout_uses_reconstructed_output(name):
    from emperor.datasets.image.classification import Mnist
    from emperor.experiments import ExperimentTask
    from emperor.halting import ContinuousStabilityConfig

    package = model_package(name)
    settings = dict(
        _small_backbone(package.identity.model_type),
        batch_size=2,
        cluster_flag=True,
        cluster_max_steps=3,
    )
    if "CLUSTER_ROUTING_MODE" in package.runtime_defaults_spec.supported_keys:
        settings["cluster_routing_mode"] = "LEARNED"
    cfg = package.build_configuration(
        dataset=Mnist,
        experiment_task=ExperimentTask.MASKED_IMAGE_PRETRAINING,
        config_overrides=package.runtime_defaults_spec.parse_overrides(settings),
    )
    model = package.build_model(cfg).eval()
    cluster = next(c for c in model.modules() if isinstance(c, NeuronCluster))
    cluster.cfg.stopping_config = ContinuousStabilityConfig(distance_threshold=1e6)
    neuron = next(iter(cluster.cluster.values()))
    _prefer_revisit(neuron.terminal)
    calls = []
    model.decoder.register_forward_hook(lambda m, x, y: calls.append(y.detach()))
    image = torch.randn(2, 1, 28, 28)
    result = model(image)
    assert result.shape == image.shape
    assert len(calls) == 3
    torch.testing.assert_close(calls[1], calls[2])


def test_inspection_names_hard_stopping_alongside_existing_controllers():
    from models.inspection_cli import _details_suffix

    summary = _details_suffix({"halting": False, "stopping": "ConfidenceStability"})
    assert "stopping=ConfidenceStability" in summary and "halting=off" not in summary
    assert "halting=off" in _details_suffix({"halting": False})


def test_failed_readout_cannot_leak_history_or_task_context():
    from emperor.halting import TaskReadout

    model, calls = classifier(ConfidenceStabilityConfig(10, 100))
    inputs = torch.ones(2, 1, 28, 28)

    def fail_probe(module, args):
        raise RuntimeError("interrupted readout")

    handle = model.output.register_forward_pre_hook(fail_probe)
    try:
        with pytest.raises(RuntimeError, match="interrupted readout"):
            model(inputs)
    finally:
        handle.remove()
    with pytest.raises(ValueError, match="task readout"):
        TaskReadout.require()
    calls.clear()
    with torch.inference_mode():
        model(inputs)
    assert calls == [2, 2]
