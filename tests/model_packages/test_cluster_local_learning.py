import pytest
import torch
import torch.nn.functional as F

from emperor.neuron import LocalLearningBatch, NeuronCluster, NeuronFeedbackOptions
from models.catalog import discover_model_packages


def _small_backbone(family):
    if family == "transformer":
        return {
            "model_dim": 8,
            "vocab_size": 32,
            "source_sequence_length": 5,
            "target_sequence_length": 4,
            "encoder_num_layers": 1,
            "decoder_num_layers": 1,
            "ff_stack_hidden_dim": 8,
        }
    dimensions = {"hidden_dim": 8, "stack_num_layers": 1}
    if family == "bert":
        dimensions.update(input_dim=32, output_dim=32, sequence_length=5)
    if family in {"vit", "mlp_mixer"}:
        dimensions.update(image_patch_size=14)
    return dimensions


def _cluster_model(package, option, shared=None, *, update=None):
    spec = package.runtime_defaults_spec
    settings = {
        **_small_backbone(package.identity.model_type),
        "batch_size": 2,
        "cluster_flag": True,
        "cluster_max_steps": 1,
    }
    if option is not None:
        settings["feedback_option"] = option.name
    if update is not None:
        settings["update_option"] = update
    if shared is not None:
        settings["local_learning_shared_flag"] = shared
    if option is NeuronFeedbackOptions.ALL:
        settings["local_learning_readiness_flag"] = True
        settings["local_learning_readiness_min_rounds"] = 2
    if "CLUSTER_ROUTING_MODE" in spec.supported_keys:
        settings["cluster_routing_mode"] = "LEARNED"
    config = package.build_configuration(
        config_overrides=spec.parse_overrides(settings)
    )
    return package.build_model(config).train()


@torch.no_grad()
def _prefer_revisit(terminal):
    index = terminal.neuron_connections.tolist().index([1, 1, 1])
    projection = terminal.sampler.router.model.layers[0].model
    projection.weight_params.zero_()
    projection.bias_params.zero_()
    projection.bias_params[index] = 3.0


def _losses(model, family):
    if family == "bert":
        tokens = torch.tensor([[2, 14, 7, 9, 3], [2, 11, 14, 3, 0]])
        mlm, nsp, auxiliary = model(tokens, tokens.ne(0), torch.zeros_like(tokens))
        masked = F.cross_entropy(mlm[tokens.eq(14)], torch.tensor([4, 8]))
        sentence = F.cross_entropy(nsp, torch.tensor([0, 1]))
        return masked + sentence, auxiliary
    if family == "transformer":
        pad = model.cfg.experiment_config.pad_token_id
        source = torch.tensor([[2, pad, 7, 9, 3], [2, 11, pad, 5, 3]])
        target = torch.tensor([[2, 8, 11, 3], [2, 10, 7, 3]])
        logits, auxiliary = model(source, target[:, :-1])
        return F.cross_entropy(logits.transpose(1, 2), target[:, 1:]), auxiliary
    result = model(torch.randn(2, 1, 28, 28))
    logits, auxiliary = result if isinstance(result, tuple) else (result, None)
    return F.cross_entropy(logits, torch.tensor([0, 6])), auxiliary


def _assert_task_gradient_stops_at_exit(task, neuron):
    nucleus = [p for p in neuron.nucleus.parameters() if p.requires_grad]
    internal = [
        p
        for module in (neuron.terminal, neuron.feedback, neuron.readiness)
        if module is not None
        for p in module.parameters()
        if p.requires_grad
    ]
    gradients = torch.autograd.grad(
        task, nucleus + internal, retain_graph=True, allow_unused=True
    )
    assert any(g is not None and g.count_nonzero() for g in gradients[: len(nucleus)])
    assert all(g is None for g in gradients[len(nucleus) :])


learned_packages = pytest.mark.parametrize(
    "package",
    [p for p in discover_model_packages() if p.identity.model_type != "gpt"],
    ids=lambda package: package.catalog_key,
)


@learned_packages
@pytest.mark.training
def test_per_visit_learning_reaches_every_cluster_backbone(package):
    torch.manual_seed(512)
    model = _cluster_model(package, NeuronFeedbackOptions.ALL, update="PER_VISIT")
    (cluster,) = (m for m in model.modules() if isinstance(m, NeuronCluster))
    (neuron,) = cluster.cluster.values()
    _prefer_revisit(neuron.terminal)
    outer = tuple(LocalLearningBatch.outer_parameters(model))
    optimizer = torch.optim.SGD(outer, lr=1e-3)
    updates = neuron.updates
    assert updates.optimizer is None
    with LocalLearningBatch.capture() as feedback:
        task, auxiliary = _losses(model, package.identity.model_type)
        sender = feedback.loss()
    assert updates.visits == updates.local_steps == 2
    assert updates.supervised_steps == 0
    assert all(p.grad is None for p in model.parameters())
    private = set(updates.optimizer.param_groups[0]["params"])
    assert private == set(model.parameters()) - set(outer)
    assert private == set(neuron.nucleus.parameters()) | set(
        neuron.feedback.parameters()
    )
    assert sender.requires_grad and torch.isfinite(sender)
    objective = task + sender
    if auxiliary is not None:
        objective = objective + auxiliary
    assert torch.isfinite(objective)
    objective.backward()
    assert any(p.grad is not None for p in neuron.nucleus.parameters())
    assert all(p.grad is None for p in neuron.feedback.parameters())
    assert feedback.supervise() == updates.supervised_steps == 1
    assert all(p.grad is None for p in private)
    assert any(p.grad is not None for p in neuron.terminal.parameters())
    optimizer.step()
    assert all(torch.isfinite(p).all() for p in model.parameters())


@learned_packages
def test_omitted_and_disabled_feedback_keep_the_original_cluster(package):
    results = []
    for option in (None, NeuronFeedbackOptions.DISABLED):
        torch.manual_seed(512)
        model = _cluster_model(package, option)
        (cluster,) = (m for m in model.modules() if isinstance(m, NeuronCluster))
        assert cluster.cfg.learning_config is None
        assert not hasattr(cluster, "learning_identity")
        for neuron in cluster.cluster.values():
            assert neuron.feedback is neuron.readiness is None
        task, auxiliary = _losses(model, package.identity.model_type)
        loss = task if auxiliary is None else task + auxiliary
        loss.backward()
        results.append(
            (
                loss.detach(),
                model.state_dict(),
                torch.get_rng_state(),
                {name: p.grad for name, p in model.named_parameters()},
            )
        )
    torch.testing.assert_close(*results, atol=0, rtol=0)


@learned_packages
@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize(
    "option",
    [
        option
        for option in NeuronFeedbackOptions
        if option is not NeuronFeedbackOptions.DISABLED
    ],
)
def test_native_task_and_local_feedback_reach_every_cluster_backbone(
    package, option, shared
):
    torch.manual_seed(512)
    model = _cluster_model(package, option, shared)
    (cluster,) = (m for m in model.modules() if isinstance(m, NeuronCluster))
    (neuron,) = cluster.cluster.values()
    _prefer_revisit(neuron.terminal)
    task, auxiliary = _losses(model, package.identity.model_type)
    assert neuron.batch_counter.item() == 2
    assert auxiliary.requires_grad and auxiliary.ndim == 0
    assert torch.isfinite(task + auxiliary)
    _assert_task_gradient_stops_at_exit(task, neuron)
    assert all(p.grad is None for p in model.parameters())
    (task + auxiliary).backward()
    projections = neuron.feedback.projections
    assert neuron.feedback.cfg.feedback_option is option
    assert (projections.trunk is not None) == shared
    assert (projections.reconstruction is not None) == option.uses_reconstruction
    assert (projections.memory is not None) == option.uses_memory
    assert (projections.synthetic is not None) == option.uses_synthetic
    assert (neuron.readiness is not None) == (option is NeuronFeedbackOptions.ALL)
    for role in (
        projections.trunk,
        projections.reconstruction,
        projections.memory,
        projections.synthetic,
        neuron.nucleus,
        neuron.terminal,
        neuron.readiness,
    ):
        if role is None:
            continue
        gradients = [p.grad for p in role.parameters() if p.grad is not None]
        assert all(g.isfinite().all() for g in gradients), role
        assert any(g.count_nonzero() for g in gradients), role
