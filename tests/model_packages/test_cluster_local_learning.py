import pytest
import torch
import torch.nn.functional as F

from emperor.neuron import NeuronCluster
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


def _local_model(package):
    spec = package.runtime_defaults_spec
    settings = {
        **_small_backbone(package.identity.model_type),
        "batch_size": 2,
        "cluster_flag": True,
        "cluster_max_steps": 1,
        "local_learning_flag": True,
        "local_learning_memory_flag": True,
        "local_learning_synthetic_flag": True,
        "local_learning_readiness_flag": True,
        "local_learning_readiness_min_rounds": 2,
    }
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
    logits, auxiliary = model(torch.randn(2, 1, 28, 28))
    return F.cross_entropy(logits, torch.tensor([0, 6])), auxiliary


def _assert_task_gradient_stops_at_exit(task, neuron):
    nucleus = [p for p in neuron.nucleus.parameters() if p.requires_grad]
    internal = [
        p
        for module in (neuron.terminal, neuron.feedback, neuron.readiness)
        for p in module.parameters()
        if p.requires_grad
    ]
    gradients = torch.autograd.grad(
        task, nucleus + internal, retain_graph=True, allow_unused=True
    )
    assert any(g is not None and g.count_nonzero() for g in gradients[: len(nucleus)])
    assert all(g is None for g in gradients[len(nucleus) :])


@pytest.mark.parametrize(
    "package",
    [p for p in discover_model_packages() if p.identity.model_type != "gpt"],
    ids=lambda package: package.catalog_key,
)
def test_native_task_and_local_feedback_reach_every_cluster_backbone(package):
    torch.manual_seed(512)
    model = _local_model(package)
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
    for role in (
        projections.trunk,
        projections.reconstruction,
        projections.memory,
        projections.synthetic,
        neuron.nucleus,
        neuron.terminal,
        neuron.readiness,
    ):
        gradients = [p.grad for p in role.parameters() if p.grad is not None]
        assert all(g.isfinite().all() for g in gradients), role
        assert any(g.count_nonzero() for g in gradients), role
