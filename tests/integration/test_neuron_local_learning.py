from types import SimpleNamespace

import pytest
import torch

from emperor.experiments import ExperimentTask
from emperor.neuron import NeuronClusterOptimizerSyncCallback, NeuronFeedbackOptions
from models.catalog import model_package


def local_experiment(*, feedback_option="ALL", **overrides):
    package = model_package("vit/expert_linear_adaptive")
    readiness = {}
    if feedback_option == "ALL":
        readiness = {
            "local_learning_readiness_flag": True,
            "local_learning_readiness_min_rounds": 2,
        }
    options = package.runtime_defaults_spec.parse_overrides(
        {
            "cluster_flag": True,
            "cluster_routing_mode": "LEARNED",
            "cluster_terminal_top_k": 2,
            "cluster_initial_x_axis_total_neurons": 1,
            "cluster_x_axis_total_neurons": 2,
            "cluster_max_steps": 1,
            "hidden_dim": 8,
            "stack_num_layers": 1,
            "image_patch_size": 16,
            "feedback_option": feedback_option,
            **readiness,
            **overrides,
        }
    )
    config = package.build_configuration(
        experiment_task=ExperimentTask.IMAGE_CLASSIFICATION_RECONSTRUCTION,
        config_overrides=options,
    )
    return package.build_model(config)


def batch():
    return torch.randn(2, 3, 32, 32), torch.tensor([0, 6]), torch.tensor([1, -1])


def test_checkpoint_rejects_same_shape_different_learning_rule():
    original = local_experiment()
    changed = local_experiment(local_learning_synthetic_return_weight=0.25)
    checkpoint = {}
    original.on_save_checkpoint(checkpoint)
    with pytest.raises(ValueError, match="Checkpoint"):
        changed.on_load_checkpoint(checkpoint)
    with pytest.raises(RuntimeError, match="local learning"):
        changed.load_state_dict(original.state_dict(), strict=True)


def test_single_role_checkpoint_cannot_change_feedback():
    original = local_experiment(feedback_option="MEMORY")
    changed = local_experiment(feedback_option="SYNTHETIC")
    checkpoint = {}
    original.on_save_checkpoint(checkpoint)
    with pytest.raises(ValueError, match="Checkpoint"):
        changed.on_load_checkpoint(checkpoint)


def force_terminal(monkeypatch, sender, target):
    index = sender.terminal.neuron_connections.tolist().index(list(target))

    def fixed(summary):
        weights = summary.new_ones((len(summary), 1))
        choices = torch.full_like(weights, index, dtype=torch.long)
        return weights, choices, None, weights.new_zeros(())

    monkeypatch.setattr(
        sender.terminal.sampler, "sample_probabilities_and_indices", fixed
    )


@pytest.mark.training
def test_memory_waits_for_a_revisit_without_skipping_the_task_step(monkeypatch):
    torch.manual_seed(52)
    task = local_experiment(feedback_option="MEMORY")
    (site,) = task.network.encoder.transformer.cluster.values()
    optimizer = task.configure_optimizers()
    feedback = list(site.feedback.parameters())
    assert all(
        any(p is q for group in optimizer.param_groups for q in group["params"])
        for p in feedback
    )
    initial = [p.detach().clone() for p in feedback]
    samples = batch()
    force_terminal(monkeypatch, site, (1, 1, 0))
    with site.feedback.register_forward_pre_hook(
        lambda *_: pytest.fail("No memory comparison on entry")
    ):
        task.training_step(samples, 0).backward()
    assert task.local_feedback_metrics == {"memory_elements": 0}
    for module in (site.feedback, task.network.encoder.patch):
        assert all(p.grad is None for p in module.parameters())
    for module in (site.nucleus, task.network.classifier, task.network.decoder):
        assert any(
            p.grad is not None and p.grad.count_nonzero() for p in module.parameters()
        )
    optimizer.step()
    assert all(p not in optimizer.state for p in feedback)
    torch.testing.assert_close(feedback, initial, rtol=0, atol=0)

    force_terminal(monkeypatch, site, (1, 1, 1))
    optimizer.zero_grad(set_to_none=True)
    task.training_step(samples, 1).backward()
    assert task.local_feedback_metrics["memory_elements"] == 2 * 5 * 8
    assert task.local_feedback_metrics["memory_loss"] > 0
    assert all(p.grad is None for p in task.network.encoder.patch.parameters())
    optimizer.step()
    assert any(
        not torch.equal(p, old) for p, old in zip(feedback, initial, strict=True)
    )


@pytest.mark.training
def test_revisited_neuron_trains_all_roles_in_a_single_joint_step(monkeypatch):
    torch.manual_seed(52)
    task = local_experiment()
    cluster = task.network.encoder.transformer
    (site,) = cluster.cluster.values()
    force_terminal(monkeypatch, site, (1, 1, 1))
    optimizer = task.configure_optimizers()
    stats = []
    handle = task.network.encoder.register_forward_hook(lambda *args: stats.append(1))
    loss = task.training_step(batch(), 0)
    handle.remove()
    assert stats == [1]
    assert torch.isfinite(loss)
    assert all(p.grad is None for p in task.parameters())
    assert all(
        not value.requires_grad for value in task.local_feedback_metrics.values()
    )
    assert task.local_feedback_metrics["memory_elements"] > 0
    assert task.local_feedback_metrics["input_gradient_norm"] > 0
    assert task.local_feedback_metrics["synthetic_norm"] > 0
    assert task.local_feedback_metrics["readiness_loss"] > 0
    loss.backward()
    heads = site.feedback.projections
    for component in (
        heads.trunk,
        heads.reconstruction,
        heads.memory,
        heads.synthetic,
        site.nucleus,
        site.readiness,
        task.network.encoder.patch,
        task.network.decoder,
        task.network.classifier,
    ):
        assert any(
            p.grad is not None and p.grad.abs().sum() > 0
            for p in component.parameters()
        )
    optimizer.step()
    assert all(state["step"] == 1 for state in optimizer.state.values())


def advance(task, optimizer, callback, samples):
    optimizer.zero_grad(set_to_none=True)
    objective = task.training_step(samples, 0)
    callback.sync_optimizers(SimpleNamespace(optimizers=[optimizer]), task)
    objective.backward()
    optimizer.step()
    return objective.detach()


@pytest.mark.training
def test_child_feedback_optimizer_membership_warmup_resume_and_pruning(
    monkeypatch, tmp_path
):
    torch.manual_seed(126)
    growth = dict(
        cluster_growth_threshold=1,
        cluster_growth_warmup_steps=2,
        cluster_pruning_threshold=1,
    )
    task = local_experiment(**growth)
    cluster = task.network.encoder.transformer
    parent = cluster.cluster["neuron_1_1_1"]
    force_terminal(monkeypatch, parent, (2, 1, 1))
    optimizer = task.configure_optimizers()
    callback = NeuronClusterOptimizerSyncCallback()
    samples = batch()
    advance(task, optimizer, callback, samples)
    child = cluster.cluster["neuron_2_1_1"]
    assert child.warmup_remaining_steps == 2
    assert child.feedback.projections.trunk is not parent.feedback.projections.trunk
    assert not set(child.parameters()).intersection(parent.parameters())
    initial = next(child.feedback.projections.trunk.parameters()).detach().clone()

    advance(task, optimizer, callback, samples)
    assert child.warmup_remaining_steps == 1
    assert not torch.equal(initial, next(child.feedback.projections.trunk.parameters()))
    owned = [p for group in optimizer.param_groups for p in group["params"]]
    assert len(set(owned)) == len(owned)
    assert set(owned) == set(task.parameters())

    checkpoint = {
        "state_dict": task.state_dict(),
        "optimizer_states": [optimizer.state_dict()],
    }
    task.on_save_checkpoint(checkpoint)
    callback.on_save_checkpoint(
        SimpleNamespace(optimizers=[optimizer]), task, checkpoint
    )
    path = tmp_path / "newborn.pt"
    torch.save(checkpoint, path)
    saved = torch.load(path, weights_only=True)
    restored = local_experiment(**growth)
    restored.on_load_checkpoint(saved)
    restored.load_state_dict(saved["state_dict"], strict=True)
    resumed = restored.configure_optimizers()
    trainer = SimpleNamespace(optimizers=[resumed], lr_scheduler_configs=[])
    replay = NeuronClusterOptimizerSyncCallback()
    replay.on_load_checkpoint(trainer, restored, saved)
    replay.on_fit_start(trainer, restored)
    resumed.load_state_dict(saved["optimizer_states"][0])
    replay.on_train_start(trainer, restored)
    restored_cluster = restored.network.encoder.transformer
    force_terminal(monkeypatch, restored_cluster.cluster["neuron_1_1_1"], (2, 1, 1))
    torch.manual_seed(211)
    expected = advance(task, optimizer, callback, samples)
    torch.manual_seed(211)
    actual = advance(restored, resumed, replay, samples)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(restored.state_dict(), task.state_dict(), rtol=0, atol=0)
    assert child.warmup_remaining_steps == 0

    force_terminal(monkeypatch, parent, (1, 1, 0))
    advance(task, optimizer, callback, samples)
    assert "neuron_2_1_1" not in cluster.cluster
    assert set(optimizer.state).isdisjoint(child.parameters())
    assert {p for group in optimizer.param_groups for p in group["params"]} == set(
        task.parameters()
    )


def test_memory_without_revisit_or_trainable_task_skips_the_step():
    task = local_experiment(
        feedback_option="MEMORY",
        local_learning_fixed_rounds=1,
        expert_option="SoftMixtureOfExpertsConfig",
        attention_option="SoftMixtureAttentionConfig",
    )
    task.network.decoder.requires_grad_(False)
    samples = (torch.randn(2, 3, 32, 32), torch.full((2,), 6), torch.full((2,), -1))
    assert task.training_step(samples, 0) is None
    assert task.local_feedback_metrics == {"memory_elements": 0}
    assert all(p.grad is None for p in task.parameters())


def test_unlabeled_batch_keeps_classifier_out_of_local_optimizer_updates():
    task = local_experiment()
    samples = (torch.randn(2, 3, 32, 32), torch.full((2,), 6), torch.full((2,), -1))
    task.training_step(samples, 0).backward()
    assert all(p.grad is None for p in task.network.classifier.parameters())
    assert any(p.grad is not None for p in task.network.decoder.parameters())
    assert task.local_feedback_metrics["input_gradient_norm"] > 0
    with pytest.raises(ValueError, match="nonempty"):
        task.training_step(tuple(value[:0] for value in samples), 1)
    assert not task.local_feedback_metrics


def test_local_resume_rejects_nonlocal_penalties_and_unsupported_precision():
    from dataclasses import replace

    task = local_experiment()
    config = task.network.encoder.transformer.cfg
    terminal = config.neuron_config.terminal_config
    invalid = replace(terminal.sampler_config, switch_loss_weight=0.25)
    neuron = replace(
        config.neuron_config, terminal_config=replace(terminal, sampler_config=invalid)
    )
    with pytest.raises(ValueError, match="sampler"):
        replace(config, neuron_config=neuron).build()
    with (
        pytest.raises(ValueError, match="FP32"),
        torch.autocast("cpu", dtype=torch.bfloat16),
    ):
        task.training_step(batch(), 0)


@pytest.mark.training
def test_lightning_runs_one_automatic_step_per_batch_with_dynamic_membership(tmp_path):
    from lightning import Trainer
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(142)
    task = local_experiment(cluster_growth_threshold=1, cluster_growth_warmup_steps=2)
    trainer = Trainer(
        default_root_dir=tmp_path,
        accelerator="cpu",
        devices=1,
        precision="32-true",
        max_epochs=1,
        limit_val_batches=0,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        gradient_clip_val=1.0,
        callbacks=[NeuronClusterOptimizerSyncCallback()],
    )
    loader = DataLoader(TensorDataset(*batch()), batch_size=1)
    trainer.fit(task, train_dataloaders=loader)
    assert trainer.global_step == 2
    assert len(task.network.encoder.transformer.cluster) == 2
    (optimizer,) = trainer.optimizers
    assert {p for group in optimizer.param_groups for p in group["params"]} == set(
        task.parameters()
    )
    assert max(state["step"].item() for state in optimizer.state.values()) == 2
    for p in task.network.classifier.parameters():
        if p in optimizer.state:
            assert optimizer.state[p]["step"].item() == 1


def test_failed_feedback_scope_cannot_contaminate_the_next_image(monkeypatch):
    from emperor.neuron import LocalLearningBatch

    task = local_experiment()
    (site,) = task.network.encoder.transformer.cluster.values()
    force_terminal(monkeypatch, site, (1, 1, 1))
    inputs = batch()
    with pytest.raises(RuntimeError, match="abort"):
        with LocalLearningBatch.capture() as recording:
            task(*inputs[:1])
            raise RuntimeError("abort")
    with pytest.raises(RuntimeError, match="Expected local feedback"):
        recording.loss()
    with pytest.raises(RuntimeError, match="single cluster pass"):
        with LocalLearningBatch.capture():
            task(inputs[0])
            task(inputs[0])
    task.training_step(inputs, 0).backward()
    assert task.local_feedback_metrics["memory_elements"] == 2 * 5 * 8
    task.eval()
    with torch.inference_mode():
        with site.feedback.register_forward_pre_hook(
            lambda *args: pytest.fail("evaluation invoked feedback")
        ):
            assert task(inputs[0])[0].shape[0] == 2


def training_inputs(key):
    if key == "bert/linear":
        ids = torch.tensor([[2, 5, 6, 3], [2, 4, 7, 3]])
        return (
            ids,
            ids,
            torch.ones_like(ids),
            torch.zeros_like(ids),
            torch.tensor([0, 1]),
        )
    if key == "transformer/linear":
        return torch.tensor([[2, 6, 9, 3], [2, 4, 7, 3]]), torch.tensor(
            [[2, 3, 5, 3], [2, 4, 5, 3]]
        )
    return torch.rand(2, 1, 28, 28), torch.tensor([0, 1])


@pytest.mark.training
@pytest.mark.parametrize(
    "key",
    [
        "linears/linear",
        "experts/linear",
        "parametric/parametric_vector",
        "vit/linear",
        "mlp_mixer/linear",
        "bert/linear",
        "transformer/linear",
    ],
)
@pytest.mark.parametrize("per_visit", [False, True])
def test_local_task_coordinator_serves_each_learned_family(key, monkeypatch, per_visit):
    from emperor.neuron import NeuronCluster
    from model_runtime.inspection.preflight import preflight_inspection_configuration

    torch.manual_seed(351)
    package = model_package(key)
    spec = package.runtime_defaults_spec
    settings = dict(cluster_flag=True, cluster_max_steps=1, batch_size=2)
    if "CLUSTER_ROUTING_MODE" in spec.supported_keys:
        settings["cluster_routing_mode"] = "LEARNED"
    if key == "transformer/linear":
        settings.update(
            model_dim=8,
            vocab_size=32,
            source_sequence_length=4,
            target_sequence_length=4,
            encoder_num_layers=1,
            decoder_num_layers=1,
            ff_stack_hidden_dim=8,
        )
    else:
        settings.update(hidden_dim=8, stack_num_layers=1)
    if key == "bert/linear":
        settings.update(sequence_length=4, input_dim=32, output_dim=32)
    if key in {"vit/linear", "mlp_mixer/linear"}:
        settings.update(image_patch_size=14)
    base = spec.parse_overrides(settings)
    enabled = {
        **base,
        "feedback_option": NeuronFeedbackOptions.ALL,
        "local_learning_readiness_flag": True,
        "local_learning_readiness_min_rounds": 2,
    }
    if per_visit:
        enabled.update(spec.parse_overrides({"update_option": "PER_VISIT"}))
    cfg = package.build_configuration(config_overrides=enabled)
    model = package.build_model(cfg).train()
    (cluster,) = [m for m in model.modules() if isinstance(m, NeuronCluster)]
    (site,) = cluster.cluster.values()
    force_terminal(monkeypatch, site, (1, 1, 1))
    monkeypatch.setattr(model, "log_dict", lambda *args, **kwargs: None)
    monkeypatch.setattr(model, "log", lambda *args, **kwargs: None)
    configured = model.configure_optimizers()
    optimizer = configured["optimizer"] if isinstance(configured, dict) else configured
    private = set(site.nucleus.parameters()) | set(site.feedback.parameters())
    initial_private = {p: p.detach().clone() for p in private}
    loss = model.training_step(training_inputs(key), 0)
    assert model.local_feedback_metrics["memory_elements"] > 0
    assert torch.isfinite(loss)
    assert all(p.grad is None for p in model.parameters())
    loss.backward()
    modules = (
        site.feedback.projections.trunk,
        site.feedback.projections.reconstruction,
        site.feedback.projections.memory,
        site.feedback.projections.synthetic,
        site.nucleus,
        site.readiness,
    )
    if per_visit:
        outer = {p for group in optimizer.param_groups for p in group["params"]}
        assert outer.isdisjoint(private)
        assert site.updates.local_steps == site.updates.visits == 2
        for module in modules[:-1]:
            assert any(
                not torch.equal(p, initial_private[p]) for p in module.parameters()
            )
        assert all(p.grad is None for p in site.feedback.parameters())
        assert any(p.grad is not None for p in site.nucleus.parameters())
        model.on_after_backward()
        assert site.updates.supervised_steps == 1
        assert all(p.grad is None for p in private)
        modules = (site.readiness,)
    initial = {p: p.detach().clone() for module in modules for p in module.parameters()}
    optimizer.step()
    for module in modules:
        assert any(
            p.grad is not None and not torch.equal(p, initial[p])
            for p in module.parameters()
        )
    estimates = [
        preflight_inspection_configuration(
            package,
            values,
            package.default_preset,
            effective_configuration=package.build_configuration(
                config_overrides=values
            ),
        )
        for values in (base, enabled)
    ]
    assert estimates[1] > estimates[0]
    model._trainer = SimpleNamespace(
        world_size=1, precision="32-true", accumulate_grad_batches=2
    )
    with pytest.raises(ValueError, match="one batch"):
        model.on_train_start()


def wrapped_image_task(kind, monkeypatch, **options):
    from emperor.datasets.image.classification import (
        Cifar10,
        JointImageBatch,
        JointImageClassification,
        MixedImageClassification,
    )
    from emperor.neuron import NeuronCluster

    torch.manual_seed(44)
    package = model_package("vit/linear")
    overrides = package.runtime_defaults_spec.parse_overrides(
        {
            "cluster_flag": True,
            "cluster_routing_mode": "LEARNED",
            "cluster_max_steps": 1,
            "hidden_dim": 8,
            "image_patch_size": 16,
            "stack_num_layers": 1,
            "feedback_option": "ALL",
            **options,
        }
    )
    images = torch.randn(2, 3, 32, 32)
    labels = torch.tensor([0, 1])
    if kind == "masked":
        config = package.build_configuration(
            dataset=Cifar10,
            experiment_task=ExperimentTask.MASKED_IMAGE_PRETRAINING,
            config_overrides=overrides,
        )
        samples = images
    elif kind == "joint":
        config = package.build_configuration(
            dataset=JointImageClassification, config_overrides=overrides
        )
        samples = JointImageBatch(images, labels, "mnist")
    else:
        config = package.build_configuration(
            dataset=MixedImageClassification, config_overrides=overrides
        )
        samples = (images, labels, labels)
    model = package.build_model(config).train()
    (cluster,) = [m for m in model.modules() if isinstance(m, NeuronCluster)]
    (receiver,) = cluster.cluster.values()
    force_terminal(monkeypatch, receiver, (1, 1, 1))
    monkeypatch.setattr(model, "log_dict", lambda *args, **kwargs: None)
    if kind == "masked":
        rgb, _ = model.reconstruct(
            images, model.spatial_mask(images, deterministic=True)
        )
        rgb.sum().backward()
        assert all(p.grad is None for p in receiver.parameters())
        assert any(p.grad is not None for p in model.decoder.parameters())
        model.zero_grad(set_to_none=True)
    return model, samples, receiver


@pytest.mark.parametrize("kind", ["masked", "mixed", "joint"])
def test_wrapped_image_tasks_collect_one_cluster_pass(kind, monkeypatch):
    model, samples, receiver = wrapped_image_task(kind, monkeypatch)
    total = model.training_step(samples, 0)
    assert total.isfinite()
    total.backward()
    assert model.local_feedback_metrics["memory_elements"] == 2 * 5 * 8
    for role in (
        receiver.nucleus,
        receiver.feedback.projections.memory,
        receiver.feedback.projections.synthetic,
    ):
        assert any(
            p.grad is not None and p.grad.abs().sum() > 0 for p in role.parameters()
        )


@pytest.mark.training
@pytest.mark.parametrize("kind", ["masked", "mixed", "joint"])
def test_wrapped_tasks_keep_per_visit_parameters_out_of_outer_step(kind, monkeypatch):
    model, samples, receiver = wrapped_image_task(
        kind, monkeypatch, update_option="PER_VISIT"
    )
    optimizer = model.configure_optimizers()
    outer = {p for group in optimizer.param_groups for p in group["params"]}
    private = set(receiver.nucleus.parameters()) | set(receiver.feedback.parameters())
    assert outer.isdisjoint(private)
    loss = model.training_step(samples, 0)
    assert receiver.updates.local_steps == receiver.updates.visits == 2
    assert model.local_feedback_metrics["memory_elements"] == 2 * 5 * 8
    loss.backward()
    model.on_after_backward()
    assert receiver.updates.supervised_steps == int(kind != "masked")
    assert all(p.grad is None for p in private)
    latest = {p: p.detach().clone() for p in private}
    assert any(p.grad is not None for p in outer)
    optimizer.step()
    for parameter, value in latest.items():
        torch.testing.assert_close(parameter, value, rtol=0, atol=0)


@pytest.mark.training
def test_unlabeled_exit_never_gets_a_delayed_adamw_step():
    from unit.test_neuron_local_routing import _PerSampleEntry

    torch.manual_seed(9)
    task = local_experiment(
        update_option="PER_VISIT",
        cluster_initial_x_axis_total_neurons=2,
        cluster_terminal_top_k=1,
        feedback_option="RECONSTRUCTION",
        local_learning_fixed_rounds=1,
        local_learning_optimizer_option="ADAMW",
        local_learning_weight_decay=0.1,
    )
    cluster = task.network.encoder.transformer
    cluster.entry_sampler = _PerSampleEntry([0], [1.0])
    labeled, unlabeled = cluster.cluster.values()
    objective = task.training_step(batch(), 0)
    assert labeled.updates.local_steps == unlabeled.updates.local_steps == 1
    current = [p.detach().clone() for p in unlabeled.nucleus.parameters()]
    objective.backward()
    assert all(p.grad is None for p in unlabeled.nucleus.parameters())
    assert any(p.grad is not None for p in task.network.decoder.parameters())
    task.on_after_backward()
    assert labeled.updates.supervised_steps == 1
    assert unlabeled.updates.supervised_steps == 0
    torch.testing.assert_close(
        list(unlabeled.nucleus.parameters()), current, rtol=0, atol=0
    )
