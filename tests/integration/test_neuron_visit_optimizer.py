import math
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from lightning import Callback

from emperor.neuron import (
    LocalLearningBatch,
    NeuronClusterOptimizerSyncCallback,
    NeuronOptimizerOptions,
    NeuronUpdateOptions,
    VisitOptimizerConfig,
)
from integration.test_neuron_local_learning import (
    batch,
    force_terminal,
    local_experiment,
)
from unit.test_neuron import ScriptedSampler
from unit.test_neuron_local_routing import _local_tensor_config


def task_and_site(monkeypatch, **options):
    task = local_experiment(update_option="PER_VISIT", **options)
    site = task.network.encoder.transformer.cluster["neuron_1_1_1"]
    force_terminal(monkeypatch, site, (1, 1, 1))
    return task, site


def advance(task, optimizer, callback, samples):
    optimizer.zero_grad(set_to_none=True)
    objective = task.training_step(samples, 0)
    callback.sync_optimizers(SimpleNamespace(optimizers=[optimizer]), task)
    objective.backward()
    task.on_after_backward()
    optimizer.step()
    return objective.detach()


@pytest.mark.training
def test_receiver_owns_only_private_parameters_and_steps_once_at_close(monkeypatch):
    task, site = task_and_site(monkeypatch)
    optimizer = task.configure_optimizers()
    private = set(site.nucleus.parameters()) | set(site.feedback.parameters())
    if site.sequence_compressor is not None:
        private.update(site.sequence_compressor.parameters())
    outer = {p for group in optimizer.param_groups for p in group["params"]}
    assert outer == set(task.parameters()) - private
    assert private.isdisjoint(outer)
    objective = task.training_step(batch(), 0)
    assert (site.updates.visits, site.updates.local_steps) == (2, 2)
    assert all(p.grad is None for p in task.parameters())
    objective.backward()
    assert any(p.grad is not None for p in site.nucleus.parameters())
    assert all(p.grad is None for p in site.feedback.parameters())
    task.on_after_backward()
    assert site.updates.supervised_steps == 1
    assert all(p.grad is None for p in private)
    assert any(p.grad is not None for p in task.network.classifier.parameters())
    optimizer.step()
    assert all(s["step"] == 1 for s in optimizer.state.values())


@pytest.mark.training
def test_failed_task_after_partial_updates_requires_checkpoint_restore(monkeypatch):
    task, site = task_and_site(monkeypatch)
    checkpoint = deepcopy(task.state_dict())
    with monkeypatch.context() as patch:
        patch.setattr(
            task.network.classifier,
            "forward",
            Mock(side_effect=RuntimeError("interrupted")),
        )
        with pytest.raises(RuntimeError, match="interrupted"):
            task.training_step(batch(), 0)
    assert site.updates.local_steps == 2
    with pytest.raises(RuntimeError, match="checkpoint"):
        task.training_step(batch(), 0)
    with pytest.raises(RuntimeError, match="checkpoint"):
        task.state_dict()
    name = next(
        key for key in checkpoint if ".nucleus." in key and checkpoint[key].ndim
    )
    missing = checkpoint.copy()
    missing.pop(name)
    for malformed in (missing, {**checkpoint, name: torch.empty((0,))}):
        with pytest.raises(RuntimeError, match="Missing key|size mismatch"):
            task.load_state_dict(malformed, strict=True)
        with pytest.raises(RuntimeError, match="checkpoint"):
            task.training_step(batch(), 0)
    task.load_state_dict(checkpoint, strict=True)
    task.training_step(batch(), 0).backward()
    task.on_after_backward()
    assert site.updates.local_steps == 2
    assert site.updates.supervised_steps == 1


@pytest.mark.training
def test_growth_warmup_and_pruning_keep_distinct_optimizer_state(monkeypatch, tmp_path):
    options = dict(
        update_option="PER_VISIT",
        cluster_growth_threshold=1,
        cluster_growth_warmup_steps=2,
        cluster_pruning_threshold=1,
        cluster_mitosis_initialization_flag=True,
        local_learning_optimizer_option="ADAMW",
        local_learning_weight_decay=0.1,
        local_learning_warmup_steps=2,
        local_learning_decay_rate=0.9,
        local_learning_gradient_clip_val=0.125,
    )
    torch.manual_seed(126)
    task = local_experiment(**options)
    cluster = task.network.encoder.transformer
    parent = cluster.cluster["neuron_1_1_1"]
    force_terminal(monkeypatch, parent, (2, 1, 1))
    optimizer = task.configure_optimizers()
    callback = NeuronClusterOptimizerSyncCallback()
    samples = batch()
    advance(task, optimizer, callback, samples)
    child = cluster.cluster["neuron_2_1_1"]
    assert child.updates.optimizer is None
    assert child.updates.visits == child.updates.local_steps == 0
    assert child.warmup_remaining_steps == 2
    advance(task, optimizer, callback, samples)
    assert child.warmup_remaining_steps == 1
    assert child.updates.local_steps == child.updates.supervised_steps == 1
    assert parent.updates.local_steps == 2 and parent.updates.supervised_steps == 1
    assert child.updates.optimizer.param_groups[0]["lr"] == 1e-4
    assert parent.updates.optimizer.param_groups[0]["lr"] == pytest.approx(9e-5)
    assert child.updates.optimizer is not parent.updates.optimizer
    params = [
        p
        for opt in (child.updates.optimizer, parent.updates.optimizer, optimizer)
        for group in opt.param_groups
        for p in group["params"]
    ]
    assert len(set(params)) == len(params)
    assert set(params) == set(task.parameters())

    checkpoint = {
        "state_dict": task.state_dict(),
        "optimizer_states": [optimizer.state_dict()],
    }
    task.on_save_checkpoint(checkpoint)
    callback.on_save_checkpoint(
        SimpleNamespace(optimizers=[optimizer]), task, checkpoint
    )
    path = tmp_path / "per-visit.pt"
    torch.save(checkpoint, path)
    saved = torch.load(path, weights_only=True)
    restored = local_experiment(**options)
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
    assert not any("neuron_2_1_1" in name for name in task.state_dict())
    assert set(optimizer.state).isdisjoint(child.parameters())


@pytest.mark.training
def test_private_optimizer_clip_preserves_extreme_gradient_direction(monkeypatch):
    from emperor.neuron import LocalLearningBatch

    _, neuron = task_and_site(
        monkeypatch,
        local_learning_optimizer_option="SGD",
        local_learning_gradient_clip_val=1.0,
    )
    parameter = next(p for p in neuron.nucleus.parameters() if p.numel() >= 2)
    before = parameter.detach().clone()
    with LocalLearningBatch.capture() as recording:
        loss = parameter.flatten()[:2] @ torch.tensor([3e30, -4e30])
        norm = neuron.updates.visit(neuron, loss)
    recording.supervise()
    assert norm.item() == pytest.approx(5e30)
    expected = before.clone()
    expected.flatten()[:2] -= torch.tensor([0.6, -0.8]) * neuron.updates.cfg.rate(1)
    torch.testing.assert_close(parameter, expected, rtol=0, atol=1e-7)
    assert parameter.grad is None


@pytest.mark.training
def test_lightning_global_clip_is_separate_and_rgb_does_not_supervise(
    monkeypatch, tmp_path
):
    from lightning import Trainer
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(923)
    task, neuron = task_and_site(
        monkeypatch,
        local_learning_gradient_clip_val=0.25,
        local_learning_warmup_steps=2,
        local_learning_decay_rate=0.5,
    )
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
        gradient_clip_val=0.01,
        callbacks=[NeuronClusterOptimizerSyncCallback()],
    )
    loader = DataLoader(TensorDataset(*batch()), batch_size=1)
    clip = Mock(wraps=torch.nn.utils.clip_grad_norm_)
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", clip)
    trainer.fit(task, train_dataloaders=loader)
    assert trainer.global_step == 2
    assert (neuron.updates.visits, neuron.updates.local_steps) == (4, 4)
    assert neuron.updates.supervised_steps == 1
    assert task.local_feedback_metrics["supervised_steps"] == 0
    assert neuron.updates.optimizer.param_groups[0]["lr"] == pytest.approx(1e-4 / 8)
    assert [call.args[1] for call in clip.call_args_list] == [
        0.25,
        0.25,
        0.25,
        0.01,
        0.25,
        0.25,
        0.01,
    ]
    (outer,) = trainer.optimizers
    assert max(state["step"].item() for state in outer.state.values()) == 2
    assert all(p.grad is None for p in neuron.nucleus.parameters())


@pytest.mark.training
def test_memory_first_visit_is_unsupervised_and_skips_decay(monkeypatch):
    task, neuron = task_and_site(
        monkeypatch,
        feedback_option="MEMORY",
        local_learning_optimizer_option="ADAMW",
        local_learning_weight_decay=0.5,
        local_learning_fixed_rounds=1,
        expert_option="SoftMixtureOfExpertsConfig",
        attention_option="SoftMixtureAttentionConfig",
    )
    task.network.decoder.requires_grad_(False)
    samples = (torch.randn(2, 3, 32, 32), torch.full((2,), 6), torch.full((2,), -1))
    initial = [p.detach().clone() for p in neuron.parameters()]
    for index in range(2):
        assert task.training_step(samples, index) is None
        assert neuron.updates.visits == index + 1
        assert neuron.updates.local_steps == neuron.updates.supervised_steps == 0
        assert neuron.updates.optimizer is None
        assert task.local_feedback_metrics["skipped_updates"] == 1
        torch.testing.assert_close(list(neuron.parameters()), initial, rtol=0, atol=0)


@pytest.mark.training
@pytest.mark.parametrize("algorithm", ["ADAM", "ADAMW"])
def test_loaded_visit_moments_are_owned_before_first_bind(monkeypatch, algorithm):
    from emperor.neuron import LocalLearningBatch

    _, neuron = task_and_site(monkeypatch, local_learning_optimizer_option=algorithm)
    parameter = next(neuron.nucleus.parameters())
    with LocalLearningBatch.capture() as recording:
        neuron.updates.visit(neuron, parameter.sum())
    recording.supervise()
    expected = deepcopy(neuron.updates.optimizer.state[parameter])
    state = deepcopy(neuron.state_dict())
    slots = {
        key: key.rpartition(".")[2]
        for key in state
        if key.startswith("updates.") and key != "updates.counts"
    }
    assert set(slots.values()) == {"step", "exp_avg", "exp_avg_sq"}
    for key in slots:
        state[key].requires_grad_()
    neuron.load_state_dict(state, strict=True)
    with torch.no_grad():
        for key in slots:
            state[key].fill_(77)

    pending = neuron.state_dict()
    for key, slot in slots.items():
        torch.testing.assert_close(pending[key], expected[slot], rtol=0, atol=0)
        assert not pending[key].requires_grad

    neuron.double()
    with LocalLearningBatch.capture() as recording:
        neuron.updates.visit(neuron, None)
    recording.supervise()
    bound = neuron.updates.optimizer.state[parameter]
    for slot, moment in expected.items():
        target = moment if slot == "step" else moment.double()
        torch.testing.assert_close(bound[slot], target, rtol=0, atol=0)
        assert not bound[slot].requires_grad


def _private_cluster(algorithm, sites=1, *, warmup_steps=4, **options):
    config = _local_tensor_config(initial_x_axis_total_neurons=sites)
    config.learning_config = replace(
        config.learning_config,
        update_option=NeuronUpdateOptions.PER_VISIT,
        optimizer_config=VisitOptimizerConfig(
            optimizer_option=NeuronOptimizerOptions[algorithm],
            warmup_steps=warmup_steps,
            **options,
        ),
    )
    return config.build()


def _private_site(algorithm):
    return _private_cluster(algorithm).cluster["neuron_1_1_1"]


def _visit(site, objective):
    with LocalLearningBatch.capture() as recording:
        site.updates.visit(site, objective)
    recording.supervise()


@pytest.mark.training
@pytest.mark.parametrize(
    ("warmup", "decay", "gradients", "change"),
    [(2, 1.0, [1e-308, 1e-308], 1.5), (0, 1e-200, [0.0, 0.0, 1e92], 1.0)],
)
def test_finite_visit_rate_updates_only_the_selected_weight(
    warmup, decay, gradients, change
):
    cluster = _private_cluster(
        "SGD", warmup_steps=warmup, learning_rate=1e308, decay_rate=decay
    ).double()
    site = cluster.cluster["neuron_1_1_1"]
    parameter = next(site.nucleus.parameters())
    expected = parameter.detach().clone()
    expected.flatten()[0] -= change
    for gradient in gradients:
        _visit(site, parameter.flatten()[0] * gradient)
    torch.testing.assert_close(parameter, expected, rtol=1e-15, atol=0)


def _pending_batch(cluster):
    with LocalLearningBatch.capture() as recording:
        output, auxiliary = cluster(torch.arange(8.0).reshape(2, 4))
        local = recording.loss()
    (output.sum() + auxiliary + local).backward()
    return recording


def test_private_visit_requires_a_batch_and_the_correct_supervising_neuron():
    site = _private_site("ADAM")
    other = _private_site("ADAM")
    with pytest.raises(RuntimeError, match="require a local training batch"):
        site.updates.visit(site, None)
    assert site.updates.visits == 0
    with LocalLearningBatch.capture() as recording:
        site.updates.visit(site, None)
    with pytest.raises(RuntimeError, match="another Neuron"):
        site.updates.supervise(other)
    with pytest.raises(RuntimeError, match="Unfinished Neuron update"):
        site.state_dict()
    assert recording.supervise() == 0
    assert site.updates.optimizer is other.updates.optimizer is None
    LocalLearningBatch.require_closed(site)


@pytest.mark.parametrize("trainable_feedback", [True, False])
def test_frozen_nucleus_loss_skips_the_private_step(trainable_feedback):
    site = _private_site("ADAMW")
    site.nucleus.requires_grad_(False)
    site.feedback.requires_grad_(trainable_feedback)
    inputs = torch.ones(3, 4, requires_grad=True)
    objective = site.nucleus(inputs).square().mean()
    with LocalLearningBatch.capture() as recording:
        assert site.updates.visit(site, objective) is None
    assert recording.supervise() == 0
    assert inputs.grad is None
    assert site.updates.optimizer is None
    assert site.state_dict()["updates.counts"].tolist() == [1, 0, 0, 0]


@pytest.mark.training
def test_second_private_pass_aborts_the_unresolved_batch():
    cluster = _private_cluster("ADAM")
    checkpoint = deepcopy(cluster.state_dict())
    with pytest.raises(RuntimeError, match="single cluster pass"):
        with LocalLearningBatch.capture() as failed:
            cluster(torch.ones(2, 4))
            cluster(torch.ones(2, 4))
    with pytest.raises(RuntimeError, match="Expected local feedback"):
        failed.loss()
    with pytest.raises(RuntimeError, match="Partial Neuron update"):
        cluster.state_dict()
    cluster.load_state_dict(checkpoint, strict=True)
    assert _pending_batch(cluster).supervise() == 1


@pytest.mark.training
def test_nonfinite_supervision_aborts_every_receiver_until_restore():
    sites = torch.nn.ModuleList([_private_site("ADAM"), _private_site("ADAMW")])
    checkpoint = deepcopy(sites.state_dict())
    with LocalLearningBatch.capture() as recording:
        for site in sites:
            site.updates.visit(site, site.nucleus.model.weight.sum())
    first, second = (site.nucleus.model.weight for site in sites)
    (first.sum() + second.sum() * torch.inf).backward()
    with pytest.raises(FloatingPointError, match="non-finite"):
        recording.supervise()

    # Receiver order is unspecified. A completed peer must be invalidated too.
    for site in sites:
        assert all(p.grad is None for p in site.parameters())
        with pytest.raises(RuntimeError, match="Partial Neuron update"):
            site.state_dict()
        with pytest.raises(RuntimeError, match="Partial Neuron update"):
            site.updates.supervise(site)
    sites.load_state_dict(checkpoint, strict=True)
    with LocalLearningBatch.capture() as retry:
        for site in sites:
            site.updates.visit(site, site.nucleus.model.weight.sum())
    (first.sum() + second.sum()).backward()
    assert retry.supervise() == 2
    for site in sites:
        assert site.state_dict()["updates.counts"].tolist() == [1, 1, 1, 1]


@pytest.mark.training
@pytest.mark.parametrize("reload", [False, True])
@pytest.mark.parametrize("action", ["supervise", "abort"])
def test_stale_batch_cannot_supervise_or_abort_a_later_visit(action, reload):
    cluster = _private_cluster("ADAM")
    (site,) = cluster.cluster.values()
    first = _pending_batch(cluster)
    assert first.supervise() == 1
    if reload:
        cluster.load_state_dict(deepcopy(cluster.state_dict()), strict=True)
    current = _pending_batch(cluster)
    weight = site.nucleus.model.weight
    gradient = weight.grad.clone()
    before = weight.detach().clone()
    if action == "supervise":
        assert first.supervise() == 0
    else:
        first.abort()
    assert site.updates.supervised_steps == 1
    torch.testing.assert_close(weight, before, rtol=0, atol=0)
    torch.testing.assert_close(weight.grad, gradient, rtol=0, atol=0)
    with pytest.raises(RuntimeError, match="Unfinished Neuron update"):
        cluster.state_dict()
    assert current.supervise() == 1
    assert current.supervise() == 0
    assert weight.grad is None
    assert site.updates.supervised_steps == 2
    LocalLearningBatch.require_closed(cluster)


@pytest.mark.training
@pytest.mark.parametrize("overlap", [False, True])
def test_stale_batch_abort_spares_receivers_skipped_by_the_next_route(overlap):
    cluster = _private_cluster("ADAM", sites=2)
    first, second = cluster.cluster.values()
    cluster.entry_sampler = (
        ScriptedSampler([1, 0], [0.75, 0.25])
        if overlap
        else ScriptedSampler([1], [1.0])
    )
    previous = _pending_batch(cluster)
    assert previous.supervise() == 1
    assert first.updates.visits == int(overlap)
    assert second.updates.supervised_steps == 1
    saved = deepcopy(second.updates.state_dict())

    cluster.entry_sampler = ScriptedSampler([0], [1.0])
    current = _pending_batch(cluster)
    previous.abort()
    assert current.supervise() == 1
    assert first.updates.supervised_steps == 1
    LocalLearningBatch.require_closed(cluster)
    torch.testing.assert_close(second.updates.state_dict(), saved, rtol=0, atol=0)


@pytest.mark.training
def test_supervised_batch_still_aborts_until_a_clean_restore():
    cluster = _private_cluster("ADAMW")
    checkpoint = deepcopy(cluster.state_dict())
    recording = _pending_batch(cluster)
    assert recording.supervise() == 1
    expected = deepcopy(cluster.state_dict())
    # The outer optimizer can still fail after supervised backward completes.
    other = _private_cluster("ADAMW")
    assert _pending_batch(other).supervise() == 1
    recording.abort()
    LocalLearningBatch.require_closed(other)
    with pytest.raises(RuntimeError, match="Partial Neuron update"):
        cluster.state_dict()
    cluster.load_state_dict(checkpoint, strict=True)
    LocalLearningBatch.require_closed(cluster)
    retry = _pending_batch(cluster)
    assert retry.supervise() == 1
    torch.testing.assert_close(cluster.state_dict(), expected, rtol=0, atol=0)


@pytest.mark.training
@pytest.mark.parametrize("supervised", [False, True])
def test_stale_batch_abort_cannot_poison_a_clean_restore(supervised):
    cluster = _private_cluster("ADAM")
    checkpoint = deepcopy(cluster.state_dict())
    recording = _pending_batch(cluster)
    if supervised:
        assert recording.supervise() == 1
    cluster.load_state_dict(checkpoint, strict=True)
    recording.abort()
    torch.testing.assert_close(cluster.state_dict(), checkpoint, rtol=0, atol=0)
    assert _pending_batch(cluster).supervise() == 1


@pytest.mark.training
def test_overlapping_capture_rejection_keeps_the_original_supervision_pending():
    cluster = _private_cluster("ADAMW")
    (site,) = cluster.cluster.values()
    original = _pending_batch(cluster)
    weight = site.nucleus.model.weight
    gradient = weight.grad.clone()
    with pytest.raises(RuntimeError, match="Unfinished Neuron update"):
        _pending_batch(cluster)
    assert site.updates.visits == site.updates.local_steps == 1
    torch.testing.assert_close(weight.grad, gradient, rtol=0, atol=0)
    assert original.supervise() == 1
    LocalLearningBatch.require_closed(cluster)


def _check_rejected_update_fields(site, checkpoint, changes):
    reason = (
        "update counters" if "updates.counts" in changes else "optimizer checkpoint"
    )
    with pytest.raises(RuntimeError, match=reason):
        site.load_state_dict({**checkpoint, **changes}, strict=True)
    with pytest.raises(RuntimeError, match="Partial Neuron update"):
        site.state_dict()
    site.load_state_dict(checkpoint, strict=True)
    torch.testing.assert_close(site.state_dict(), checkpoint, rtol=0, atol=0)


@pytest.mark.training
@pytest.mark.parametrize("algorithm", ["ADAM", "ADAMW"])
@pytest.mark.parametrize(
    ("slot", "corruption"),
    [
        ("exp_avg", float("nan")),
        ("exp_avg", float("inf")),
        ("exp_avg_sq", -1.0),
        ("exp_avg_sq", float("nan")),
        ("exp_avg_sq", float("inf")),
        ("exp_avg", "sparse"),
        ("exp_avg_sq", "sparse"),
    ],
)
def test_private_checkpoint_rejects_unusable_adam_slots(algorithm, slot, corruption):
    site = _private_site(algorithm)
    weight = site.nucleus.model.weight
    _visit(site, -weight.sum())
    checkpoint = deepcopy(site.state_dict())
    key = f"updates.nucleus.model.weight.{slot}"
    value = checkpoint[key]
    invalid = (
        value.to_sparse()
        if corruption == "sparse"
        else torch.full_like(value, corruption)
    )
    _check_rejected_update_fields(site, checkpoint, {key: invalid})
    _visit(site, weight.sum())
    assert weight.isfinite().all()
    assert site.updates.optimizer.state[weight]["step"] == 2


@pytest.mark.training
@pytest.mark.parametrize("field", ["counts", "step"])
@pytest.mark.parametrize("layout", ["sparse", "meta"])
def test_private_checkpoint_rejects_unreadable_metadata(field, layout):
    site = _private_site("ADAM")
    _visit(site, site.nucleus.model.weight.sum())
    checkpoint = deepcopy(site.state_dict())
    key = "updates.nucleus.model.weight.step" if field == "step" else f"updates.{field}"
    value = checkpoint[key]
    invalid = value.to_sparse() if layout == "sparse" else value.to("meta")
    _check_rejected_update_fields(site, checkpoint, {key: invalid})


@pytest.mark.training
def test_private_checkpoint_checks_update_shape_dtype_and_bounds():
    site = _private_site("ADAM")
    _visit(site, site.nucleus.model.weight.sum())
    checkpoint = deepcopy(site.state_dict())
    counts = "updates.counts"
    step = "updates.nucleus.model.weight.step"
    mean = "updates.nucleus.model.weight.exp_avg"
    variance = "updates.nucleus.model.weight.exp_avg_sq"
    for key, invalid in (
        (counts, checkpoint[counts].float()),
        (counts, checkpoint[counts].view(1, 4)),
        (step, torch.tensor(1)),
        (step, torch.tensor([1.0])),
        (step, torch.tensor(2.0)),
        (step, torch.tensor(float("nan"))),
        (mean, checkpoint[mean].long()),
        (variance, checkpoint[variance].double()),
        (variance, checkpoint[variance].flatten()),
    ):
        _check_rejected_update_fields(site, checkpoint, {key: invalid})


@pytest.mark.training
@pytest.mark.parametrize("kind", ["uninitialized", "unsupported"])
def test_private_checkpoint_rejects_unusable_moment_storage(kind):
    site = _private_site("ADAM")
    _visit(site, site.nucleus.model.weight.sum())
    checkpoint = deepcopy(site.state_dict())
    mean = "updates.nucleus.model.weight.exp_avg"
    variance = "updates.nucleus.model.weight.exp_avg_sq"
    if kind == "uninitialized":
        changes = {mean: torch.nn.UninitializedParameter()}
    else:
        dtype = getattr(torch, "float8_e4m3fn", torch.int8)
        changes = {key: checkpoint[key].to(dtype) for key in (mean, variance)}
    _check_rejected_update_fields(site, checkpoint, changes)


@pytest.mark.training
def test_private_checkpoint_preserves_empty_and_strided_adam_moments():
    site = _private_site("ADAM")
    site.nucleus.empty = torch.nn.Parameter(torch.empty(0, 4))
    weight = site.nucleus.model.weight
    _visit(site, weight.sum() + site.nucleus.empty.sum())
    checkpoint = deepcopy(site.state_dict())
    assert checkpoint["updates.nucleus.empty.exp_avg"].shape == (0, 4)
    for slot in ("exp_avg", "exp_avg_sq"):
        key = f"updates.nucleus.model.weight.{slot}"
        padded = torch.full((4, 8), torch.nan)
        padded[:, 1::2] = checkpoint[key]
        checkpoint[key] = padded[:, 1::2]
    site.load_state_dict(checkpoint, strict=True)
    torch.testing.assert_close(site.state_dict(), checkpoint, rtol=0, atol=0)
    _visit(site, weight.sum() + site.nucleus.empty.sum())
    state = site.updates.optimizer.state
    assert state[weight]["step"] == state[site.nucleus.empty]["step"] == 2
    assert weight.isfinite().all()


@pytest.mark.training
def test_negative_variance_rejected_before_it_can_round_to_zero():
    source = _private_site("ADAM").double()
    _visit(source, source.nucleus.model.weight.sum())
    checkpoint = deepcopy(source.state_dict())
    variance = checkpoint["updates.nucleus.model.weight.exp_avg_sq"]
    variance[0, 0] = -math.ulp(0.0)
    assert variance[0, 0] < 0 and variance.float()[0, 0] == 0
    target = _private_site("ADAM")
    with pytest.raises(RuntimeError, match="optimizer checkpoint"):
        target.load_state_dict(checkpoint, strict=True)
    with pytest.raises(RuntimeError, match="Partial Neuron update"):
        target.state_dict()


@pytest.mark.training
@pytest.mark.parametrize("slot", ["exp_avg", "exp_avg_sq"])
def test_private_moment_range_is_checked_at_bind_in_the_final_dtype(slot):
    site = _private_site("ADAMW").double()
    _visit(site, site.nucleus.model.weight.sum())
    checkpoint = deepcopy(site.state_dict())
    key = f"updates.nucleus.model.weight.{slot}"
    checkpoint[key][0, 0] = 2 * torch.finfo(torch.float32).max

    site.load_state_dict(checkpoint, strict=True)
    site.float()
    with pytest.raises(RuntimeError, match="optimizer checkpoint"):
        _visit(site, None)
    with pytest.raises(RuntimeError, match="Partial Neuron update"):
        site.state_dict()

    # Loading before conversion to FP64 must preserve the original finite slot.
    site.load_state_dict(checkpoint, strict=True)
    site.double()
    _visit(site, None)
    bound = site.updates.optimizer.state[site.nucleus.model.weight]
    torch.testing.assert_close(bound[slot], checkpoint[key], rtol=0, atol=0)


@pytest.mark.training
def test_incompatible_state_rejected_and_all_moments_follow_dtype(monkeypatch):
    from emperor.neuron import LocalLearningBatch

    task, neuron = task_and_site(monkeypatch)
    parameter = next(neuron.nucleus.parameters())
    with LocalLearningBatch.capture() as recording:
        neuron.updates.visit(neuron, parameter.square().sum())
    recording.supervise()
    state = deepcopy(task.state_dict())
    changed, _ = task_and_site(monkeypatch, local_learning_weight_decay=0.25)
    with pytest.raises(RuntimeError, match="local learning"):
        changed.load_state_dict(state, strict=True)
    key = next(name for name in state if ".updates." in name and name.endswith(".step"))
    with pytest.raises(RuntimeError, match="optimizer checkpoint"):
        task.load_state_dict({**state, key: torch.tensor(0.5)}, strict=True)
    with pytest.raises(RuntimeError, match="Partial Neuron update"):
        neuron.state_dict()
    task.load_state_dict(state, strict=True)
    with LocalLearningBatch.capture() as recording:
        neuron.updates.visit(neuron, parameter.square().sum())
    recording.supervise()
    neuron.double()
    with LocalLearningBatch.capture() as recording:
        neuron.updates.visit(neuron, parameter.square().sum())
    recording.supervise()
    moments = neuron.updates.optimizer.state[parameter]
    assert moments["step"].item() == 3
    assert moments["exp_avg"].dtype == moments["exp_avg_sq"].dtype == torch.double


def test_private_aliases_and_outer_overlap_are_rejected(monkeypatch):
    task, neuron = task_and_site(monkeypatch)
    tied = next(neuron.nucleus.parameters())
    neuron.nucleus.alias = tied
    outer = task.configure_optimizers()
    assert all(tied is not p for p in outer.param_groups[0]["params"])
    overlap = torch.optim.Adam(task.parameters())
    with pytest.raises(RuntimeError, match="outer optimizer"):
        NeuronClusterOptimizerSyncCallback().sync_optimizers(
            SimpleNamespace(optimizers=[overlap]), task
        )
    task.outer_alias = tied
    with pytest.raises(ValueError, match="outer role"):
        task.configure_optimizers()
    del task.outer_alias
    task.other_neuron = deepcopy(neuron)
    task.other_neuron.nucleus.alias = tied
    with pytest.raises(ValueError, match="two Neurons"):
        task.configure_optimizers()


class InterruptedOuterStep(Callback):
    def on_train_start(self, trainer, pl_module):
        (optimizer,) = trainer.optimizers
        self.handle = optimizer.register_step_post_hook(self.interrupt)

    def interrupt(self, *args):
        self.handle.remove()
        raise RuntimeError("outer failure")


@pytest.mark.training
def test_lightning_outer_failure_after_supervision_blocks_replay_and_checkpoint(
    monkeypatch, tmp_path
):
    from lightning import Trainer
    from torch.utils.data import DataLoader, TensorDataset

    task, neuron = task_and_site(monkeypatch)
    checkpoint = deepcopy(task.state_dict())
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
        callbacks=[NeuronClusterOptimizerSyncCallback(), InterruptedOuterStep()],
    )
    loader = DataLoader(TensorDataset(*batch()), batch_size=2)
    with pytest.raises(RuntimeError, match="outer failure"):
        trainer.fit(task, train_dataloaders=loader)
    assert neuron.updates.supervised_steps == 1
    assert neuron.updates.local_steps == 2
    assert all(p.grad is None for p in neuron.nucleus.parameters())
    with pytest.raises(RuntimeError, match="checkpoint"):
        task.training_step(batch(), 0)
    with pytest.raises(RuntimeError, match="checkpoint"):
        task.state_dict()
    task.load_state_dict(checkpoint, strict=True)
    assert neuron.updates.supervised_steps == neuron.updates.visits == 0


@pytest.mark.training
def test_idle_adamw_parameters_keep_moments_and_do_not_decay(monkeypatch):
    from emperor.neuron import LocalLearningBatch

    _, neuron = task_and_site(
        monkeypatch,
        local_learning_optimizer_option="ADAMW",
        local_learning_weight_decay=0.25,
        local_learning_learning_rate=0.1,
    )
    weight = next(neuron.nucleus.parameters())
    readout = next(neuron.feedback.parameters())
    with LocalLearningBatch.capture() as recording:
        neuron.updates.visit(neuron, weight.sum() + readout.sum())
        optimizer = neuron.updates.optimizer
        expected = readout.detach().clone()
        moments = deepcopy(optimizer.state[readout])
        neuron.updates.visit(neuron, weight.sum())
        neuron.updates.visit(neuron, None)
    weight.sum().backward()
    recording.supervise()
    assert neuron.updates.visits == 3
    assert neuron.updates.local_steps == 2
    assert neuron.updates.supervised_steps == 1
    assert optimizer.state[weight]["step"].item() == 3
    torch.testing.assert_close(readout, expected, rtol=0, atol=0)
    torch.testing.assert_close(optimizer.state[readout], moments, rtol=0, atol=0)
    assert readout.grad is None

    neuron.nucleus.additional = torch.nn.Parameter(weight.detach().clone())
    with LocalLearningBatch.capture() as recording:
        neuron.updates.visit(neuron, weight.sum() + neuron.nucleus.additional.sum())
    recording.supervise()
    assert neuron.updates.optimizer.state[weight]["step"].item() == 4
    assert neuron.updates.optimizer.state[neuron.nucleus.additional]["step"].item() == 1
    assert not any("additional" in key for key in dict(neuron.named_buffers()))
    del neuron.nucleus.additional
    with LocalLearningBatch.capture() as recording:
        neuron.updates.visit(neuron, weight.sum())
    recording.supervise()
    assert neuron.updates.optimizer.state[weight]["step"].item() == 5
    assert not any("additional" in key for key in neuron.state_dict())


@pytest.mark.training
def test_masked_backbone_transfer_preserves_target_learning_policy_and_fresh_moments(
    tmp_path,
):
    from emperor.datasets.image.classification import Cifar10
    from emperor.experiments import ExperimentTask
    from emperor.neuron import NeuronCluster
    from models._masked_image_transfer import transfer_pretrained_backbone
    from models.catalog import model_package

    package = model_package("vit/linear")
    policies = []
    for task, decay in (
        (ExperimentTask.MASKED_IMAGE_PRETRAINING, 0.1),
        (ExperimentTask.IMAGE_CLASSIFICATION, 0.2),
    ):
        overrides = package.runtime_defaults_spec.parse_overrides(
            dict(
                cluster_flag=True,
                cluster_routing_mode="LEARNED",
                cluster_max_steps=1,
                hidden_dim=8,
                image_patch_size=16,
                stack_num_layers=1,
                feedback_option="RECONSTRUCTION",
                update_option="PER_VISIT",
                local_learning_fixed_rounds=1,
                local_learning_weight_decay=decay,
            )
        )
        config = package.build_configuration(
            dataset=Cifar10, experiment_task=task, config_overrides=overrides
        )
        model = package.build_model(config)
        (cluster,) = [
            module for module in model.modules() if isinstance(module, NeuronCluster)
        ]
        (site,) = cluster.cluster.values()
        policies.append((model, cluster.learning_identity, site))
    (masked, source_id, source), (classifier, target_id, target) = policies
    expected = target_id.clone()
    assert not torch.equal(source_id, expected)
    optimizer = masked.configure_optimizers()
    assert set(optimizer.param_groups[0]["params"]).isdisjoint(
        source.nucleus.parameters()
    )
    masked.training_step(torch.randn(2, 3, 32, 32), 0).backward()
    masked.on_after_backward()
    assert source.updates.local_steps == 1 and source.updates.supervised_steps == 0
    payload = {"state_dict": masked.state_dict()}
    masked.on_save_checkpoint(payload)
    path = tmp_path / "masked.ckpt"
    torch.save(payload, path)
    transfer_pretrained_backbone(path, classifier)
    assert target.updates.optimizer is None
    assert target.updates.local_steps == target.updates.visits == 0
    assert torch.equal(target_id, expected)
    torch.testing.assert_close(
        list(source.parameters()), list(target.parameters()), rtol=0, atol=0
    )
