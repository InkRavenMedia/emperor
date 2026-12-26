"""Regression checks for serialized identity and distributed reduction layout."""

from concurrent.futures import ProcessPoolExecutor
from datetime import timedelta
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import Mock, call, patch

import pytest
import torch
from lightning import LightningModule, Trainer
from lightning.pytorch.strategies import SingleDeviceStrategy
from torch import nn
from torch.optim import SGD
from torch.optim.lr_scheduler import ChainedScheduler, StepLR

from emperor.neuron import (
    NeuronCluster,
    NeuronClusterConfig,
    NeuronClusterOptimizerSyncCallback,
)
from emperor.neuron._distributed_gradients import PostWrapGradientReducer
from emperor.neuron._optimizer_layout import (
    OPTIMIZER_LAYOUT_CHECKPOINT_KEY,
    NeuronOptimizerNamedLayout,
)
from emperor.neuron._optimizer_scheduler import (
    NeuronSchedulerCheckpointReconciler,
    SchedulerGroupLoadBinding,
)
from unit.test_neuron import NeuronTestCase


def _two_groups() -> tuple[nn.Linear, SGD]:
    module = nn.Linear(2, 1)
    optimizer = SGD([{"params": [module.weight]}, {"params": [module.bias]}], lr=0.1)
    return module, optimizer


@pytest.mark.parametrize("invalid_id", [0, -1, True, 1.0, "1"])
def test_group_ids_must_be_unique_nonnegative_integers(invalid_id: object) -> None:
    module, optimizer = _two_groups()
    saved = optimizer.state_dict()
    layout = NeuronOptimizerNamedLayout.capture(module, [optimizer], [saved])
    first_ids = saved["param_groups"][0]["params"]
    saved["param_groups"][1]["params"] = [invalid_id]
    manager = NeuronOptimizerNamedLayout()

    with pytest.raises(RuntimeError, match="parameter ID"):
        manager.prepare_for_load(module, [optimizer], [saved], layout)

    assert saved["param_groups"][0]["params"] is first_ids
    assert not manager.optimizer_requires_completion(optimizer)
    with pytest.raises(RuntimeError, match="parameter ID"):
        manager.capture(module, [optimizer], [saved])


def test_serialized_ids_can_repeat_across_optimizers_with_no_state() -> None:
    module = nn.Linear(2, 1)
    optimizers = [SGD([parameter], lr=0.1) for parameter in module.parameters()]
    saved = [optimizer.state_dict() for optimizer in optimizers]
    manager = NeuronOptimizerNamedLayout()
    layout = manager.capture(module, optimizers, saved)
    manager.prepare_for_load(module, optimizers, saved, layout)
    manager.clear()
    assert [state["param_groups"][0]["params"] for state in saved] == [[0], [0]]


def test_missing_live_optimizer_rejects_the_entire_layout() -> None:
    module = nn.Linear(2, 1)
    optimizers = [SGD([parameter], lr=0.1) for parameter in module.parameters()]
    saved = [optimizer.state_dict() for optimizer in optimizers]
    manager = NeuronOptimizerNamedLayout()
    layout = manager.capture(module, optimizers, saved)
    original_ids = saved[0]["param_groups"][0]["params"]

    with pytest.raises(RuntimeError, match="optimizer counts differ"):
        manager.prepare_for_load(module, optimizers[:1], saved, layout)

    assert saved[0]["param_groups"][0]["params"] is original_ids
    assert not manager.optimizer_requires_completion(optimizers[0])


@pytest.mark.parametrize(
    ("field", "payload", "message"),
    [
        ("optimizer_states", [None], "optimizer checkpoint states"),
        ("optimizer_states", (None,), "optimizer checkpoint states"),
        ("lr_schedulers", ["StepLR"], "scheduler checkpoint states"),
        (OPTIMIZER_LAYOUT_CHECKPOINT_KEY, [], "optimizer layout metadata"),
    ],
)
def test_malformed_checkpoint_records_fail_before_fit_binding(
    field: str, payload: object, message: str
) -> None:
    trainer = Mock(spec=Trainer, state=None, optimizers=[])
    host = LightningModule()
    callback = NeuronClusterOptimizerSyncCallback()
    checkpoint: dict[str, object] = {"optimizer_states": [], field: payload}
    with pytest.raises(RuntimeError, match=message):
        callback.on_load_checkpoint(trainer, host, checkpoint)
    # A rejected payload must not leave the callback waiting for a restore.
    callback.on_train_start(trainer, host)


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("invalid_rates", [[0.1], None, 0.1])
def test_saved_scheduler_must_match_each_group_before_load(
    nested: bool, invalid_rates: object
) -> None:
    _, optimizer = _two_groups()
    child = StepLR(optimizer, step_size=2)
    scheduler = ChainedScheduler([child]) if nested else child
    saved = scheduler.state_dict()
    payload = saved["_schedulers"][0] if nested else saved
    payload["base_lrs"] = invalid_rates
    manager = NeuronSchedulerCheckpointReconciler()
    binding = SchedulerGroupLoadBinding(scheduler, saved, optimizer)

    with pytest.raises(RuntimeError, match="base_lrs"):
        manager.prepare_for_load([binding])

    assert child.base_lrs == [0.1, 0.1]
    assert not manager.optimizer_requires_completion(optimizer)


def test_checkpoint_cannot_commit_until_optimizers_are_bound() -> None:
    host = LightningModule()
    host.layer = nn.Linear(2, 1)
    optimizer = SGD(host.parameters(), lr=0.1)
    trainer = Mock(
        spec=Trainer, state=None, optimizers=[optimizer], lr_scheduler_configs=[]
    )
    callback = NeuronClusterOptimizerSyncCallback()
    state = optimizer.state_dict()
    checkpoint: dict[str, object] = {"optimizer_states": [state]}
    callback.on_save_checkpoint(trainer, host, checkpoint)
    callback.on_load_checkpoint(trainer, host, checkpoint)
    with pytest.raises(RuntimeError, match="before fit optimizers are ready"):
        callback.on_train_start(trainer, host)

    callback.on_fit_start(trainer, host)
    optimizer.load_state_dict(state)
    callback.on_train_start(trainer, host)
    callback.on_fit_end(trainer, host)


def test_changed_fit_optimizer_rejects_restore_until_a_new_fit() -> None:
    host = LightningModule()
    host.layer = nn.Linear(2, 1)
    optimizer = SGD(host.parameters(), lr=0.1)
    trainer = Mock(
        spec=Trainer, state=None, optimizers=[optimizer], lr_scheduler_configs=[]
    )
    callback = NeuronClusterOptimizerSyncCallback()
    state = optimizer.state_dict()
    checkpoint: dict[str, object] = {"optimizer_states": [state]}
    callback.on_fit_start(trainer, host)
    callback.on_save_checkpoint(trainer, host, checkpoint)
    replacement = SGD(host.parameters(), lr=0.2)
    trainer.optimizers = [replacement]
    with pytest.raises(RuntimeError, match="optimizers changed"):
        callback.on_load_checkpoint(trainer, host, checkpoint)
    assert replacement.param_groups[0]["lr"] == 0.2
    callback.on_fit_end(trainer, host)

    callback.on_fit_start(trainer, host)
    callback.on_load_checkpoint(trainer, host, checkpoint)
    replacement.load_state_dict(state)
    callback.on_train_start(trainer, host)
    assert replacement.param_groups[0]["lr"] == 0.1
    callback.on_fit_end(trainer, host)


def test_shared_optimizer_reference_completes_through_one_load_hook() -> None:
    host = LightningModule()
    host.layer = nn.Linear(2, 1)
    optimizer = SGD(host.parameters(), lr=0.1)
    trainer = Mock(
        spec=Trainer,
        state=None,
        optimizers=[optimizer, optimizer],
        lr_scheduler_configs=[],
    )
    callback = NeuronClusterOptimizerSyncCallback()
    states = [optimizer.state_dict(), optimizer.state_dict()]
    checkpoint: dict[str, object] = {"optimizer_states": states}
    callback.on_save_checkpoint(trainer, host, checkpoint)
    callback.on_fit_start(trainer, host)
    with patch.object(
        optimizer,
        "register_load_state_dict_post_hook",
        wraps=optimizer.register_load_state_dict_post_hook,
    ) as register:
        callback.on_load_checkpoint(trainer, host, checkpoint)
        register.assert_called_once()
    optimizer.load_state_dict(states[0])
    callback.on_train_start(trainer, host)
    callback.on_fit_end(trainer, host)


def _cluster_host(columns: int = 1) -> tuple[LightningModule, NeuronCluster]:
    cluster = NeuronCluster(
        NeuronClusterConfig(
            x_axis_total_neurons=columns,
            y_axis_total_neurons=1,
            z_axis_total_neurons=1,
            max_steps=1,
            neuron_config=NeuronTestCase().neuron_config(),
        )
    )
    host = LightningModule()
    host.add_module("network", cluster)
    return host, cluster


@pytest.mark.parametrize("container", [list, tuple])
def test_lightning_restores_reordered_neuron_momentum_by_name(container) -> None:
    host, cluster = _cluster_host(columns=2)
    weights = [neuron.nucleus.model.weight for neuron in cluster.cluster.values()]
    weight_set = set(weights)
    remaining = [p for p in host.parameters() if p not in weight_set]
    source = SGD([*weights, *remaining], lr=0.1, momentum=0.9)
    for weight, marker in zip(weights, (1, 4), strict=True):
        source.state[weight]["momentum_buffer"] = torch.full_like(weight, marker)
    saved = source.state_dict()
    group = saved["param_groups"][0]
    original_ids = group["params"]
    checkpoint = {
        "optimizer_states": container([saved]),
        OPTIMIZER_LAYOUT_CHECKPOINT_KEY: NeuronOptimizerNamedLayout.capture(
            host, [source], [saved]
        ),
    }

    target = SGD([*reversed(weights), *remaining], lr=0.2)
    strategy = SingleDeviceStrategy(device="cpu")
    strategy.optimizers = [target]
    trainer = Mock(
        spec=Trainer, state=None, optimizers=[target], lr_scheduler_configs=[]
    )
    callback = NeuronClusterOptimizerSyncCallback()
    callback.on_load_checkpoint(trainer, host, checkpoint)
    callback.on_fit_start(trainer, host)
    prepared_ids = group["params"]
    with patch.dict(checkpoint, {OPTIMIZER_LAYOUT_CHECKPOINT_KEY: None}):
        with pytest.raises(RuntimeError, match="retired optimizer layout"):
            callback.on_load_checkpoint(trainer, host, checkpoint)
    callback.on_load_checkpoint(trainer, host, checkpoint)
    assert group["params"] is prepared_ids
    strategy.load_optimizer_state_dict(checkpoint)
    callback.on_train_start(trainer, host)

    for weight, marker in zip(weights, (1, 4), strict=True):
        torch.testing.assert_close(
            target.state[weight]["momentum_buffer"], torch.full_like(weight, marker)
        )
    assert group["params"] is original_ids
    callback.on_fit_end(trainer, host)


def test_tuple_checkpoint_requires_named_layout_and_rolls_back_partial_load() -> None:
    host = LightningModule()
    host.layer = nn.Linear(2, 1)
    optimizers = [SGD([parameter], lr=0.1) for parameter in host.parameters()]
    trainer = Mock(
        spec=Trainer, state=None, optimizers=optimizers, lr_scheduler_configs=[]
    )
    states = tuple(optimizer.state_dict() for optimizer in optimizers)
    checkpoint: dict[str, object] = {"optimizer_states": states}
    callback = NeuronClusterOptimizerSyncCallback()
    with pytest.raises(RuntimeError, match="retired optimizer layout"):
        callback.on_load_checkpoint(trainer, host, checkpoint)

    callback.on_save_checkpoint(trainer, host, checkpoint)
    callback.on_fit_start(trainer, host)
    original_group = optimizers[0].param_groups[0]
    original_ids = states[1]["param_groups"][0]["params"]
    callback.on_load_checkpoint(trainer, host, checkpoint)
    optimizers[0].load_state_dict(states[0])
    with pytest.raises(RuntimeError, match="partial Neuron optimizer"):
        callback.on_train_start(trainer, host)
    callback.on_fit_end(trainer, host)
    assert optimizers[0].param_groups[0] is original_group
    assert states[1]["param_groups"][0]["params"] is original_ids


def test_empty_tuple_checkpoint_still_validates_scheduler_count() -> None:
    host = LightningModule()
    host.layer = nn.Linear(2, 1)
    optimizer = SGD(host.parameters(), lr=0.1)
    trainer = Mock(
        spec=Trainer, state=None, optimizers=[optimizer], lr_scheduler_configs=[]
    )
    callback = NeuronClusterOptimizerSyncCallback()
    callback.on_fit_start(trainer, host)
    checkpoint = {"optimizer_states": (), "lr_schedulers": [{}]}
    with pytest.raises(RuntimeError, match="scheduler counts differ"):
        callback.on_load_checkpoint(trainer, host, checkpoint)
    callback.on_fit_end(trainer, host)


def test_split_alias_with_custom_labels_requires_canonical_names_before_retry() -> None:
    host, cluster = _cluster_host()
    shared = nn.Parameter(torch.ones(1))
    cluster.register_parameter("left", shared)
    cluster.register_parameter("right", shared)
    optimizer = SGD(host.parameters(), lr=0.1)
    group = optimizer.param_groups[0]
    names = [name for name, _ in host.named_parameters()]
    labels = [f"slot-{index}" for index in range(len(names))]
    group["param_names"] = labels
    trainer = Mock(spec=Trainer, optimizers=[optimizer], lr_scheduler_configs=[])
    callback = NeuronClusterOptimizerSyncCallback()
    callback.on_fit_start(trainer, host)
    replacement = nn.Parameter(torch.ones(1))
    cluster.register_parameter("right", replacement)
    with pytest.raises(RuntimeError, match="Cannot derive names for split"):
        callback.sync_optimizers(trainer, host)
    assert group["param_names"] is labels
    assert id(replacement) not in {id(parameter) for parameter in group["params"]}
    group["param_names"] = names
    callback.sync_optimizers(trainer, host)
    assert group["param_names"] == [name for name, _ in host.named_parameters()]
    assert callback.membership.post_wrap_parameter_ids == {id(replacement)}
    callback.on_fit_end(trainer, host)


def test_after_backward_reduces_shared_parameters_once_per_microbatch() -> None:
    host, cluster = _cluster_host()
    first = SGD(host.parameters(), lr=0.1)
    second = SGD(host.parameters(), lr=0.2)
    trainer = Mock(spec=Trainer, optimizers=[first, second], lr_scheduler_configs=[])
    callback = NeuronClusterOptimizerSyncCallback()
    callback.on_fit_start(trainer, host)
    shared = nn.Parameter(torch.ones(1))
    separate = nn.Parameter(torch.zeros(1))
    cluster.register_parameter("shared", shared)
    cluster.register_parameter("separate", separate)
    first.add_param_group({"params": [shared]})
    second.add_param_group({"params": [shared, separate]})
    callback.sync_optimizers(trainer, host)

    with patch(
        "emperor.neuron._optimizer_sync.PostWrapGradientReducer.average",
        wraps=PostWrapGradientReducer.average,
    ) as reduce:
        callback.on_after_backward(trainer, host)
        callback.on_after_backward(trainer, host)
    assert (
        reduce.call_args_list
        == [
            call(host, first, {id(shared), id(separate)}),
            call(host, second, {id(separate)}),
        ]
        * 2
    )
    callback.on_fit_end(trainer, host)


def test_restoring_a_scheduler_into_no_live_schedulers_is_rejected() -> None:
    host = LightningModule()
    host.layer = nn.Linear(2, 1)
    optimizer = SGD(host.parameters(), lr=0.1)
    trainer = Mock(spec=Trainer, optimizers=[optimizer], lr_scheduler_configs=[])
    trainer.state = None
    callback = NeuronClusterOptimizerSyncCallback()
    checkpoint: dict[str, object] = {
        "optimizer_states": [optimizer.state_dict()],
        "lr_schedulers": [StepLR(optimizer, step_size=2).state_dict()],
    }
    callback.on_save_checkpoint(trainer, host, checkpoint)
    callback.on_fit_start(trainer, host)
    with pytest.raises(RuntimeError, match="scheduler counts differ"):
        callback.on_load_checkpoint(trainer, host, checkpoint)
    checkpoint["lr_schedulers"] = []
    callback.on_load_checkpoint(trainer, host, checkpoint)
    callback.on_fit_end(trainer, host)


def _reduce_with_distinct_strides(rank: int, rendezvous: str) -> None:
    torch.distributed.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        # Keep a noncontiguous parameter so zeros_like would preserve its strides.
        parameter = nn.Parameter(torch.ones(3, 2).t())
        module = nn.ParameterList([parameter])
        optimizer = SGD(module.parameters(), lr=0.1)
        expected = torch.arange(1.0, 7.0).reshape(2, 3)
        for missing in (False, True):
            gradient = expected.clone()
            if rank == 1:
                gradient = None if missing else expected.t().contiguous().t()
            parameter.grad = gradient
            PostWrapGradientReducer.average(module, optimizer, {id(parameter)})
            if gradient is not None:
                assert parameter.grad is gradient
            torch.testing.assert_close(
                parameter.grad, expected / 2 if missing else expected
            )
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.skipif(
    not torch.distributed.is_available() or not torch.distributed.is_gloo_available(),
    reason="Gloo is required for a two-rank reduction",
)
def test_two_rank_gradient_layouts(tmp_path: Path) -> None:
    rendezvous = (tmp_path / "rendezvous").as_uri()
    with ProcessPoolExecutor(max_workers=2, mp_context=get_context("spawn")) as workers:
        results = [
            workers.submit(_reduce_with_distinct_strides, rank, rendezvous)
            for rank in range(2)
        ]
        for result in results:
            result.result(timeout=60)
