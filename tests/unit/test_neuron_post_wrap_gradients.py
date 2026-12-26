import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn

from emperor.neuron import NeuronClusterConfig, NeuronClusterOptimizerSyncCallback
from emperor.neuron._distributed_gradients import PostWrapGradientReducer
from unit.test_neuron import NeuronTestCase


def _initialize_process_group(rank: int, world_size: int, init_file: str) -> None:
    torch.distributed.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )


def _real_post_wrap_sync_worker(
    rank: int,
    world_size: int,
    init_file: str,
    config: NeuronClusterConfig,
) -> None:
    _initialize_process_group(rank, world_size, init_file)
    try:
        for dtype_name in ("float32", "float64"):
            dtype = getattr(torch, dtype_name)
            torch.manual_seed(0)
            cluster = config.build().to(dtype=dtype)
            host = nn.Module()
            host.cluster = cluster
            named_parameters = list(host.named_parameters())
            optimizer = torch.optim.SGD(
                [
                    {
                        "params": [parameter for _, parameter in named_parameters],
                        "param_names": [name for name, _ in named_parameters],
                    }
                ],
                lr=0.1,
            )
            trainer = SimpleNamespace(optimizers=[optimizer], lr_scheduler_configs=[])
            callback = NeuronClusterOptimizerSyncCallback()
            callback.on_fit_start(trainer, host)

            parent = cluster.cluster["neuron_1_1_1"]
            grown_neuron = cluster.initialize_neuron(
                2,
                1,
                1,
                runtime_template=parent,
            )
            cluster.add_neuron(
                cluster.cluster,
                "neuron_2_1_1",
                grown_neuron,
            )
            callback.sync_optimizers(trainer, host)

            old_parameter = parent.nucleus.model.weight
            grown_parameter = grown_neuron.nucleus.model.weight
            with torch.no_grad():
                old_parameter.fill_(5.0)
                grown_parameter.fill_(7.0)
            optimizer.zero_grad(set_to_none=True)
            local_old_gradient = float(2 * rank + 1)
            local_grown_gradient = float(4 * rank + 2)
            old_parameter.grad = torch.full_like(
                old_parameter,
                local_old_gradient,
            )
            grown_parameter.grad = torch.full_like(
                grown_parameter,
                local_grown_gradient,
            )

            callback.on_after_backward(trainer, host)

            torch.testing.assert_close(
                old_parameter.grad,
                torch.full_like(old_parameter, local_old_gradient),
            )
            torch.testing.assert_close(
                grown_parameter.grad,
                torch.full_like(grown_parameter, 4.0),
            )
            optimizer.step()
            torch.testing.assert_close(
                old_parameter,
                torch.full_like(old_parameter, 5.0 - 0.1 * local_old_gradient),
            )
            torch.testing.assert_close(
                grown_parameter,
                torch.full_like(grown_parameter, 6.6),
            )

            gathered_old_parameters = [
                torch.zeros_like(old_parameter) for _ in range(world_size)
            ]
            gathered_grown_parameters = [
                torch.zeros_like(grown_parameter) for _ in range(world_size)
            ]
            torch.distributed.all_gather(gathered_old_parameters, old_parameter)
            torch.distributed.all_gather(gathered_grown_parameters, grown_parameter)
            assert not torch.equal(
                gathered_old_parameters[0],
                gathered_old_parameters[1],
            )
            torch.testing.assert_close(
                gathered_grown_parameters[0],
                gathered_grown_parameters[1],
            )
            assert (
                "cluster.cluster.neuron_2_1_1.nucleus.model.weight"
                in (optimizer.param_groups[0]["param_names"])
            )

            # Only one rank has the smallest and largest finite magnitudes.
            # Both must select the same reduction, even on a missing peer.
            smallest = torch.nextafter(
                torch.zeros((), dtype=dtype), torch.ones((), dtype=dtype)
            )
            largest = torch.finfo(dtype).max
            for missing in (False, True):
                local = torch.ones_like(grown_parameter)
                local.flatten()[0] = smallest if rank == 0 else 3 * smallest
                local.flatten()[1] = largest if rank == 0 else 0
                if missing and rank == 1:
                    local = None
                grown_parameter.grad = local
                callback.on_after_backward(trainer, host)
                if local is not None:
                    assert grown_parameter.grad is local
                expected = torch.full_like(grown_parameter, 0.5 if missing else 1.0)
                expected.flatten()[0] = 0 if missing else 2 * smallest
                expected.flatten()[1] = largest / 2
                torch.testing.assert_close(
                    grown_parameter.grad, expected, rtol=0, atol=0
                )

            # Stack's backward can hand the same storage to two leaves.
            # Averaging the new leaf must leave a DDP-owned gradient alone.
            optimizer.zero_grad(set_to_none=True)
            torch.stack((old_parameter, grown_parameter)).sum(0).mul(
                float(2 * rank + 1)
            ).sum().backward()
            local = old_parameter.grad
            callback.on_after_backward(trainer, host)
            assert old_parameter.grad is local
            torch.testing.assert_close(local, torch.full_like(local, 2 * rank + 1))
            torch.testing.assert_close(
                grown_parameter.grad, torch.full_like(grown_parameter, 2)
            )
            callback.on_fit_end(trainer, host)
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
@pytest.mark.parametrize("world", [2, 3])
def test_identical_finite_gradients_retain_their_range(dtype, world):
    parameter = nn.Parameter(torch.empty(6, dtype=dtype))
    high = torch.finfo(dtype).max
    low = torch.nextafter(torch.zeros((), dtype=dtype), torch.ones((), dtype=dtype))
    expected = torch.tensor([high, low, 1.0, -low, -high, 0.0], dtype=dtype)
    original = parameter.grad = expected.clone()

    def replicated_sum(values):
        source = values.clone()
        for _ in range(world - 1):
            values.add_(source)

    with patch("torch.distributed.all_reduce", side_effect=replicated_sum) as reduce:
        PostWrapGradientReducer(world).average_gradient(parameter)
    assert parameter.grad is original
    torch.testing.assert_close(parameter.grad, expected, rtol=0, atol=0)
    assert reduce.call_count == 2


@pytest.mark.parametrize("world", [2, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64, torch.complex128])
@pytest.mark.parametrize("single_batch", [False, True])
def test_post_wrap_handles_empty_and_strided_gradients(world, dtype, single_batch):
    empty = nn.Parameter(torch.empty(0, dtype=dtype))
    empty.grad = torch.empty_like(empty)
    values = torch.arange(6, dtype=torch.float64).view(2, 3).T
    expected = values.to(dtype)
    if expected.is_complex():
        expected.imag.copy_(values * 2)
        expected = expected.conj()
    original = expected.clone()
    if single_batch:
        # Selecting one batch leaves a zero stride but no overlapping elements.
        original = original.expand(3, -1, -1)[:1]
        expected = expected.unsqueeze(0)
    parameter = nn.Parameter(torch.empty(expected.shape, dtype=dtype))
    parameter.grad = original
    assert not original.is_contiguous()
    reducer = PostWrapGradientReducer(world)

    def replicated_sum(buffer):
        assert buffer.is_contiguous()
        buffer.mul_(world)

    with patch("torch.distributed.all_reduce", side_effect=replicated_sum):
        reducer.average_gradient(parameter)
        reducer.average_gradient(empty)
    assert parameter.grad is original
    torch.testing.assert_close(parameter.grad, expected)
    torch.testing.assert_close(empty.grad, torch.empty_like(empty))


def test_post_wrap_preserves_tiny_cancellation_next_to_overflowing_sums():
    info = torch.finfo(torch.float64)
    high = info.max
    first = torch.tensor(4 * info.tiny, dtype=torch.float64)
    zero = torch.zeros_like(first)
    last_bit = torch.nextafter(zero, first)
    second = -torch.nextafter(first, zero)
    parameter = nn.Parameter(torch.empty(5, dtype=torch.float64))
    parameter.grad = torch.tensor([first, first, high, float("inf"), float("nan")])
    peers = [
        torch.tensor([second, second, high, 1, 0], dtype=torch.float64),
        torch.tensor([0, -5 * last_bit, high, 1, 0], dtype=torch.float64),
    ]

    def add_peers(values):
        if values.dtype == torch.int64:
            values.mul_(3)
        else:
            for peer in peers:
                values.add_(torch.stack((peer, peer / 4)))

    with patch("torch.distributed.all_reduce", side_effect=add_peers):
        PostWrapGradientReducer(3).average_gradient(parameter)
    expected = torch.tensor([last_bit, -last_bit, high, float("inf"), float("nan")])
    torch.testing.assert_close(parameter.grad, expected, rtol=0, atol=0, equal_nan=True)


def test_post_wrap_reducer_shares_gradient_checks_across_a_parameter_group():
    module = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4))
    optimizer = torch.optim.SGD(module.parameters())
    tracked = {id(parameter) for parameter in module.parameters()}
    for layer in module:
        layer.weight.grad = torch.ones_like(layer.weight)
    with (
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=2),
        patch(
            "torch.distributed.all_gather_object",
            side_effect=lambda peers, manifest: peers.__setitem__(
                slice(None), [manifest] * 2
            ),
        ),
        patch(
            "torch.distributed.all_reduce", side_effect=lambda values: values.mul_(2)
        ) as reduce,
    ):
        PostWrapGradientReducer.average(module, optimizer, tracked)
    for layer in module:
        assert layer.bias.grad is None
        torch.testing.assert_close(layer.weight.grad, torch.ones_like(layer.weight))
    assert reduce.call_count == 3  # One common check, then two active weights.


@pytest.mark.parametrize("rows", [1, 4])
@pytest.mark.parametrize("stack", [True, False])
def test_post_wrap_mean_preserves_an_untracked_sparse_gradient(rows, stack):
    module = nn.Module()
    module.leaf = nn.Parameter(torch.ones(rows, 2))
    module.table = nn.Embedding(rows, 2, sparse=True)
    nn.init.ones_(module.table.weight)
    optimizer = torch.optim.SGD([module.leaf])
    # Repeated lookups can leave the gradient uncoalesced. Stack backward
    # can share its original values with the dense leaf.
    embedding = module.table(torch.zeros(rows, dtype=torch.long))
    inputs = (module.leaf, embedding)
    result = torch.stack(inputs).sum(0) if stack else module.leaf + embedding
    result.square().sum().backward()
    original = module.table.weight.grad
    expected = original.to_dense().clone()
    local = module.leaf.grad

    def add_zero_peer(values):
        if values.dtype == torch.int64:
            values.mul_(2)

    with (
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=2),
        patch(
            "torch.distributed.all_gather_object",
            side_effect=lambda peers, manifest: peers.__setitem__(
                slice(None), [manifest] * 2
            ),
        ),
        patch("torch.distributed.all_reduce", side_effect=add_zero_peer),
    ):
        PostWrapGradientReducer.average(module, optimizer, {id(module.leaf)})
    torch.testing.assert_close(module.leaf.grad, torch.full_like(module.leaf, 2))
    assert module.table.weight.grad is original
    torch.testing.assert_close(original.to_dense(), expected)
    if not stack and original.is_coalesced():
        assert module.leaf.grad is local


@pytest.mark.parametrize("layout", ["stack", "partial", "disjoint", "interleaved"])
@pytest.mark.parametrize("tracked", ["both", "first"])
def test_post_wrap_means_are_independent_across_gradient_views(layout, tracked):
    module = nn.ParameterList([nn.Parameter(torch.ones(2, 2)) for _ in range(2)])
    first, second = module
    optimizer = torch.optim.SGD(module.parameters())
    if layout == "stack":
        torch.stack((first, second)).sum(0).square().mean().backward()
    else:
        storage = torch.ones(8)
        if layout == "interleaved":
            first.grad = storage[::2].view(2, 2)
            second.grad = storage[1::2].view(2, 2)
        else:
            offset = 2 if layout == "partial" else 4
            first.grad = storage[:4].view(2, 2)
            second.grad = storage[offset : offset + 4].view(2, 2)
    original = first.grad, second.grad
    tracked_ids = {id(first), id(second)} if tracked == "both" else {id(first)}
    peer = iter([3, 5])

    def add_peer(values):
        if values.dtype == torch.int64:
            values.mul_(2)
        else:
            values.add_(next(peer))

    with (
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=2),
        patch(
            "torch.distributed.all_gather_object",
            side_effect=lambda peers, manifest: peers.__setitem__(
                slice(None), [manifest] * 2
            ),
        ),
        patch("torch.distributed.all_reduce", side_effect=add_peer),
    ):
        PostWrapGradientReducer.average(module, optimizer, tracked_ids)
    if layout == "disjoint":
        assert first.grad is original[0] and second.grad is original[1]
    if tracked == "first":
        assert second.grad is original[1]
    torch.testing.assert_close(first.grad, torch.full_like(first, 2))
    expected = torch.full_like(second, 3 if tracked == "both" else 1)
    torch.testing.assert_close(second.grad, expected)
    first.grad.zero_()
    torch.testing.assert_close(second.grad, expected)


@pytest.mark.parametrize("layout", ["expand", "unfold", "slice"])
def test_post_wrap_mean_can_write_distinct_values_to_each_element(layout):
    parameter = nn.Parameter(torch.ones(2, 2))
    storage = torch.ones(8)
    if layout == "expand":
        gradient = storage[::4].expand(2, 2)
    elif layout == "unfold":
        gradient = storage[::2][:3].unfold(0, 2, 1)
    else:
        gradient = storage[::2].view(2, 2)
    parameter.grad = gradient

    def add_peer(values):
        if values.dtype == torch.int64:
            values.mul_(2)
        else:
            values.add_(torch.tensor([[3, 5], [7, 9]]))

    with patch("torch.distributed.all_reduce", side_effect=add_peer):
        PostWrapGradientReducer(2).average_gradient(parameter)
    if layout == "slice":
        assert parameter.grad is gradient
    torch.testing.assert_close(parameter.grad, torch.tensor([[2.0, 3.0], [4.0, 5.0]]))


class TestPostWrapGradientAveraging(unittest.TestCase):
    def test_empty_local_manifest_still_checks_other_ranks(self) -> None:
        module = nn.Linear(2, 1)
        optimizer = torch.optim.SGD([module.weight], lr=0.1)
        module.bias.grad = torch.ones_like(module.bias)
        remote = []
        sent = []

        def gather(collected, manifest):
            sent.append(manifest)
            collected[:] = [manifest, remote]

        with (
            patch("torch.distributed.is_available", return_value=True),
            patch("torch.distributed.is_initialized", return_value=True),
            patch("torch.distributed.get_world_size", return_value=2),
            patch("torch.distributed.all_gather_object", side_effect=gather),
            patch("torch.distributed.all_reduce") as all_reduce,
        ):
            # The bias can be tracked globally but outside this optimizer.
            for tracked in (set(), {id(module.bias)}):
                with self.subTest(tracked_bias=bool(tracked)):
                    sent.clear()
                    remote.append(("weight", (1, 2), "torch.float32", "cpu", True))
                    with self.assertRaisesRegex(RuntimeError, "manifests differ"):
                        PostWrapGradientReducer.average(module, optimizer, tracked)
                    remote.clear()
                    PostWrapGradientReducer.average(module, optimizer, tracked)
                    self.assertEqual(sent, [[], []])
        torch.testing.assert_close(module.bias.grad, torch.ones_like(module.bias))
        all_reduce.assert_not_called()

    def test_noops_without_an_active_multi_rank_process_group(self) -> None:
        parameter = nn.Parameter(torch.tensor([2.0]))
        parameter.grad = torch.tensor([3.0])
        module = nn.ParameterList([parameter])
        optimizer = torch.optim.SGD(module.parameters(), lr=0.1)

        cases = (
            (False, False, 2, 0),
            (True, False, 2, 0),
            (True, True, 1, 1),
        )
        for available, initialized, world_size, world_size_calls in cases:
            with self.subTest(
                available=available,
                initialized=initialized,
                world_size=world_size,
            ):
                with (
                    patch("torch.distributed.is_available", return_value=available),
                    patch(
                        "torch.distributed.is_initialized",
                        return_value=initialized,
                    ),
                    patch(
                        "torch.distributed.get_world_size",
                        return_value=world_size,
                    ) as get_world_size,
                    patch("torch.distributed.all_reduce") as all_reduce,
                ):
                    PostWrapGradientReducer.average(
                        module,
                        optimizer,
                        {id(parameter)},
                    )

                self.assertEqual(get_world_size.call_count, world_size_calls)
                all_reduce.assert_not_called()
                torch.testing.assert_close(parameter.grad, torch.tensor([3.0]))

    def test_averages_only_tracked_optimizer_parameters(self) -> None:
        module = nn.Sequential(nn.Linear(2, 1), nn.Linear(1, 1))
        tracked_parameter = module[1].weight
        untracked_parameter = module[0].weight
        foreign_parameter = module[0].bias
        optimizer = torch.optim.SGD(
            [tracked_parameter, untracked_parameter],
            lr=0.1,
        )
        tracked_parameter.grad = torch.ones_like(tracked_parameter)
        untracked_parameter.grad = torch.full_like(untracked_parameter, 2.0)
        foreign_parameter.grad = torch.full_like(foreign_parameter, 3.0)

        with (
            patch("torch.distributed.is_available", return_value=True),
            patch("torch.distributed.is_initialized", return_value=True),
            patch("torch.distributed.get_world_size", return_value=2),
            patch(
                "torch.distributed.all_gather_object",
                side_effect=lambda collected, manifest: collected.__setitem__(
                    slice(None), [manifest, manifest]
                ),
            ),
            patch("torch.distributed.all_reduce") as all_reduce,
        ):
            PostWrapGradientReducer.average(
                module,
                optimizer,
                {id(tracked_parameter), id(foreign_parameter)},
            )

        self.assertEqual(all_reduce.call_count, 2)
        torch.testing.assert_close(
            tracked_parameter.grad,
            torch.full_like(tracked_parameter, 0.5),
        )
        torch.testing.assert_close(
            untracked_parameter.grad,
            torch.full_like(untracked_parameter, 2.0),
        )
        torch.testing.assert_close(
            foreign_parameter.grad,
            torch.full_like(foreign_parameter, 3.0),
        )


@unittest.skipUnless(
    torch.distributed.is_available() and torch.distributed.is_gloo_available(),
    "gloo process group support is required",
)
class TestRealPostWrapSync(NeuronTestCase):
    @pytest.mark.training
    def test_callback_averages_only_post_wrap_parameters(self) -> None:
        config = NeuronClusterConfig(
            x_axis_total_neurons=2,
            y_axis_total_neurons=1,
            z_axis_total_neurons=1,
            initial_x_axis_total_neurons=1,
            initial_y_axis_total_neurons=1,
            initial_z_axis_total_neurons=1,
            max_steps=1,
            growth_threshold=None,
            neuron_config=self.full_sampler_neuron_config(),
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            init_file = os.path.join(temporary_directory, "process_group_init")
            torch.multiprocessing.spawn(
                _real_post_wrap_sync_worker,
                args=(2, init_file, config),
                nprocs=2,
                join=True,
            )
