import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from emperor.neuron import NeuronCluster, NeuronClusterMonitorCallback


def _cluster_stub() -> NeuronCluster:
    cluster = NeuronCluster.__new__(NeuronCluster)
    nn.Module.__init__(cluster)
    cluster.beam_width = 1
    cluster.cluster = nn.ModuleDict()
    cluster.x_axis_total_neurons = 1
    cluster.y_axis_total_neurons = 1
    cluster.z_axis_total_neurons = 1
    cluster.growth_threshold = None
    cluster.pruning_threshold = None
    return cluster


class _ClusterHost(nn.Module):
    def __init__(self, **clusters: NeuronCluster) -> None:
        super().__init__()
        for name, cluster in clusters.items():
            self.add_module(name, cluster)
        self.global_step = 0
        self.logger = None


class TestNeuronMonitorOwnership(unittest.TestCase):
    def test_conflict_during_growth_leaves_bindings_ready_for_retry(self):
        outer, new, busy = _cluster_stub(), _cluster_stub(), _cluster_stub()
        host = _ClusterHost(grid=outer)
        callback = NeuronClusterMonitorCallback()
        callback.on_fit_start(None, host)
        self.addCleanup(callback.on_fit_end, None, host)
        wrapper = outer.forward
        history = callback._survival_history["grid"]
        outer.cluster["new"] = new
        outer.cluster["busy"] = busy
        other = NeuronClusterMonitorCallback()
        owner = _ClusterHost(grid=busy)
        other.on_fit_start(None, owner)
        self.addCleanup(other.on_fit_end, None, owner)

        with self.assertRaisesRegex(RuntimeError, "already monitored"):
            callback.on_train_batch_end(None, host, None, None, 0)
        self.assertIs(outer.forward, wrapper)
        self.assertNotIn("forward", vars(new))
        self.assertIs(vars(busy)[callback._OWNER_ATTRIBUTE], other)
        other.on_fit_end(None, owner)
        callback.on_train_batch_end(None, host, None, None, 0)
        self.assertIs(callback._survival_history["grid"], history)
        self.assertEqual(callback._pending_growth_events["grid"], 2)
        self.assertIs(vars(busy)[callback._OWNER_ATTRIBUTE], callback)
        self.assertEqual(len(callback._forward_replacements), 3)

    def test_pruning_preserves_a_forward_installed_after_the_monitor(self):
        outer, child = _cluster_stub(), _cluster_stub()
        outer.cluster["site"] = child
        host = _ClusterHost(grid=outer)
        callback = NeuronClusterMonitorCallback()
        callback.on_fit_start(None, host)
        self.addCleanup(callback.on_fit_end, None, host)

        def custom_forward(input):
            return input

        child.forward = custom_forward
        del outer.cluster["site"]
        callback.on_train_batch_end(None, host, None, None, 0)
        self.assertIs(child.forward, custom_forward)
        self.assertNotIn(callback._OWNER_ATTRIBUTE, vars(child))

    def test_second_monitor_cannot_replace_an_existing_wrapper(self) -> None:
        cluster = _cluster_stub()
        host = _ClusterHost(cluster=cluster)
        first = NeuronClusterMonitorCallback()
        second = NeuronClusterMonitorCallback()
        original_forward = cluster.forward

        first.on_fit_start(trainer=None, pl_module=host)
        first_wrapper = cluster.forward
        with self.assertRaisesRegex(RuntimeError, "already monitored"):
            second.on_fit_start(trainer=None, pl_module=host)

        self.assertIs(cluster.forward, first_wrapper)
        second.on_fit_end(trainer=None, pl_module=host)
        self.assertIs(cluster.forward, first_wrapper)
        first.on_fit_end(trainer=None, pl_module=host)
        self.assertEqual(cluster.forward, original_forward)
        self.assertNotIn(first._OWNER_ATTRIBUTE, cluster.__dict__)

    def test_partial_setup_failure_restores_previously_wrapped_clusters(self) -> None:
        first_cluster = _cluster_stub()
        second_cluster = _cluster_stub()
        host = _ClusterHost(first=first_cluster, second=second_cluster)
        callback = NeuronClusterMonitorCallback()
        foreign_owner = object()
        second_cluster.__dict__[callback._OWNER_ATTRIBUTE] = foreign_owner

        with self.assertRaisesRegex(RuntimeError, "already monitored"):
            callback.on_fit_start(trainer=None, pl_module=host)

        self.assertNotIn("forward", first_cluster.__dict__)
        self.assertNotIn(callback._OWNER_ATTRIBUTE, first_cluster.__dict__)
        self.assertIs(
            second_cluster.__dict__[callback._OWNER_ATTRIBUTE],
            foreign_owner,
        )


class TestNeuronMonitorForwardInterface(unittest.TestCase):
    def test_wrapper_preserves_the_public_input_keyword(self) -> None:
        cluster = _cluster_stub()

        def instance_forward(input, return_trace=False):
            del return_trace
            return input, input.new_zeros(())

        cluster.forward = instance_forward
        host = _ClusterHost(cluster=cluster)
        host.eval()
        callback = NeuronClusterMonitorCallback()
        callback.on_fit_start(trainer=None, pl_module=host)
        input_batch = torch.ones(2, 3)

        try:
            output, auxiliary_loss = cluster(input=input_batch)
        finally:
            callback.on_fit_end(trainer=None, pl_module=host)

        self.assertIs(output, input_batch)
        torch.testing.assert_close(auxiliary_loss, torch.zeros(()))


class TestNeuronMonitorStepCadence(unittest.TestCase):
    def test_resumed_fit_captures_and_emits_each_completed_step_once(self) -> None:
        cluster = _cluster_stub()

        def instance_forward(input, return_trace=False):
            auxiliary_loss = input.new_zeros(())
            if return_trace:
                return input, auxiliary_loss, SimpleNamespace()
            return input, auxiliary_loss

        cluster.forward = instance_forward
        host = _ClusterHost(cluster=cluster)
        host.global_step = 6
        callback = NeuronClusterMonitorCallback(log_every_n_steps=3)
        callback.on_fit_start(trainer=None, pl_module=host)
        tracked_contexts = []

        try:
            with (
                patch(
                    "emperor.neuron._monitoring.callback."
                    "NeuronDiagnostics.calculate_route",
                    return_value=None,
                ),
                patch(
                    "emperor.neuron._monitoring.callback."
                    "NeuronDiagnostics.calculate_entry_routing",
                    return_value=None,
                ),
                patch.object(
                    callback,
                    "_NeuronClusterMonitorCallback__track_neuron_cluster_diagnostics",
                    side_effect=tracked_contexts.append,
                ),
            ):
                callback.on_train_batch_end(None, host, None, None, 5)
                host.global_step = 8
                cluster(torch.ones(2, 3))
                self.assertEqual(callback._latest_observation_steps["cluster"], 9)

                host.global_step = 9
                callback.on_train_batch_end(None, host, None, None, 8)
                callback.on_train_batch_end(None, host, None, None, 8)
        finally:
            callback.on_fit_end(trainer=None, pl_module=host)

        self.assertEqual(len(tracked_contexts), 1)
        self.assertIsNotNone(tracked_contexts[0].observation)


class TestNeuronMonitorTopologyEvents(unittest.TestCase):
    def test_replacing_site_under_same_name_retires_nested_observations(self):
        outer, old, new = _cluster_stub(), _cluster_stub(), _cluster_stub()
        outer.cluster["site"] = old
        host = _ClusterHost(grid=outer)
        callback = NeuronClusterMonitorCallback()
        callback.on_fit_start(None, host)
        self.addCleanup(callback.on_fit_end, None, host)
        name = "grid.cluster.site"
        previous = callback._survival_history[name]
        previous.append(torch.ones(1))
        callback._latest_observation_steps[name] = 100
        outer.cluster["site"] = new
        callback.on_train_batch_end(None, host, None, None, 0)
        self.assertNotIn("forward", vars(old))
        self.assertNotIn(callback._OWNER_ATTRIBUTE, vars(old))
        self.assertIs(vars(new)[callback._OWNER_ATTRIBUTE], callback)
        self.assertNotIn(name, callback._latest_observation_steps)
        self.assertIsNot(callback._survival_history[name], previous)
        self.assertFalse(callback._survival_history[name])
        self.assertEqual(callback._pending_growth_events["grid"], 0)
        self.assertEqual(callback._pending_pruning_events["grid"], 0)

    def test_surviving_nested_alias_keeps_its_wrapper_and_history(self):
        outer, child = _cluster_stub(), _cluster_stub()

        def custom_forward(input, return_trace=False):
            output = (input, input.new_zeros(()))
            return (*output, SimpleNamespace()) if return_trace else output

        child.forward = custom_forward
        outer.cluster["one"] = outer.cluster["two"] = child
        host = _ClusterHost(grid=outer)
        callback = NeuronClusterMonitorCallback(log_every_n_steps=1)
        callback.on_fit_start(None, host)
        self.addCleanup(callback.on_fit_end, None, host)
        wrapper = child.forward
        name = "grid.cluster.one"
        history = callback._survival_history[name]
        history.append(torch.ones(1))
        child(torch.ones(1))
        self.assertEqual(callback._latest_observation_steps, {name: 1})
        del outer.cluster["one"]
        callback.on_train_batch_end(None, host, None, None, 0)
        self.assertIs(child.forward, wrapper)
        self.assertNotIn(name, callback._survival_history)
        self.assertIs(callback._survival_history["grid.cluster.two"], history)
        self.assertEqual(len(callback._forward_replacements), 2)
        self.assertEqual(callback._latest_observation_steps, {"grid.cluster.two": 1})
        host.global_step = 1
        child(torch.ones(1))
        self.assertEqual(callback._latest_observation_steps, {"grid.cluster.two": 2})

    def test_changes_between_emissions_are_accumulated(self) -> None:
        cluster = _cluster_stub()
        cluster.cluster["a"] = nn.Identity()
        host = _ClusterHost(cluster=cluster)
        callback = NeuronClusterMonitorCallback(log_every_n_steps=3)
        callback.on_fit_start(trainer=None, pl_module=host)
        tracked_contexts = []

        try:
            with (
                patch.object(host, "named_modules", side_effect=AssertionError),
                patch.object(
                    callback,
                    "_NeuronClusterMonitorCallback__track_neuron_cluster_diagnostics",
                    side_effect=tracked_contexts.append,
                ),
            ):
                cluster.cluster["b"] = nn.Identity()
                host.global_step = 1
                callback.on_train_batch_end(None, host, None, None, 0)

                del cluster.cluster["a"]
                cluster.cluster["c"] = nn.Identity()
                host.global_step = 2
                callback.on_train_batch_end(None, host, None, None, 1)

                host.global_step = 3
                callback.on_train_batch_end(None, host, None, None, 2)
        finally:
            callback.on_fit_end(trainer=None, pl_module=host)

        self.assertEqual(len(tracked_contexts), 1)
        self.assertEqual(tracked_contexts[0].growth_events, 2.0)
        self.assertEqual(tracked_contexts[0].pruning_events, 1.0)
