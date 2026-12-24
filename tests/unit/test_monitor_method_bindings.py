from collections.abc import Callable
from functools import partial
from inspect import signature
from unittest import TestCase

from emperor.monitoring import MonitorMethodBindings


class _Layer:
    def forward(self, value: int) -> int:
        return value + 1


class MonitorMethodBindingsTests(TestCase):
    def setUp(self) -> None:
        self.observed: list[int] = []

    def observe(self, original: Callable[..., int], value: int) -> int:
        result = original(value=value)
        self.observed.append(result)
        return result

    def test_deferred_publication_is_local_to_the_owner_and_registration(self):
        first, second = _Layer(), _Layer()
        outer = MonitorMethodBindings(first)
        inner = MonitorMethodBindings(second)
        outer.observe("forward", self.observe)
        inner.observe("forward", self.observe)
        published = []
        with MonitorMethodBindings.defer_observations(first):
            pending = outer.pending_observation(lambda: partial(published.append, 1))
            self.assertIsNone(inner.pending_observation(lambda: self.fail))
            with MonitorMethodBindings.defer_observations(second):
                inner.pending_observation(lambda: partial(published.append, 2))
                self.assertEqual(published, [])
            self.assertEqual(published, [2])
            self.assertIs(outer.pending_observation(lambda: self.fail), pending)
        self.assertEqual(published, [2, 1])
        with MonitorMethodBindings.defer_observations(first):
            outer.pending_observation(lambda: self.fail)
            outer.restore()
        inner.restore()

    def test_a_delegated_forward_keeps_its_own_subscriptions(self) -> None:
        inner = _Layer()
        outer = _Layer()
        first = MonitorMethodBindings(inner)
        first.observe("forward", self.observe)
        delegated = inner.forward
        vars(outer)["forward"] = delegated
        second = MonitorMethodBindings(outer)
        second.observe("forward", self.observe)

        self.assertEqual(outer.forward(1), 2)
        self.assertEqual(inner.forward(2), 3)
        first.restore()
        self.assertEqual(outer.forward(3), 4)
        second.restore()
        self.assertIs(outer.forward, delegated)
        self.assertEqual(outer.forward(4), 5)
        self.assertEqual(self.observed, [2, 2, 3, 4])

    def test_removing_the_inner_observer_keeps_outer_observers_active(self) -> None:
        layer = _Layer()
        original = layer.forward
        first = MonitorMethodBindings(layer)
        middle = MonitorMethodBindings(layer)
        last = MonitorMethodBindings(layer)
        first.observe("forward", self.observe)
        middle.observe("forward", self.observe)
        last.observe("forward", self.observe)
        middle.restore()
        self.assertEqual(layer.forward(value=0), 1)
        first.restore()
        self.assertEqual(signature(layer.forward), signature(original))
        self.assertEqual(layer.forward(value=1), 2)
        last.restore()
        self.assertNotIn("forward", vars(layer))
        self.assertEqual(layer.forward(value=2), 3)
        self.assertEqual(self.observed, [1, 1, 2])

    def test_cleanup_respects_an_independent_replacement(self) -> None:
        layer = _Layer()
        bindings = MonitorMethodBindings(layer)
        bindings.observe("forward", self.observe)
        replacement = _Layer().forward
        vars(layer)["forward"] = replacement
        bindings.restore()
        self.assertIs(layer.forward, replacement)

    def test_nested_monitors_restore_local_overrides_in_reverse_order(self) -> None:
        layer = _Layer()
        original = layer.forward
        first = MonitorMethodBindings(layer)
        second = MonitorMethodBindings(layer)
        first.observe("forward", self.observe)
        outer = layer.forward
        second.observe("forward", self.observe)
        self.assertEqual(signature(layer.forward), signature(original))
        self.assertEqual(layer.forward(value=3), 4)
        second.restore()
        self.assertIs(layer.forward, outer)
        self.assertEqual(layer.forward(value=4), 5)
        first.restore()
        first.restore()
        self.assertNotIn("forward", vars(layer))
        self.assertEqual(layer.forward(value=5), 6)
        self.assertEqual(self.observed, [4, 4, 5])

    def test_duplicate_registration_cannot_lose_the_original_binding(self) -> None:
        layer = _Layer()
        bindings = MonitorMethodBindings(layer)
        bindings.observe("forward", self.observe)
        with self.assertRaisesRegex(ValueError, "forward"):
            bindings.observe("forward", self.observe)
        self.assertEqual(bindings.names, ("forward",))
        bindings.restore()
        self.assertEqual(bindings.names, ())
        self.assertNotIn("forward", vars(layer))

    def test_explicit_instance_method_survives_the_last_removal(self) -> None:
        layer = _Layer()
        local = _Layer().forward
        vars(layer)["forward"] = local
        bindings = MonitorMethodBindings(layer)
        bindings.observe("forward", self.observe)
        self.assertEqual(layer.forward(value=3), 4)
        bindings.restore()
        self.assertIs(layer.forward, local)
        self.assertEqual(self.observed, [4])
