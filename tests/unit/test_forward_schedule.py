import copy
import unittest
from collections.abc import Callable
from contextlib import nullcontext

import torch

from emperor.augmentations.adaptive_parameters import (
    ExponentialDecayConfig,
    LinearDecayConfig,
    MultiplicativeDecayConfig,
)
from emperor.augmentations.adaptive_parameters._decay.base import DecayAbstract
from emperor.layers._options import LayerNormPositionOptions, NormalizationOptions
from emperor.nn import ForwardSchedule, ForwardScheduleCounterOptions


def decay_policy(config_type=ExponentialDecayConfig, warmup=0):
    policy = config_type(decay_rate=0.1, decay_warmup_batches=warmup).build()
    assert isinstance(policy, DecayAbstract)
    return policy


class ForwardScheduleTests(unittest.TestCase):
    def test_partitioned_calls_advance_only_per_example_schedules_in_order(self):
        image = decay_policy()
        block = decay_policy()
        counter = ForwardScheduleCounterOptions.DECAY_STEP
        with ForwardSchedule.grouped_calls(ordered=frozenset({image})) as group:
            for step in (0, 1, 2):
                with group():
                    self.assertEqual(image.schedule.value(counter).item(), step)
                    self.assertEqual(block.schedule.value(counter).item(), 0)
                    image(torch.ones(1))
                    block(torch.ones(1))
        self.assertEqual(image.decay_step.item(), 3)
        self.assertEqual(block.decay_step.item(), 1)

    def test_subgroups_replay_the_parent_counter_in_its_buffer_dtype(self) -> None:
        module = torch.nn.Module()
        counter = ForwardScheduleCounterOptions.DECAY_STEP
        module.register_buffer(counter.value, torch.zeros(1, dtype=torch.float64))
        schedule = ForwardSchedule(module)

        with ForwardSchedule.grouped_calls() as group:
            with group():
                schedule.set_value(counter, 3)
                self.assertEqual(schedule.value(counter).dtype, torch.float64)
                with ForwardSchedule.grouped_calls() as subgroup:
                    for progress in (7, 5):
                        with subgroup():
                            self.assertEqual(schedule.value(counter).item(), 3)
                            schedule.set_value(counter, progress)
                self.assertEqual(schedule.value(counter).item(), 7)
            with group():
                self.assertEqual(schedule.value(counter).item(), 0)
        self.assertEqual(schedule.value(counter).item(), 7)

    def test_recurrent_reads_stay_fixed_and_commit_the_greatest_update(self) -> None:
        policy = decay_policy()
        schedule = policy.schedule
        counter = ForwardScheduleCounterOptions.DECAY_STEP
        schedule.set_value(counter, 2)
        with ForwardSchedule.once_per_recurrent_run():
            self.assertEqual(schedule.run_value(counter).item(), 2)
            schedule.set_value(counter, 3)
            schedule.set_run_value(counter, 9)
            with ForwardSchedule.once_per_recurrent_run():
                self.assertEqual(schedule.value(counter).item(), 3)
                self.assertEqual(schedule.run_value(counter).item(), 2)
                schedule.set_run_value(counter, 5)
        self.assertEqual(schedule.value(counter).item(), 9)

    def test_freezing_and_preservation_without_deferred_counters(self) -> None:
        schedule = decay_policy().schedule
        counter = ForwardScheduleCounterOptions.DECAY_STEP
        schedule.set_value(counter, 4)
        with ForwardSchedule.preserve_updates():
            with ForwardSchedule.freeze():
                schedule.set_value(counter, 9)
                self.assertEqual(schedule.value(counter).item(), 4)
            schedule.set_value(counter, 5)
        # An immediate buffer update is not a pending group or recurrent update.
        self.assertEqual(schedule.value(counter).item(), 5)

    def test_failed_nested_provisional_work_restores_group_and_run_progress(self):
        policy = decay_policy()
        schedule = policy.schedule
        warmup = ForwardScheduleCounterOptions.WARMUP_STEP
        decay = ForwardScheduleCounterOptions.DECAY_STEP
        with ForwardSchedule.grouped_calls() as group:
            with group(), ForwardSchedule.once_per_recurrent_run():
                schedule.set_value(warmup, 3)
                schedule.set_run_value(decay, 4)
                with self.assertRaisesRegex(RuntimeError, "discard"):
                    with ForwardSchedule.preserve_updates():
                        schedule.set_value(warmup, 20)
                        schedule.set_run_value(decay, 30)
                        with ForwardSchedule.preserve_updates():
                            schedule.set_value(warmup, 50)
                            schedule.set_run_value(decay, 60)
                        self.assertEqual(schedule.value(warmup).item(), 20)
                        raise RuntimeError("discard")
                self.assertEqual(schedule.value(warmup).item(), 3)
                self.assertEqual(schedule.run_value(decay).item(), 0)
            with group():
                self.assertEqual(schedule.value(warmup).item(), 0)
                schedule.set_value(warmup, 2)
                schedule.set_value(decay, 1)
        self.assertEqual(policy.warmup_step.item(), 3)
        self.assertEqual(policy.decay_step.item(), 4)

    def test_bound_schedule_follows_copied_owner_and_replaced_buffers(self):
        policy = decay_policy()
        counter = ForwardScheduleCounterOptions.DECAY_STEP
        policy.schedule.set_value(counter, 2)
        restored = copy.deepcopy(policy).to(dtype=torch.float64)
        restored.schedule.set_value(counter, 5)

        self.assertEqual(policy.schedule.value(counter).item(), 2)
        self.assertEqual(restored.schedule.value(counter).item(), 5)
        self.assertEqual(restored.schedule.value(counter).dtype, torch.float64)
        self.assertEqual(set(restored.state_dict()), {"warmup_step", "decay_step"})
        replacement = torch.tensor([7.0], dtype=torch.float64)
        restored.decay_step = replacement
        restored.schedule.set_value(counter, 8)
        torch.testing.assert_close(
            replacement, torch.tensor([8.0], dtype=torch.float64)
        )
        self.assertEqual(policy.schedule.value(counter).item(), 2)

    def test_counter_access_requires_enum_members_in_every_context(self):
        policy = decay_policy()
        accesses: list[tuple[Callable[..., object], tuple[int, ...]]] = [
            (policy.schedule.value, ()),
            (policy.schedule.set_value, (1,)),
            (policy.schedule.run_value, ()),
            (policy.schedule.set_run_value, (1,)),
        ]
        for context in (
            nullcontext,
            ForwardSchedule.once_per_recurrent_run,
            ForwardSchedule.freeze,
        ):
            with context():
                for counter in ("decay_step", ExponentialDecayConfig):
                    for access, arguments in accesses:
                        with self.subTest(
                            context=context.__name__,
                            counter=counter,
                            access=access.__name__,
                        ):
                            with self.assertRaisesRegex(
                                TypeError, "ForwardScheduleCounterOptions"
                            ):
                                access(counter, *arguments)
        self.assertEqual(policy.decay_step.item(), 0)

    def test_counter_options_preserve_buffer_names_and_grouped_run_updates(self):
        module = torch.nn.Module()
        module.schedule = ForwardSchedule(module)
        counters = (
            (ForwardScheduleCounterOptions.WARMUP_STEP, "warmup_step"),
            (ForwardScheduleCounterOptions.DECAY_STEP, "decay_step"),
            (
                ForwardScheduleCounterOptions.FORWARD_CALL_PROGRESS,
                "forward_call_progress",
            ),
        )
        for counter, buffer_name in counters:
            module.register_buffer(buffer_name, torch.zeros(1))
            module.schedule.set_value(counter, 2)

        with ForwardSchedule.grouped_calls() as group:
            for _ in range(2):
                with group(), ForwardSchedule.once_per_recurrent_run():
                    for counter, _ in counters:
                        self.assertEqual(module.schedule.run_value(counter).item(), 2)
                        module.schedule.set_run_value(counter, 3)
                        self.assertEqual(module.schedule.run_value(counter).item(), 2)

        self.assertEqual(set(module.state_dict()), {name for _, name in counters})
        for counter, buffer_name in counters:
            self.assertEqual(module.schedule.value(counter).item(), 3)
            self.assertEqual(module.state_dict()[buffer_name].item(), 3)

    def test_groups_replay_native_calls_and_commit_only_one_progression(self):
        for option in (
            ExponentialDecayConfig,
            LinearDecayConfig,
            MultiplicativeDecayConfig,
        ):
            with self.subTest(schedule=option):
                schedule = decay_policy(option, warmup=1)
                reference = decay_policy(option, warmup=1)
                parameter = torch.ones(2, requires_grad=True)
                expected = [reference(parameter) for _ in range(3)]
                outputs = []
                with ForwardSchedule.grouped_calls() as group:
                    for _ in range(4):
                        with group():
                            actual = [schedule(parameter) for _ in range(3)]
                            for value, target in zip(actual, expected, strict=False):
                                torch.testing.assert_close(value, target)
                            outputs.extend(actual)
                self.assertEqual(schedule.warmup_step.item(), 1)
                self.assertEqual(schedule.decay_step.item(), 2)
                self.assertLess(outputs[-1][0].item(), 1)
                sum(value.sum() for value in outputs).backward()
                self.assertTrue(torch.isfinite(parameter.grad).all())
                restored = decay_policy(option, warmup=1)
                restored.load_state_dict(schedule.state_dict(), strict=True)
                torch.testing.assert_close(restored(parameter), schedule(parameter))

    def test_failed_empty_and_eval_groups_do_not_advance_decay(self):
        schedule = decay_policy()
        with self.assertRaisesRegex(RuntimeError, "failure"):
            with ForwardSchedule.grouped_calls() as group:
                with group():
                    schedule(torch.ones(1))
                raise RuntimeError("failure")
        self.assertEqual(schedule.decay_step.item(), 0)
        with ForwardSchedule.grouped_calls():
            pass
        schedule.eval()
        with ForwardSchedule.grouped_calls() as group:
            with group():
                schedule(torch.ones(1))
        self.assertEqual(schedule.decay_step.item(), 0)
        schedule.train()
        schedule(torch.ones(1))
        self.assertEqual(schedule.decay_step.item(), 1)

    def test_nested_groups_and_uneven_expert_invocations(self):
        schedule, expert = decay_policy(), decay_policy()
        with ForwardSchedule.grouped_calls() as group:
            for calls in (1, 3, 2):
                with group():
                    schedule(torch.ones(1))
                    with ForwardSchedule.grouped_calls() as subgroup:
                        for _ in range(2):
                            with subgroup():
                                for _ in range(calls):
                                    expert(torch.ones(1))
        self.assertEqual(schedule.decay_step.item(), 1)
        self.assertEqual(expert.decay_step.item(), 3)

    def test_frozen_context_preserves_counters_and_restores_after_failure(self):
        schedule = decay_policy()
        with self.assertRaisesRegex(RuntimeError, "failure"):
            with ForwardSchedule.freeze():
                with ForwardSchedule.grouped_calls() as group:
                    with group():
                        schedule(torch.ones(1))
                raise RuntimeError("failure")
        self.assertEqual(schedule.decay_step.item(), 0)
        schedule(torch.ones(1))
        self.assertEqual(schedule.decay_step.item(), 1)

    def test_recurrent_adaptive_decay_uses_one_factor_per_run(self):
        from emperor.layers import LayerState, RecurrentLayerConfig
        from tests.support.hierarchical_embedding import adaptive_stack

        block = adaptive_stack(2, 2)
        decay = block.layer_config.layer_model_config.adaptive_augmentation_config.bias_config
        decay.decay_config = ExponentialDecayConfig(0.2)
        config = RecurrentLayerConfig(
            recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
            recurrent_normalization=NormalizationOptions.LAYER_NORM,
            input_dim=2,
            output_dim=2,
            max_steps=4,
            initial_iterations=4,
            iteration_increment=1,
            forward_calls_before_iteration_increment=1,
            no_gradient_transition_count=0,
            gradient_transition_count=None,
            block_config=block,
        )
        for nested in (False, True):
            with self.subTest(nested=nested):
                active_config = config
                if nested:
                    active_config = RecurrentLayerConfig(
                        recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
                        recurrent_normalization=NormalizationOptions.LAYER_NORM,
                        input_dim=2,
                        output_dim=2,
                        max_steps=2,
                        initial_iterations=2,
                        iteration_increment=1,
                        forward_calls_before_iteration_increment=1,
                        no_gradient_transition_count=0,
                        gradient_transition_count=None,
                        block_config=config,
                    )
                model = active_config.build().train()
                with torch.no_grad():
                    for parameter in model.parameters():
                        parameter.fill_(0.1)
                policy = next(
                    module
                    for module in model.modules()
                    if isinstance(module, DecayAbstract)
                )
                policy.decay_step.fill_(2)
                factors = []
                handle = policy.register_forward_hook(
                    lambda module, args, output, factors=factors: factors.append(
                        (output / args[0]).detach()
                    )
                )
                for progress in (2, 3):
                    factors.clear()
                    output = model(LayerState(hidden=torch.ones(1, 2)))
                    self.assertEqual(len(factors), 8 if nested else 4)
                    for factor in factors:
                        torch.testing.assert_close(
                            factor,
                            torch.full_like(
                                factor, torch.exp(torch.tensor(-0.2 * progress))
                            ),
                        )
                    self.assertEqual(policy.decay_step.item(), progress + 1)
                    output.hidden.sum().backward()
                    self.assertTrue(
                        all(
                            torch.isfinite(p.grad).all()
                            for p in model.parameters()
                            if p.grad is not None
                        )
                    )
                handle.remove()

    def test_recurrent_scope_warmup_and_decay_are_independent_of_length_groups(self):
        for option in (
            ExponentialDecayConfig,
            LinearDecayConfig,
            MultiplicativeDecayConfig,
        ):
            with self.subTest(schedule=option):
                policy = decay_policy(option, warmup=1)
                reference = decay_policy(option, warmup=1)
                for run in range(3):
                    expected = reference(torch.ones(2))
                    with ForwardSchedule.grouped_calls() as group:
                        for _ in range(3):
                            with group(), ForwardSchedule.once_per_recurrent_run():
                                for _ in range(5):
                                    with ForwardSchedule.once_per_recurrent_run():
                                        torch.testing.assert_close(
                                            policy(torch.ones(2)), expected
                                        )
                    self.assertEqual(policy.warmup_step.item(), 1)
                    self.assertEqual(policy.decay_step.item(), max(0, run))
                restored = decay_policy(option, warmup=1)
                restored.load_state_dict(policy.state_dict(), strict=True)
                torch.testing.assert_close(
                    restored(torch.ones(2)), reference(torch.ones(2))
                )

    def test_failed_recurrence_discards_decay_and_restores_scope(self):
        from emperor.layers import LayerState, RecurrentLayerConfig
        from tests.support.hierarchical_embedding import adaptive_stack

        block = adaptive_stack(2, 2)
        decay = block.layer_config.layer_model_config.adaptive_augmentation_config.bias_config
        decay.decay_config = LinearDecayConfig(0.1)
        model = RecurrentLayerConfig(
            recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
            recurrent_normalization=NormalizationOptions.LAYER_NORM,
            input_dim=2,
            output_dim=2,
            max_steps=3,
            initial_iterations=3,
            iteration_increment=1,
            forward_calls_before_iteration_increment=1,
            block_config=block,
        ).build()
        policy = next(
            module for module in model.modules() if isinstance(module, DecayAbstract)
        )

        def fail(module, args, output):
            raise RuntimeError("recurrent failure")

        hook = policy.register_forward_hook(fail)
        with self.assertRaisesRegex(RuntimeError, "recurrent failure"):
            model(LayerState(hidden=torch.ones(1, 2)))
        self.assertEqual(policy.decay_step.item(), 0)
        hook.remove()
        model(LayerState(hidden=torch.ones(1, 2)))
        self.assertEqual(policy.decay_step.item(), 1)
        model.eval()
        model(LayerState(hidden=torch.ones(1, 2)))
        self.assertEqual(policy.decay_step.item(), 1)

    def test_provisional_branch_rolls_back_deferred_decay_updates(self):
        from emperor.layers._composition.recurrent.runtime.runtime_state import (
            RecurrentRuntimeStateGuard,
        )

        committed, provisional = decay_policy(), decay_policy()
        modules = torch.nn.ModuleList([committed, provisional])
        guard = RecurrentRuntimeStateGuard()
        with ForwardSchedule.grouped_calls() as group:
            with group(), ForwardSchedule.once_per_recurrent_run():
                committed(torch.ones(2))
                with guard.isolate_provisional_branch(modules):
                    committed(torch.ones(2))
                    provisional(torch.ones(2))
                committed(torch.ones(2))
        self.assertEqual(committed.decay_step.item(), 1)
        self.assertEqual(provisional.decay_step.item(), 0)
