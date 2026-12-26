import copy

import torch
from torch import nn

from emperor.halting import HaltingHiddenStateModeOptions, SoftHaltingConfig
from emperor.layers import LayerState
from unit import test_neuron as neuron_fixtures
from unit.test_neuron import NeuronTestCase, ScriptedSampler, ScriptedTerminal


class ScalingNeuron(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(2.0, dtype=torch.float64))
        self.terminal = ScriptedTerminal([[1, 1, 1]])
        self.inputs = []

    def process_signal_state(self, hidden):
        self.inputs.append(hidden.detach().clone())
        return LayerState(hidden * self.scale)

    def route_signal(self, hidden):
        return (
            hidden.new_ones((hidden.shape[0], 1)),
            self.terminal.neuron_connections.unsqueeze(0).expand(
                hidden.shape[0], -1, -1
            ),
            hidden.new_zeros(()),
        )


class TestNeuronAccumulatedHalting(NeuronTestCase):
    @staticmethod
    def soft_config(config):
        return SoftHaltingConfig(
            **{name: getattr(config, name) for name in config.__dataclass_fields__}
        )

    def halting_cluster(self, config, beam_width=1, max_steps=2):
        cluster = (
            neuron_fixtures.TestNeuronCluster.scripted_cluster(
                self,
                max_steps=max_steps,
                halting_model=config.build(),
                input_dim=1,
                x_axis_total_neurons=1,
                beam_width=beam_width,
            )
            .double()
            .eval()
        )
        cluster.entry_sampler = ScriptedSampler(indices=[0], probabilities=[1.0])
        cluster.cluster = nn.ModuleDict({"neuron_1_1_1": ScalingNeuron()})
        return cluster

    def test_soft_raw_continuation_preserves_existing_raw_inputs(self):
        config = self.soft_config(self.halting_config(input_dim=1))
        cluster = self.halting_cluster(config)
        source = torch.ones(1, 1, dtype=torch.float64, requires_grad=True)
        output, _ = cluster(source)
        torch.testing.assert_close(
            torch.cat(cluster.cluster["neuron_1_1_1"].inputs),
            source.new_tensor([[1.0], [2.0], [4.0]]),
        )
        torch.testing.assert_close(output, source.new_tensor([[4.0]]))

    def test_ponder_mean_and_gate_gradient_are_independent_of_row_count(self):
        cases = (
            (False, torch.float16, 1.0, 65_536),
            (False, torch.float16, 128.0, 1_024),
            (False, torch.float32, 1e38, 16),
            (False, torch.float64, 5e307, 16),
            (True, torch.float16, 1.0, 131_072),
            (True, torch.float16, 0.0, 131_072),
        )
        for soft, dtype, weight, rows in cases:
            with self.subTest(soft=soft, dtype=dtype, weight=weight, rows=rows):
                self._check_ponder(soft, dtype, weight, rows)

    def test_ponder_gradient_stays_finite_when_weight_times_step_overflows(self):
        for soft in (False, True):
            for dtype, weight in (
                (torch.float32, 2e38),
                (torch.float64, 1e308),
                (torch.float16, 74_000.0),
                (torch.bfloat16, 3.8e38),
                (torch.float32, 3.8e38),
            ):
                for halted in (False, True):
                    with self.subTest(
                        soft=soft, dtype=dtype, weight=weight, halted=halted
                    ):
                        self._check_ponder(soft, dtype, weight, 1, halted)

    def test_ponder_autocast_keeps_each_callers_accumulation_dtype(self):
        config = self.halting_config(input_dim=1, threshold=0.999)
        config.ponder_cost_weight = 74_000.0
        cluster = self.halting_cluster(config, max_steps=1).float()
        model = cluster.halting_model
        source = torch.full((1, 1), 0.25)
        with torch.autocast("cpu", dtype=torch.float16):
            _, loss = cluster(source)
            first, _ = model.update_halting_state(None, source * 2)
            second, _ = model.update_halting_state(first, source * 4)
            _, direct_loss = model.finalize_weighted_accumulation(second, source * 4)

        # Neuron expands the initial float32 cost across rows. The direct
        # gate starts with a scalar and keeps the logits' lower precision.
        self.assertEqual(loss.dtype, torch.float32)
        self.assertEqual(second.raw_ponder_loss.dtype, torch.float16)
        self.assertEqual(direct_loss.dtype, torch.float16)
        (gate,) = model.parameters()
        for penalty in (loss, direct_loss.sum()):
            (gradient,) = torch.autograd.grad(penalty, gate)
            torch.testing.assert_close(
                gradient, source.new_tensor([[23_125.0, -23_125.0]]), atol=32, rtol=0
            )

    def test_half_weight_rounds_up_before_third_ponder_step(self):
        for soft in (False, True):
            with self.subTest(soft=soft):
                config = self.halting_config(input_dim=1, threshold=0.999)
                config.ponder_cost_weight = torch.finfo(torch.float16).max / 3
                if soft:
                    config = self.soft_config(config)
                cluster = self.halting_cluster(config, max_steps=2 + soft).half()
                source = torch.full((1, 1), 0.25, dtype=torch.float16)
                _, loss = cluster(source)
                (gradient,) = torch.autograd.grad(
                    loss, tuple(cluster.halting_model.parameters())
                )
                weight = config.ponder_cost_weight
                torch.testing.assert_close(loss, source.new_tensor(0.875 * weight))
                derivative = 0.53125 * weight
                torch.testing.assert_close(
                    gradient, source.new_tensor([[derivative, -derivative]])
                )

    def test_ponder_mean_fits_even_when_one_weighted_row_overflows(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                config = self.halting_config(input_dim=1, threshold=0.999)
                cluster = self.halting_cluster(config, max_steps=1).to(dtype)
                gate = next(cluster.halting_model.parameters())
                with torch.no_grad():
                    gate[:, 1].fill_(-2.5)
                source = torch.tensor([[0.0], [0.5]], dtype=dtype)
                _, unit_loss = cluster(source)
                (unit_gradient,) = torch.autograd.grad(unit_loss, gate)
                weight = 0.6 * torch.finfo(dtype).max
                cluster.halting_model.ponder_cost_weight = weight
                _, loss = cluster(source)
                (gradient,) = torch.autograd.grad(loss, gate)
                torch.testing.assert_close(loss, unit_loss * weight)
                # The small gradient is a difference of gate contributions.
                # Allow one rounding unit per visit at the original scale.
                torch.testing.assert_close(
                    gradient / weight,
                    unit_gradient,
                    rtol=0,
                    atol=2 * torch.finfo(dtype).eps,
                )

    def test_ponder_gradients_from_later_visits_fit_accumulated_mode(self):
        cases = (
            (False, 1, 0.999, -0.5, 2.0, 0.85),
            (False, 2, 0.91, 0.25, 1.25, 0.995),
            (False, 5, 0.995, -1.0, 3.75, 0.47),
            (False, 24, 0.99995, -1.0, 0.75, 0.55),
            (True, 3, 0.999, -0.5, 0.375, 0.98),
            (True, 5, 0.995, -0.5, 1.5, 0.49),
            (True, 5, 0.995, -1.5, 2.0, 0.216),
            (True, 8, 0.99995, -1.5, 3.0, 0.11),
        )
        for soft, hops, threshold, logit, value, fraction in cases:
            for dtype in (torch.float32, torch.float64):
                with self.subTest(soft=soft, hops=hops, dtype=dtype, value=value):
                    cluster = self._accumulated_cluster(
                        soft, hops, threshold, logit
                    ).to(dtype)
                    source = torch.tensor([[value]], dtype=dtype, requires_grad=True)
                    parameters = (source, *cluster.parameters())
                    _, unit_loss = cluster(source)
                    unit_gradients = torch.autograd.grad(unit_loss, parameters)
                    weight = torch.finfo(dtype).max * fraction
                    cluster.halting_model.ponder_cost_weight = weight
                    _, loss = cluster(source)
                    gradients = torch.autograd.grad(loss, parameters)
                    torch.testing.assert_close(loss, unit_loss * weight)
                    for actual, expected in zip(gradients, unit_gradients, strict=True):
                        torch.testing.assert_close(actual / weight, expected)

    def _accumulated_cluster(self, soft, hops, threshold, logit):
        config = self.halting_config(input_dim=1, threshold=threshold)
        config.hidden_state_mode = HaltingHiddenStateModeOptions.ACCUMULATED
        if soft:
            config = self.soft_config(config)
        cluster = self.halting_cluster(config, max_steps=hops)
        with torch.no_grad():
            cluster.cluster["neuron_1_1_1"].scale.fill_(1)
            gate = next(cluster.halting_model.parameters())
            gate[:, 1].fill_(logit)
        return cluster

    def test_extreme_ponder_gradients_match_double_precision(self):
        # Compare with double precision. Even at unit weight the two
        # log-softmax gradients can lose their symmetry after rounding.
        cases = (
            (False, 5, -1.0, 3.75, 0.47, (torch.float16, torch.bfloat16)),
            (True, 5, -1.5, 2.0, 0.216, (torch.float16, torch.bfloat16)),
            (True, 8, -1.5, 3.0, 0.11, (torch.float16, torch.bfloat16)),
            (True, 32, -1.5, 5.0, 0.02964, (torch.float32, torch.float64)),
            (True, 48, -1.0, 8.0, 0.01873, (torch.float32, torch.float64)),
        )
        for soft, hops, logit, value, fraction, dtypes in cases:
            cluster = self._accumulated_cluster(soft, hops, 0.995, logit)
            reference = torch.tensor([[value]], dtype=torch.float64, requires_grad=True)
            _, cost = cluster(reference)
            expected = torch.autograd.grad(cost, (reference, *cluster.parameters()))
            for dtype in dtypes:
                with self.subTest(soft=soft, hops=hops, dtype=dtype):
                    model = cluster.to(dtype)
                    source = reference.detach().to(dtype).requires_grad_()
                    weight = torch.finfo(dtype).max * fraction
                    model.halting_model.ponder_cost_weight = weight
                    _, loss = model(source)
                    gradients = torch.autograd.grad(loss, (source, *model.parameters()))
                    # The first two bounds cover up to eight rounded
                    # visits. The full-precision cases accumulate up to 48.
                    tolerance = {
                        torch.float16: 0.005,
                        torch.bfloat16: 0.03,
                        torch.float32: 5e-5,
                        torch.float64: 1e-12,
                    }[dtype]
                    for actual, unit in zip(
                        (loss, *gradients), (cost, *expected), strict=True
                    ):
                        torch.testing.assert_close(
                            actual.double() / weight,
                            unit,
                            rtol=tolerance,
                            atol=tolerance,
                        )

    def test_half_hidden_mean_keeps_gate_gradients_with_large_ponder_weight(self):
        for soft, derivative in ((False, -0.5), (True, 0.25)):
            with self.subTest(soft=soft):
                cluster = self._accumulated_cluster(soft, 1, 0.995, 0.0).half()
                gate = cluster.halting_model
                gate.ponder_cost_weight = 30_000.0
                source = torch.ones(65_536, 1, dtype=torch.float16)
                state, _ = gate.update_halting_state(None, source)
                _, hidden = gate.update_halting_state(state, 2 * source)
                (gradient,) = torch.autograd.grad(
                    hidden.mean(), tuple(gate.parameters())
                )
                torch.testing.assert_close(
                    gradient,
                    source.new_tensor([[derivative, -derivative]]),
                    rtol=0,
                    atol=0,
                )

    def _check_ponder(self, soft, dtype, weight, rows, halted=False):
        config = self.halting_config(input_dim=1, threshold=0.8 if halted else 0.999)
        config.ponder_cost_weight = weight
        if soft:
            config = self.soft_config(config)
        # Soft halting scores the previous hidden state one visit later.
        cluster = self.halting_cluster(config, max_steps=1 + soft + halted).to(dtype)
        source = torch.full((rows, 1), 0.25, dtype=dtype)
        output, loss = cluster(source)
        self.assertTrue(output.isfinite().all())
        gate = next(cluster.halting_model.parameters())
        (gradient,) = torch.autograd.grad(loss, gate)

        # Zero logits spend 1/2, 1/4, 1/8 at inputs 1/2, 1 and 2. At
        # threshold the third break replaces the second step's remainder.
        expected_loss = (0.5 if halted else 0.75) * weight
        derivative = (-0.125 if halted else 0.3125) * weight
        torch.testing.assert_close(loss, source.new_tensor(expected_loss))
        torch.testing.assert_close(
            gradient, source.new_tensor([[derivative, -derivative]])
        )

    def test_accumulated_continuation_changes_multistep_result(self):
        config = self.halting_config(input_dim=1, threshold=0.999)
        config.hidden_state_mode = HaltingHiddenStateModeOptions.ACCUMULATED
        cluster = (
            neuron_fixtures.TestNeuronCluster.scripted_cluster(
                self,
                max_steps=2,
                halting_model=config.build(),
                input_dim=1,
                x_axis_total_neurons=1,
            )
            .double()
            .eval()
        )
        cluster.entry_sampler = ScriptedSampler(indices=[0], probabilities=[1.0])
        neuron = ScalingNeuron()
        cluster.cluster = nn.ModuleDict({"neuron_1_1_1": neuron})
        source = torch.ones(1, 1, dtype=torch.float64, requires_grad=True)
        output, loss = cluster(source)
        torch.testing.assert_close(
            torch.cat(neuron.inputs), source.new_tensor([[1.0], [1.0], [1.5]])
        )
        torch.testing.assert_close(output, source.new_tensor([[2.25]]))
        output.sum().backward()
        torch.testing.assert_close(source.grad, source.new_tensor([[2.25]]))
        self.assertTrue(torch.isfinite(loss))

    def test_both_strategies_match_direct_owner_steps_and_gradients(self):
        for soft in (False, True):
            for mode in HaltingHiddenStateModeOptions:
                for beam_width in (1, 3):
                    for min_steps, threshold in ((1, 0.999), (2, 0.999), (1, 0.6)):
                        with self.subTest(
                            soft=soft,
                            mode=mode,
                            beam=beam_width,
                            minimum=min_steps,
                            threshold=threshold,
                        ):
                            config = self.halting_config(
                                input_dim=1, threshold=threshold
                            )
                            config.min_steps = min_steps
                            config.hidden_state_mode = mode
                            if soft:
                                config = self.soft_config(config)
                            cluster = self.halting_cluster(config, beam_width)
                            reference_halting = copy.deepcopy(cluster.halting_model)
                            neuron = cluster.cluster["neuron_1_1_1"]
                            scale = neuron.scale.detach().clone().requires_grad_()
                            source = torch.tensor(
                                [[1.0], [0.25]], dtype=torch.float64, requires_grad=True
                            )
                            reference_source = source.detach().clone().requires_grad_()
                            hidden = reference_source
                            state = None
                            reference_inputs = []
                            for _ in range(3):
                                reference_inputs.append(hidden.detach().clone())
                                candidate = hidden * scale
                                state, returned = (
                                    reference_halting.update_halting_state(
                                        state, candidate
                                    )
                                )
                                hidden = (
                                    candidate
                                    if mode == HaltingHiddenStateModeOptions.RAW
                                    else returned
                                )
                                if state.halt_mask.all():
                                    break
                            expected, expected_loss = (
                                reference_halting.finalize_weighted_accumulation(
                                    state, candidate
                                )
                            )
                            expected_loss = expected_loss.mean()
                            actual, actual_loss = cluster(source)
                            torch.testing.assert_close(
                                actual, expected, rtol=1e-12, atol=1e-12
                            )
                            torch.testing.assert_close(
                                actual_loss, expected_loss, rtol=1e-12, atol=1e-12
                            )
                            torch.testing.assert_close(
                                torch.cat(neuron.inputs), torch.cat(reference_inputs)
                            )
                            (actual.sum() + actual_loss).backward()
                            (expected.sum() + expected_loss).backward()
                            torch.testing.assert_close(
                                source.grad, reference_source.grad
                            )
                            torch.testing.assert_close(neuron.scale.grad, scale.grad)
                            reference_parameters = dict(
                                reference_halting.named_parameters()
                            )
                            for (
                                name,
                                parameter,
                            ) in cluster.halting_model.named_parameters():
                                reference_gradient = reference_parameters[name].grad
                                if reference_gradient is None:
                                    self.assertIsNone(parameter.grad)
                                else:
                                    torch.testing.assert_close(
                                        parameter.grad, reference_gradient
                                    )

    def test_soft_accumulated_has_distinct_closed_form_continuation(self):
        config = self.soft_config(self.halting_config(input_dim=1))
        config.hidden_state_mode = HaltingHiddenStateModeOptions.ACCUMULATED
        for beam_width in (1, 2):
            cluster = self.halting_cluster(config, beam_width)
            source = torch.ones(1, 1, dtype=torch.float64, requires_grad=True)
            output, _ = cluster(source)
            torch.testing.assert_close(
                torch.cat(cluster.cluster["neuron_1_1_1"].inputs),
                source.new_tensor([[1.0], [2.0], [3.0]]),
            )
            torch.testing.assert_close(output, source.new_tensor([[3.5]]))
            output.sum().backward()
            torch.testing.assert_close(source.grad, source.new_tensor([[3.5]]))

    def test_partial_halting_matches_independent_per_row_trajectories(self):
        for soft in (False, True):
            for beam_width in (1, 3):
                with self.subTest(soft=soft, beam=beam_width):
                    config = self.halting_config(input_dim=1, threshold=0.9)
                    config.hidden_state_mode = HaltingHiddenStateModeOptions.ACCUMULATED
                    if soft:
                        config = self.soft_config(config)
                    cluster = self.halting_cluster(config, beam_width)
                    gate = (
                        cluster.halting_model._gate
                        if soft
                        else cluster.halting_model.halting_gate_model
                    )
                    with torch.no_grad():
                        gate[-1].model.weight_params.copy_(
                            torch.tensor([[-1.0, 1.0]], dtype=torch.float64)
                        )
                    reference = copy.deepcopy(cluster.halting_model)
                    source = torch.tensor(
                        [[2.0], [-0.1]], dtype=torch.float64, requires_grad=True
                    )
                    reference_source = source.detach().clone().requires_grad_()
                    neuron = cluster.cluster["neuron_1_1_1"]
                    reference_scale = neuron.scale.detach().clone().requires_grad_()
                    outputs, losses, call_counts = [], [], []
                    for row in reference_source.split(1):
                        hidden, state, calls = row, None, 0
                        for _ in range(3):
                            candidate = hidden * reference_scale
                            state, hidden = reference.update_halting_state(
                                state, candidate
                            )
                            calls += 1
                            if state.halt_mask.all():
                                break
                        output, loss = reference.finalize_weighted_accumulation(
                            state, candidate
                        )
                        outputs.append(output)
                        losses.append(loss.mean())
                        call_counts.append(calls)
                    self.assertLess(call_counts[0], call_counts[1])
                    expected, expected_loss = (
                        torch.cat(outputs),
                        torch.stack(losses).mean(),
                    )
                    actual, loss = cluster(source)
                    torch.testing.assert_close(actual, expected)
                    torch.testing.assert_close(loss, expected_loss)
                    self.assertEqual(
                        sum(batch.shape[0] for batch in neuron.inputs), sum(call_counts)
                    )
                    (actual.sum() + loss).backward()
                    (expected.sum() + expected_loss).backward()
                    torch.testing.assert_close(source.grad, reference_source.grad)
                    torch.testing.assert_close(neuron.scale.grad, reference_scale.grad)
                    for name, parameter in cluster.halting_model.named_parameters():
                        torch.testing.assert_close(
                            parameter.grad,
                            dict(reference.named_parameters())[name].grad,
                        )

    def test_escaped_final_output_is_not_replaced_by_halting_accumulation(self):
        for beam_width in (1, 2):
            config = self.halting_config(input_dim=1, threshold=0.999)
            config.hidden_state_mode = HaltingHiddenStateModeOptions.ACCUMULATED
            cluster = self.halting_cluster(config, beam_width)
            cluster.cluster["neuron_1_1_1"].terminal.neuron_connections.fill_(99)
            source = torch.ones(1, 1, dtype=torch.float64, requires_grad=True)
            output, _ = cluster(source)
            torch.testing.assert_close(output, source)
            output.sum().backward()
            torch.testing.assert_close(source.grad, torch.ones_like(source))
