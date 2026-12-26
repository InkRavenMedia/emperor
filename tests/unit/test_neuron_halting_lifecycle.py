import unittest
from types import SimpleNamespace

import torch

from emperor.halting import (
    AdaptiveComputationTimeConfig,
    HaltingHiddenStateModeOptions,
    SoftHalting,
    SoftHaltingConfig,
)
from emperor.neuron._cluster.routing.halting import NeuronHaltingLifecycle
from unit.test_neuron import NeuronTestCase


class _HaltingModelStub:
    def __init__(
        self,
        *,
        updated_state: SimpleNamespace | None = None,
        ponder_loss: torch.Tensor | None = None,
    ) -> None:
        self.updated_state = updated_state
        self.ponder_loss = ponder_loss

    def update_halting_state(
        self,
        previous_state: SimpleNamespace,
        model_hidden_state: torch.Tensor,
    ) -> tuple[SimpleNamespace, torch.Tensor]:
        assert self.updated_state is not None
        return self.updated_state, model_hidden_state

    def finalize_weighted_accumulation(
        self,
        state: SimpleNamespace,
        current_hidden: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.ponder_loss is not None
        return current_hidden, self.ponder_loss


def _previous_state(**attributes: object) -> SimpleNamespace:
    return SimpleNamespace(
        halt_mask=torch.tensor([False, False]),
        advanced_mask=torch.tensor([True, False]),
        raw_hidden=torch.zeros(2, 1, dtype=torch.float64),
        step_indices=torch.tensor([1, 0]),
        **attributes,
    )


class TestNeuronHaltingLifecycle(unittest.TestCase):
    def test_act_rejects_a_prior_stick_breaking_state_before_updating_it(self):
        fixture = NeuronTestCase()
        stick = fixture.halting_config().build().eval()
        act = (
            AdaptiveComputationTimeConfig(
                input_dim=4,
                threshold=0.99,
                min_steps=1,
                ponder_cost_weight=0.0,
                hidden_state_mode=HaltingHiddenStateModeOptions.RAW,
                halting_gate_config=fixture.router_config(4, 1).model_config,
            )
            .build()
            .eval()
        )
        hidden = torch.randn(2, 4)
        active = torch.tensor([True, False])
        previous, _ = stick.update_halting_state(None, hidden)
        original = previous.accumulated_halt_probabilities.clone()
        with self.assertRaisesRegex(TypeError, "adaptive computation time state"):
            NeuronHaltingLifecycle.update(act, previous, hidden, hidden, active)
        torch.testing.assert_close(previous.accumulated_halt_probabilities, original)
        state, _ = NeuronHaltingLifecycle.update(act, None, hidden, hidden, active)
        torch.testing.assert_close(state.advanced_mask, active)

    def test_soft_halting_starts_new_sparse_rows_at_sut_step_zero(self) -> None:
        model = SoftHalting(
            SoftHaltingConfig(
                input_dim=1,
                threshold=0.9,
                ponder_cost_weight=1.0,
                min_steps=1,
                dropout_probability=0.0,
                hidden_state_mode=HaltingHiddenStateModeOptions.RAW,
                halting_gate_config=None,
            )
        ).double()
        model.eval()

        first_state, _ = NeuronHaltingLifecycle.update(
            model,
            None,
            torch.tensor([[0.0], [10.0]], dtype=torch.float64),
            torch.tensor([[1.0], [20.0]], dtype=torch.float64),
            torch.tensor([True, False]),
        )
        second_state, _ = NeuronHaltingLifecycle.update(
            model,
            first_state,
            first_state.output_hidden,
            torch.tensor([[2.0], [30.0]], dtype=torch.float64),
            torch.tensor([False, True]),
        )

        torch.testing.assert_close(
            second_state.output_hidden,
            torch.tensor([[1.0], [30.0]], dtype=torch.float64),
        )
        torch.testing.assert_close(
            second_state.step_count,
            torch.tensor([0.0, 0.0], dtype=torch.float64),
        )
        torch.testing.assert_close(
            second_state.advanced_mask,
            torch.tensor([True, True]),
        )
        torch.testing.assert_close(
            second_state.gate_input,
            torch.zeros(2, 1, dtype=torch.float64),
        )
        torch.testing.assert_close(
            second_state.gate_logits,
            torch.zeros(2, 2, dtype=torch.float64),
        )

        third_state, _ = NeuronHaltingLifecycle.update(
            model,
            second_state,
            second_state.output_hidden,
            torch.tensor([[4.0], [40.0]], dtype=torch.float64),
            torch.tensor([True, True]),
        )
        finalized_hidden, ponder_loss = NeuronHaltingLifecycle.finalize(
            model,
            third_state,
            third_state.output_hidden,
            None,
        )

        torch.testing.assert_close(
            finalized_hidden,
            torch.tensor([[2.5], [35.0]], dtype=torch.float64),
        )
        torch.testing.assert_close(ponder_loss, torch.tensor(0.5, dtype=torch.float64))

    def test_sparse_update_populates_missing_route_metadata_and_gradients(
        self,
    ) -> None:
        current_hidden = torch.tensor(
            [[1.0], [2.0]],
            dtype=torch.float64,
            requires_grad=True,
        )
        weighted_candidate = torch.tensor(
            [[3.0], [4.0]],
            dtype=torch.float64,
            requires_grad=True,
        )
        model = _HaltingModelStub(
            updated_state=SimpleNamespace(
                halt_mask=torch.tensor([False, True]),
                step_count=torch.tensor(1),
                accumulated_ponder_cost=torch.tensor(2.0, dtype=torch.float64),
            )
        )

        state, _ = NeuronHaltingLifecycle.update(
            model,
            SimpleNamespace(halt_mask=torch.tensor([False, False])),
            current_hidden,
            weighted_candidate,
            torch.tensor([False, True]),
        )

        self.assertIsNotNone(state)
        torch.testing.assert_close(state.advanced_mask, torch.tensor([False, True]))
        torch.testing.assert_close(state.valid_mask, torch.tensor([False, True]))
        torch.testing.assert_close(
            state.raw_hidden,
            torch.tensor([[1.0], [4.0]], dtype=torch.float64),
        )
        torch.testing.assert_close(
            state.continuation_probability,
            torch.tensor([0.0, 1.0], dtype=torch.float64),
        )
        torch.testing.assert_close(state.step_count, torch.tensor([1, 1]))
        torch.testing.assert_close(state.step_indices, torch.tensor([1, 1]))
        torch.testing.assert_close(
            state.accumulated_ponder_cost,
            torch.tensor([2.0, 2.0], dtype=torch.float64),
        )

        state.raw_hidden.sum().backward()
        torch.testing.assert_close(
            current_hidden.grad,
            torch.tensor([[1.0], [0.0]], dtype=torch.float64),
        )
        torch.testing.assert_close(
            weighted_candidate.grad,
            torch.tensor([[0.0], [1.0]], dtype=torch.float64),
        )

    def test_sparse_state_update_preserves_scalar_metric_and_gradient(self) -> None:
        previous_metric = torch.tensor(5.0, dtype=torch.float64, requires_grad=True)
        updated_metric = torch.tensor(
            [7.0, 8.0],
            dtype=torch.float64,
            requires_grad=True,
        )
        model = _HaltingModelStub(
            updated_state=SimpleNamespace(
                halt_mask=torch.tensor([False, False]),
                metric=updated_metric,
            )
        )

        state, _ = NeuronHaltingLifecycle.update(
            model,
            _previous_state(metric=previous_metric),
            torch.tensor([[1.0], [2.0]], dtype=torch.float64),
            torch.tensor([[3.0], [4.0]], dtype=torch.float64),
            torch.tensor([False, True]),
        )

        self.assertIsNotNone(state)
        torch.testing.assert_close(
            state.metric,
            torch.tensor([5.0, 8.0], dtype=torch.float64),
        )
        state.metric.sum().backward()
        torch.testing.assert_close(
            previous_metric.grad,
            previous_metric.new_tensor(1.0),
        )
        torch.testing.assert_close(
            updated_metric.grad,
            torch.tensor([0.0, 1.0], dtype=torch.float64),
        )

    def test_sparse_update_preserves_strategy_state_after_scalar_fields(self) -> None:
        previous_metric = torch.tensor(
            [5.0, 6.0],
            dtype=torch.float64,
            requires_grad=True,
        )
        updated_metric = torch.tensor(
            [7.0, 8.0],
            dtype=torch.float64,
            requires_grad=True,
        )
        model = _HaltingModelStub(
            updated_state=SimpleNamespace(
                scalar_prefix=torch.tensor(9.0, dtype=torch.float64),
                metric=updated_metric,
                halt_mask=torch.tensor([False, False]),
            )
        )
        previous_state = SimpleNamespace(
            halt_mask=torch.tensor([False, False]),
            scalar_prefix=torch.tensor(3.0, dtype=torch.float64),
            metric=previous_metric,
            strategy_token="preserved",
        )

        state, _ = NeuronHaltingLifecycle.update(
            model,
            previous_state,
            torch.ones(2, 1, dtype=torch.float64),
            torch.full((2, 1), 2.0, dtype=torch.float64),
            torch.tensor([False, True]),
        )

        self.assertIsNotNone(state)
        self.assertEqual(state.strategy_token, "preserved")
        torch.testing.assert_close(
            state.scalar_prefix,
            torch.tensor(9.0, dtype=torch.float64),
        )
        torch.testing.assert_close(
            state.metric,
            torch.tensor([5.0, 8.0], dtype=torch.float64),
        )
        state.metric.sum().backward()
        torch.testing.assert_close(
            previous_metric.grad,
            torch.tensor([1.0, 0.0], dtype=torch.float64),
        )
        torch.testing.assert_close(
            updated_metric.grad,
            torch.tensor([0.0, 1.0], dtype=torch.float64),
        )

    def test_sparse_state_update_rejects_unfreezable_row_state(self) -> None:
        cases = {
            "new-row-state": ({}, torch.tensor([7.0, 8.0])),
            "changed-row-shape": (
                {"metric": torch.zeros(2, 1)},
                torch.zeros(2, 2),
            ),
        }
        for case_name, (previous_attributes, updated_metric) in cases.items():
            with self.subTest(case_name=case_name):
                model = _HaltingModelStub(
                    updated_state=SimpleNamespace(
                        halt_mask=torch.tensor([False, False]),
                        metric=updated_metric,
                    )
                )

                with self.assertRaisesRegex(
                    ValueError,
                    "row-aligned state must retain its tensor schema and shape",
                ):
                    NeuronHaltingLifecycle.update(
                        model,
                        _previous_state(**previous_attributes),
                        torch.ones(2, 1),
                        torch.ones(2, 1),
                        torch.tensor([False, True]),
                    )

    def test_long_route_final_gate_preserves_weighted_loss_and_derivative(self):
        for soft in (False, True):
            for dtype, steps, weight in (
                (torch.bfloat16, 257, 1.0),
                (torch.float16, 2049, 1.0),
                (torch.float16, 65_536, 0.125),
                (torch.float16, 65_536, 0.0),
                (torch.float32, 65_536, 0.125),
            ):
                with self.subTest(soft=soft, dtype=dtype, steps=steps, weight=weight):
                    self._check_last_gate(soft, dtype, steps, weight)

    def _check_last_gate(self, soft, dtype, steps, weight):
        policy = NeuronTestCase().halting_config(input_dim=2)
        policy.ponder_cost_weight = weight
        if soft:
            policy = SoftHaltingConfig(
                **{name: getattr(policy, name) for name in policy.__dataclass_fields__}
            )
        model = policy.build().to(dtype).eval()
        gate = next(model.parameters())
        first = torch.ones(3, 2, dtype=dtype)
        active = torch.ones(3, dtype=torch.bool)
        last = first.clone()
        last[:, 0] = torch.tensor([-1.0, 0.0, 1.0])
        with torch.no_grad():
            gate.zero_()
            gate[0, 1] = -1000
            previous, _ = NeuronHaltingLifecycle.update(
                model, None, first, first, active
            )
            # Every previous gate spent zero probability. The counter alone
            # changes over this prefix. Soft gates score the previous input.
            previous.step_count = torch.full((3,), steps - 1, dtype=torch.long)
            previous.step_indices = previous.step_count
            if soft:
                previous.raw_hidden = last

        state, hidden = NeuronHaltingLifecycle.update(
            model, previous, first, last, active
        )
        _, loss = NeuronHaltingLifecycle.finalize(model, state, hidden, None)
        (gradient,) = torch.autograd.grad(loss, gate)

        # Halt, tie and continue. Only the tie differentiates the final
        # one-step choice. The mandatory first visit has no soft penalty.
        mean = steps - 0.5 if soft else steps + 0.5
        torch.testing.assert_close(
            loss, first.new_tensor(mean * weight), atol=0, rtol=0
        )
        expected = first.new_tensor([[0.0, 0.0], [1.0, -1.0]]) * (weight / 12)
        torch.testing.assert_close(gradient, expected)

    def test_long_route_preserves_early_exit_penalty_and_gradient(self) -> None:
        for soft in (False, True):
            with self.subTest(soft=soft):
                policy = NeuronTestCase().halting_config(input_dim=2)
                if soft:
                    policy = SoftHaltingConfig(
                        **{
                            name: getattr(policy, name)
                            for name in policy.__dataclass_fields__
                        }
                    )
                model = policy.build().bfloat16().eval()
                gate = next(model.parameters())
                with torch.no_grad():
                    gate.zero_()
                    gate[0, 1] = -1000
                first = torch.tensor(
                    [[0.0, 1.0], [1.0, 1.0]], dtype=torch.bfloat16, requires_grad=True
                )
                both = torch.tensor([True, True])
                state, hidden = NeuronHaltingLifecycle.update(
                    model, None, first, first, both
                )
                if soft:
                    state, hidden = NeuronHaltingLifecycle.update(
                        model, state, first, first, both
                    )
                # The first row finishes at a tie. The other row continues
                # without spending any probability for another 128 visits.
                state.step_count[1] = 128
                state, hidden = NeuronHaltingLifecycle.update(
                    model, state, hidden, first, torch.tensor([False, True])
                )
                _, loss = NeuronHaltingLifecycle.finalize(model, state, hidden, None)
                expected = (0.5 + 129 + int(not soft)) / 2
                torch.testing.assert_close(
                    loss, first.new_tensor(expected), rtol=0, atol=0
                )
                (gradient,) = torch.autograd.grad(loss, first)
                torch.testing.assert_close(gradient[0, 0], first.new_tensor(125))

    def test_stick_mean_remains_finite_when_one_raw_depth_exceeds_half(self) -> None:
        for weight in (0.5, 1.0, 2.0):
            with self.subTest(weight=weight):
                policy = NeuronTestCase().halting_config(input_dim=1)
                policy.ponder_cost_weight = weight
                model = policy.build().half().eval()
                hidden = torch.tensor([[1.0], [-1.0], [-1.0], [-1.0]]).half()
                with torch.no_grad():
                    next(model.parameters())[0, 1] = -1000
                    state, _ = NeuronHaltingLifecycle.update(
                        model, None, hidden, hidden, torch.ones(4, dtype=torch.bool)
                    )
                    state.step_count[0] = 65_535
                state, output = NeuronHaltingLifecycle.update(
                    model, state, hidden, hidden, ~state.halt_mask
                )
                _, loss = NeuronHaltingLifecycle.finalize(model, state, output, None)
                expected = hidden.new_tensor(65_537 * weight / 4)
                torch.testing.assert_close(loss, expected, rtol=0, atol=0)

    def test_scalar_ponder_loss_is_already_reduced(self) -> None:
        ponder_loss = torch.tensor(2.5, dtype=torch.float64, requires_grad=True)
        model = _HaltingModelStub(ponder_loss=ponder_loss)
        state = SimpleNamespace(advanced_mask=torch.tensor([True, False]))

        _, reduced_loss = NeuronHaltingLifecycle.finalize(
            model,
            state,
            torch.zeros(2, 1, dtype=torch.float64),
            torch.tensor([1.0, 0.0], dtype=torch.float64),
        )

        torch.testing.assert_close(reduced_loss, ponder_loss)
        reduced_loss.backward()
        torch.testing.assert_close(ponder_loss.grad, ponder_loss.new_tensor(1.0))

    def test_multidimensional_ponder_loss_masks_rows_and_gradients(self) -> None:
        ponder_loss = torch.tensor(
            [[1.0, 3.0], [100.0, 200.0]],
            dtype=torch.float64,
            requires_grad=True,
        )
        model = _HaltingModelStub(ponder_loss=ponder_loss)
        state = SimpleNamespace(advanced_mask=torch.tensor([True, False]))

        _, reduced_loss = NeuronHaltingLifecycle.finalize(
            model,
            state,
            torch.zeros(2, 1, dtype=torch.float64),
            None,
        )

        torch.testing.assert_close(reduced_loss, torch.tensor(2.0, dtype=torch.float64))
        reduced_loss.backward()
        torch.testing.assert_close(
            ponder_loss.grad,
            torch.tensor([[0.5, 0.5], [0.0, 0.0]], dtype=torch.float64),
        )

    def test_vector_ponder_loss_requires_advanced_and_live_beam_rows(self) -> None:
        ponder_loss = torch.tensor(
            [2.0, 100.0, 1000.0],
            dtype=torch.float64,
            requires_grad=True,
        )
        model = _HaltingModelStub(ponder_loss=ponder_loss)
        state = SimpleNamespace(
            advanced_mask=torch.tensor([True, True, False]),
        )

        _, reduced_loss = NeuronHaltingLifecycle.finalize(
            model,
            state,
            torch.zeros(3, 1, dtype=torch.float64),
            torch.tensor([1.0, 0.0, 1.0], dtype=torch.float64),
        )

        torch.testing.assert_close(
            reduced_loss,
            torch.tensor(2.0, dtype=torch.float64),
        )
        reduced_loss.backward()
        torch.testing.assert_close(
            ponder_loss.grad,
            torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64),
        )

    def test_masked_ponder_mean_keeps_finite_values_and_derivatives(self) -> None:
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                maximum = torch.finfo(dtype).max
                values = torch.full((8, 3), torch.nan, dtype=dtype)
                values[0] = maximum
                values.requires_grad_()
                state = SimpleNamespace(advanced_mask=torch.arange(8) < 2)
                _, loss = NeuronHaltingLifecycle.finalize(
                    _HaltingModelStub(ponder_loss=values),
                    state,
                    torch.zeros(8, 1, dtype=dtype),
                    (torch.arange(8) != 1).to(dtype),
                )
                torch.testing.assert_close(loss, values.new_tensor(maximum))
                loss.backward(values.new_tensor(maximum))
                expected = torch.zeros_like(values)
                expected[0] = maximum / 3
                torch.testing.assert_close(values.grad, expected)

    def test_vector_ponder_loss_requires_aligned_route_metadata(self) -> None:
        cases = {
            "missing-advanced-mask": (SimpleNamespace(), None, "advanced mask"),
            "misaligned-advanced-mask": (
                SimpleNamespace(advanced_mask=torch.tensor([True])),
                None,
                "advanced mask",
            ),
            "misaligned-beam": (
                SimpleNamespace(
                    advanced_mask=torch.tensor([True, True]),
                ),
                torch.tensor([0.0]),
                "beam path probabilities",
            ),
        }
        for case_name, (state, beam_path_probabilities, message) in cases.items():
            with self.subTest(case_name=case_name):
                model = _HaltingModelStub(ponder_loss=torch.tensor([1.0, 3.0]))

                with self.assertRaisesRegex(ValueError, message):
                    NeuronHaltingLifecycle.finalize(
                        model,
                        state,
                        torch.zeros(2, 1),
                        beam_path_probabilities,
                    )

    def test_absent_halting_state_marks_no_rows_halted(self) -> None:
        halt_mask = NeuronHaltingLifecycle.halt_mask_tensor(
            None,
            batch_size=3,
            device=torch.device("cpu"),
        )

        self.assertEqual(halt_mask.dtype, torch.bool)
        self.assertEqual(halt_mask.device, torch.device("cpu"))
        torch.testing.assert_close(halt_mask, torch.tensor([False, False, False]))

    def test_absent_halting_state_inherits_requested_meta_device(self) -> None:
        halt_mask = NeuronHaltingLifecycle.halt_mask_tensor(
            None,
            batch_size=3,
            device=torch.device("meta"),
        )

        self.assertEqual(halt_mask.shape, (3,))
        self.assertEqual(halt_mask.dtype, torch.bool)
        self.assertEqual(halt_mask.device, torch.device("meta"))

    def test_gather_state_rows_reorders_one_dimensional_state_with_gradients(
        self,
    ) -> None:
        per_row_value = torch.tensor(
            [10.0, 20.0, 30.0],
            dtype=torch.float64,
            requires_grad=True,
        )
        unrelated_rows = torch.tensor([1.0, 2.0, 3.0, 4.0])
        scalar = torch.tensor(5.0)
        state = SimpleNamespace(
            per_row_value=per_row_value,
            per_row_matrix=torch.tensor(
                [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
                dtype=torch.float64,
            ),
            unrelated_rows=unrelated_rows,
            scalar=scalar,
            label="state",
        )

        gathered = NeuronHaltingLifecycle.gather_state_rows(
            state,
            torch.tensor([2, 0, 2]),
        )

        self.assertIsNotNone(gathered)
        torch.testing.assert_close(
            gathered.per_row_value,
            torch.tensor([30.0, 10.0, 30.0], dtype=torch.float64),
        )
        torch.testing.assert_close(
            gathered.per_row_matrix,
            torch.tensor(
                [[5.0, 6.0], [1.0, 2.0], [5.0, 6.0]],
                dtype=torch.float64,
            ),
        )
        self.assertIs(gathered.unrelated_rows, unrelated_rows)
        self.assertIs(gathered.scalar, scalar)
        self.assertEqual(gathered.label, "state")

        gathered.per_row_value.sum().backward()
        torch.testing.assert_close(
            per_row_value.grad,
            torch.tensor([1.0, 0.0, 2.0], dtype=torch.float64),
        )
