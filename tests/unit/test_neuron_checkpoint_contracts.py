import copy
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from torch import Tensor

from emperor.config import ConfigBase, optional_field
from emperor.neuron import NeuronClusterConfig, NeuronConfig, NucleusConfig
from emperor.nn import Module
from model_runtime.runs.checkpoints import (
    CheckpointContinuation,
    CheckpointContinuationLifecycle,
)
from model_runtime.runs.errors import InvalidCheckpointContinuation
from unit.test_neuron import NeuronTestCase


@dataclass
class CheckpointContextProjectionConfig(ConfigBase):
    input_dim: int | None = optional_field("Input feature dimension.")
    output_dim: int | None = optional_field("Output feature dimension.")

    def _registry_owner(self) -> type:
        return CheckpointContextProjection


class TensorLikeWeight:
    def __init__(self, value: Tensor):
        self.value = value
        self.shape = value.shape

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if func is torch.Tensor.copy_:
            destination, incoming = args
            return destination.copy_(incoming.value)
        return NotImplemented


class CheckpointContextProjection(Module):
    def __init__(
        self,
        cfg: CheckpointContextProjectionConfig,
        overrides: CheckpointContextProjectionConfig | None = None,
    ) -> None:
        super().__init__()
        self.cfg: CheckpointContextProjectionConfig = self._override_config(
            cfg,
            overrides,
        )
        self.weight = nn.Parameter(
            torch.full(
                (self.cfg.input_dim, self.cfg.output_dim),
                0.25,
            )
        )
        self.runtime_context_marker = nn.Parameter(torch.ones(()))
        self.register_buffer(
            "runtime_context_buffer",
            torch.ones(()),
            persistent=True,
        )

    def forward(self, input_tensor: Tensor) -> Tensor:
        return input_tensor @ self.weight


@dataclass(frozen=True)
class _SingleRunPlan:
    runs: tuple[object, ...] = (object(),)


@dataclass(frozen=True)
class _TargetTrainingRun:
    num_epochs: int = 2


def _validate_checkpoint_model(
    state_dict: Mapping[str, object],
    model: object,
) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        checkpoint = Path(tmp) / "model.ckpt"
        torch.save(
            {
                "pytorch-lightning_version": "2.5.0",
                "state_dict": dict(state_dict),
                "epoch": 0,
                "global_step": 1,
                "optimizer_states": [{}],
            },
            checkpoint,
        )
        with CheckpointContinuationLifecycle.admit(
            CheckpointContinuation(checkpoint),
            _SingleRunPlan(),
        ) as lifecycle:
            execution_options = lifecycle.bind_training_runs([_TargetTrainingRun()])
            model_validator = execution_options.strict_model_preloader
            assert model_validator is not None
            model_validator(model)


class TestNeuronCheckpointTopology(NeuronTestCase):
    def build_cluster(
        self,
        *,
        capacity: int,
        initial: int | None = None,
        neuron_config: NeuronConfig | None = None,
    ):
        return NeuronClusterConfig(
            x_axis_total_neurons=capacity,
            y_axis_total_neurons=1,
            z_axis_total_neurons=1,
            initial_x_axis_total_neurons=initial,
            initial_y_axis_total_neurons=1,
            initial_z_axis_total_neurons=1,
            max_steps=1,
            growth_threshold=None,
            neuron_config=neuron_config or self.neuron_config(),
        ).build()

    def random_neuron_config(self) -> NeuronConfig:
        base = self.neuron_config()
        return NeuronConfig(
            nucleus_config=NucleusConfig(
                model_config=self.router_config(
                    self.input_dim, self.input_dim
                ).model_config
            ),
            axons_config=base.axons_config,
            terminal_config=base.terminal_config,
            coordinate_embedding_flag=base.coordinate_embedding_flag,
        )

    def renamed_neuron_state(self, state, source_name: str, target_name: str):
        renamed = state.__class__()
        for key, value in state.items():
            renamed[key.replace(source_name, target_name)] = value.clone()
        return renamed

    @pytest.mark.training
    def test_bad_checkpoint_shapes_preserve_membership_and_optimizer(self) -> None:
        target = self.build_cluster(capacity=3, initial=1)
        target.cluster["neuron_1_1_1"] = target.initialize_neuron(1, 1, 1)
        live = nn.ModuleDict({"grid": target})
        original_sites = tuple(target.cluster.items())
        optimizer = torch.optim.Adam(live.parameters())
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
        sum(parameter.sum() for parameter in live.parameters()).backward()
        optimizer.step()
        scheduler.step()
        weights = copy.deepcopy(live.state_dict())
        optimizer_state = copy.deepcopy(optimizer.state_dict())
        scheduler_state = copy.deepcopy(scheduler.state_dict())
        original_ids = [id(p) for p in live.parameters()]

        source = self.build_cluster(capacity=3, initial=1)
        source.cluster["neuron_3_1_1"] = source.initialize_neuron(3, 1, 1)
        incoming = nn.ModuleDict({"grid": source}).state_dict()
        entry_key = next(k for k in incoming if k.startswith("grid.entry_sampler."))
        for key in (
            "grid.cluster.neuron_2_1_1.nucleus.model.weight",
            "grid.cluster.neuron_3_1_1.nucleus.model.weight",
            entry_key,
        ):
            with self.subTest(key=key):
                bad = {**incoming, key: torch.ones(3, 3, 7)}
                rng = torch.get_rng_state()
                with self.assertRaisesRegex(RuntimeError, f"size mismatch for {key}"):
                    live.load_state_dict(bad, strict=True)
                self.assertEqual(tuple(target.cluster.items()), original_sites)
                self.assertEqual([id(p) for p in live.parameters()], original_ids)
                self.assertEqual(
                    [id(p) for p in optimizer.param_groups[0]["params"]], original_ids
                )
                self.assertFalse(target.checkpoint_removed_parameter_ids)
                self.assertFalse(target.growth_counters_are_global)
                torch.testing.assert_close(torch.get_rng_state(), rng)
                torch.testing.assert_close(live.state_dict(), weights, rtol=0, atol=0)
                torch.testing.assert_close(optimizer.state_dict(), optimizer_state)
                self.assertEqual(scheduler.state_dict(), scheduler_state)

        live.load_state_dict(incoming, strict=True)
        self.assertEqual(tuple(target.cluster), tuple(source.cluster))
        self.assertTrue(target.growth_counters_are_global)
        self.assertEqual(
            target.checkpoint_removed_parameter_ids,
            {id(p) for p in original_sites[1][1].parameters()},
        )

    def test_bad_buffer_in_new_site_does_not_prune_live_site(self) -> None:
        config = self.neuron_config()
        config.nucleus_config.model_config = CheckpointContextProjectionConfig(4, 4)
        target = self.build_cluster(capacity=3, initial=1, neuron_config=config)
        target.cluster["neuron_1_1_1"] = target.initialize_neuron(1, 1, 1)
        original = tuple(target.cluster.items())
        source = self.build_cluster(capacity=3, initial=1, neuron_config=config)
        source.cluster["neuron_3_1_1"] = source.initialize_neuron(3, 1, 1)
        state = source.state_dict()
        key = "cluster.neuron_3_1_1.nucleus.model.runtime_context_buffer"
        state[key] = torch.ones(2)
        with self.assertRaisesRegex(RuntimeError, "size mismatch"):
            target.load_state_dict(state, strict=False)
        self.assertEqual(tuple(target.cluster.items()), original)
        self.assertFalse(target.checkpoint_removed_parameter_ids)

        # PyTorch accepts legacy one-element vectors for scalar state.
        state[key] = torch.tensor([37.0])
        target.load_state_dict(state, strict=True)
        self.assertEqual(float(target.state_dict()[key]), 37.0)

    def test_rebuild_preserves_custom_child_load_hooks_and_partial_keys(self) -> None:
        source = self.build_cluster(capacity=2, initial=1)
        source.cluster["neuron_2_1_1"] = source.initialize_neuron(2, 1, 1)
        target = self.build_cluster(capacity=2, initial=1)
        child = target.cluster["neuron_1_1_1"].nucleus
        entered = []

        def reshape_weight(module, state, prefix, *_):
            entered.append(prefix)
            key = prefix + "model.weight"
            state[key] = state[key].reshape_as(module.model.weight)

        child.register_load_state_dict_pre_hook(reshape_weight)
        state = source.state_dict()
        weight_key = "cluster.neuron_1_1_1.nucleus.model.weight"
        expected = state[weight_key]
        state[weight_key] = expected.flatten()
        missing = "cluster.neuron_2_1_1.nucleus.model.weight"
        del state[missing]
        extra = "cluster.neuron_2_1_1.extra"
        state[extra] = torch.ones(3)
        result = target.load_state_dict(state, strict=False)
        self.assertEqual(result.missing_keys, [missing])
        self.assertEqual(result.unexpected_keys, [extra])
        self.assertEqual(entered, ["cluster.neuron_1_1_1.nucleus."])
        self.assertEqual(tuple(target.cluster), tuple(source.cluster))
        torch.testing.assert_close(child.model.weight, expected)

    def test_topology_preflight_preserves_pytorch_tensor_like_weights(self):
        source = self.build_cluster(capacity=2, initial=1)
        source.cluster["neuron_2_1_1"] = source.initialize_neuron(2, 1, 1)
        target = self.build_cluster(capacity=2, initial=1)
        state = source.state_dict()
        key = "cluster.neuron_2_1_1.nucleus.model.weight"
        weight = torch.full_like(state[key], 7.0)
        state[key] = TensorLikeWeight(weight)
        target.load_state_dict(state, strict=True)
        torch.testing.assert_close(target.state_dict()[key], weight)

    def test_bad_shape_cannot_strip_existing_warmup_metadata(self) -> None:
        target = self.build_cluster(capacity=1)
        target.growth_warmup_steps = 3
        state = target.state_dict()
        neuron = target.cluster["neuron_1_1_1"]
        warmup = torch.tensor(2)
        neuron.register_buffer("warmup_remaining_steps", warmup)
        state["cluster.neuron_1_1_1.nucleus.model.weight"] = torch.ones(3, 3, 7)
        with self.assertRaisesRegex(RuntimeError, "size mismatch"):
            target.load_state_dict(state)
        self.assertIs(neuron.warmup_remaining_steps, warmup)

    def test_incompatible_parameter_value_cannot_erase_live_site(self) -> None:
        source = self.build_cluster(capacity=2, initial=1)
        key = "cluster.neuron_1_1_1.nucleus.model.weight"
        for invalid in (None, "bad", nn.parameter.UninitializedParameter()):
            with self.subTest(value=type(invalid).__name__):
                target = self.build_cluster(capacity=2, initial=1)
                target.cluster["neuron_2_1_1"] = target.initialize_neuron(2, 1, 1)
                original = tuple(target.cluster.items())
                state = {**source.state_dict(), key: invalid}
                with self.assertRaises(RuntimeError):
                    target.load_state_dict(state, strict=False)
                self.assertEqual(tuple(target.cluster.items()), original)
                self.assertFalse(target.checkpoint_removed_parameter_ids)

    def test_new_site_load_preserves_lazy_children_and_nonpersistent_buffers(
        self,
    ) -> None:
        source = self.build_cluster(capacity=2, initial=1)
        source.cluster["neuron_2_1_1"] = source.initialize_neuron(2, 1, 1)
        target = self.build_cluster(capacity=2, initial=1)
        child = target.cluster["neuron_1_1_1"].nucleus
        child.model = nn.LazyLinear(4, bias=False)
        child.register_buffer("temporary", torch.ones(3), persistent=False)
        state = source.state_dict()
        extra = "cluster.neuron_1_1_1.nucleus.temporary"
        state[extra] = torch.ones(7)
        loaded = target.load_state_dict(state, strict=False)
        self.assertEqual(loaded.unexpected_keys, [extra])
        self.assertEqual(loaded.missing_keys, [])
        self.assertEqual(tuple(target.cluster), tuple(source.cluster))
        torch.testing.assert_close(
            child.model.weight, source.cluster["neuron_1_1_1"].nucleus.model.weight
        )
        self.assertEqual(child.temporary.shape, (3,))

    def test_strict_load_rejects_out_of_capacity_topology_before_mutation(self) -> None:
        for invalid_name in ("neuron_0_1_1", "neuron_2_1_1"):
            with self.subTest(invalid_name=invalid_name):
                model = self.build_cluster(capacity=1)
                state = self.renamed_neuron_state(
                    model.state_dict(),
                    "neuron_1_1_1",
                    invalid_name,
                )

                with self.assertRaises(RuntimeError) as raised:
                    model.load_state_dict(state, strict=True)

                self.assertIn(
                    "NeuronCluster checkpoint topology contains neurons outside "
                    "the configured cluster capacity: "
                    f"['{invalid_name}'].",
                    str(raised.exception),
                )
                self.assertEqual(set(model.cluster), {"neuron_1_1_1"})

    def test_strict_load_rejects_missing_entry_plane_neuron_before_mutation(
        self,
    ) -> None:
        model = self.build_cluster(capacity=2, initial=2)
        state = {
            key: value.clone()
            for key, value in model.state_dict().items()
            if not key.startswith("cluster.neuron_2_1_1.")
        }

        with self.assertRaises(RuntimeError) as raised:
            model.load_state_dict(state, strict=True)

        self.assertIn(
            "NeuronCluster checkpoint topology is missing configured entry-plane "
            "neurons: ['neuron_2_1_1'].",
            str(raised.exception),
        )
        self.assertEqual(
            set(model.cluster),
            {"neuron_1_1_1", "neuron_2_1_1"},
        )

    def test_strict_load_rejects_noncanonical_neuron_alias_before_mutation(
        self,
    ) -> None:
        source = self.build_cluster(capacity=2, initial=1)
        source.cluster["neuron_2_1_1"] = source.initialize_neuron(2, 1, 1)
        aliased_state = self.renamed_neuron_state(
            source.state_dict(),
            "neuron_2_1_1",
            "neuron_02_1_1",
        )
        target = self.build_cluster(capacity=2, initial=1)
        original_neuron = target.cluster["neuron_1_1_1"]

        with self.assertRaises(RuntimeError) as raised:
            target.load_state_dict(aliased_state, strict=True)

        self.assertIn(
            "NeuronCluster checkpoint topology contains non-canonical neuron "
            "names: ['neuron_02_1_1'].",
            str(raised.exception),
        )
        self.assertEqual(tuple(target.cluster), ("neuron_1_1_1",))
        self.assertIs(target.cluster["neuron_1_1_1"], original_neuron)
        self.assertNotIn("neuron_02_1_1", target.cluster)

    def test_runtime_validation_reconstructs_dynamic_topology_before_training(
        self,
    ) -> None:
        source = self.build_cluster(capacity=2, initial=1)
        source.cluster["neuron_2_1_1"] = source.initialize_neuron(2, 1, 1)
        target = self.build_cluster(capacity=2, initial=1)
        _validate_checkpoint_model(source.state_dict(), target)

        self.assertEqual(set(target.cluster), set(source.cluster))
        target_state = target.state_dict()
        for key, expected in source.state_dict().items():
            torch.testing.assert_close(target_state[key], expected)

    def test_dynamic_strict_load_does_not_consume_rng_for_throwaway_initialization(
        self,
    ) -> None:
        neuron_config = self.random_neuron_config()
        source = self.build_cluster(
            capacity=2,
            initial=1,
            neuron_config=neuron_config,
        )
        source.cluster["neuron_2_1_1"] = source.initialize_neuron(2, 1, 1)
        target = self.build_cluster(
            capacity=2,
            initial=1,
            neuron_config=neuron_config,
        )
        torch.manual_seed(20260718)
        expected_rng_state = torch.random.get_rng_state().clone()

        target.load_state_dict(source.state_dict(), strict=True)

        torch.testing.assert_close(torch.random.get_rng_state(), expected_rng_state)
        self.assertEqual(tuple(target.cluster), tuple(source.cluster))
        for key, expected in source.state_dict().items():
            torch.testing.assert_close(target.state_dict()[key], expected)

    def test_dynamic_strict_load_inherits_eval_and_frozen_parameter_policy(
        self,
    ) -> None:
        source = self.build_cluster(capacity=2, initial=1)
        source.cluster["neuron_2_1_1"] = source.initialize_neuron(2, 1, 1)
        target = self.build_cluster(capacity=2, initial=1)
        target.eval()
        target.requires_grad_(False)

        target.load_state_dict(source.state_dict(), strict=True)

        reconstructed_neuron = target.cluster["neuron_2_1_1"]
        self.assertTrue(
            all(not module.training for module in reconstructed_neuron.modules())
        )
        self.assertTrue(tuple(reconstructed_neuron.parameters()))
        self.assertTrue(
            all(
                not parameter.requires_grad
                for parameter in reconstructed_neuron.parameters()
            )
        )

    def test_dynamic_strict_load_inherits_template_role_runtime_policy(
        self,
    ) -> None:
        source = self.build_cluster(capacity=2, initial=1)
        source.cluster["neuron_2_1_1"] = source.initialize_neuron(2, 1, 1)
        target = self.build_cluster(capacity=2, initial=1)
        template = target.cluster["neuron_1_1_1"]
        template.nucleus.eval()
        template.terminal.train()
        template.terminal.sampler.eval()
        template.nucleus.model.weight.requires_grad_(False)
        template.terminal.sampler.router.model.layers[
            0
        ].model.bias_params.requires_grad_(False)
        expected_training_modes = {
            name: module.training
            for name, module in template.named_modules(remove_duplicate=False)
        }
        expected_trainability = {
            name: parameter.requires_grad
            for name, parameter in template.named_parameters(remove_duplicate=False)
        }

        target.load_state_dict(source.state_dict(), strict=True)

        reconstructed = target.cluster["neuron_2_1_1"]
        self.assertEqual(
            {
                name: module.training
                for name, module in reconstructed.named_modules(remove_duplicate=False)
            },
            expected_training_modes,
        )
        self.assertEqual(
            {
                name: parameter.requires_grad
                for name, parameter in reconstructed.named_parameters(
                    remove_duplicate=False
                )
            },
            expected_trainability,
        )

    def test_real_grown_warmup_buffer_strict_loads_and_saturates_at_zero(
        self,
    ) -> None:
        config = NeuronClusterConfig(
            x_axis_total_neurons=2,
            y_axis_total_neurons=1,
            z_axis_total_neurons=1,
            initial_x_axis_total_neurons=1,
            initial_y_axis_total_neurons=1,
            initial_z_axis_total_neurons=1,
            max_steps=1,
            growth_threshold=1,
            growth_warmup_steps=2,
            neuron_config=self.full_sampler_neuron_config(),
        )
        source = config.build()

        source(torch.randn(self.batch_size, self.input_dim))

        grown_name = "neuron_2_1_1"
        warmup_key = f"cluster.{grown_name}.warmup_remaining_steps"
        self.assertIn(grown_name, source.cluster)
        self.assertIn(warmup_key, source.state_dict())
        source_warmup = source.cluster[grown_name].warmup_remaining_steps
        self.assertEqual(source_warmup.dtype, torch.int64)
        self.assertEqual(
            source_warmup.device, source.cluster[grown_name].batch_counter.device
        )
        self.assertEqual(int(source_warmup), 2)

        target = config.build()
        target.load_state_dict(source.state_dict(), strict=True)
        restored_warmup = target.cluster[grown_name].warmup_remaining_steps
        observed_countdown = [int(restored_warmup)]
        for _ in range(3):
            target(torch.randn(self.batch_size, self.input_dim))
            observed_countdown.append(int(restored_warmup))

        self.assertEqual(observed_countdown, [2, 1, 0, 0])

    def test_local_maturity_requires_current_age_counters(
        self,
    ) -> None:
        global_config = NeuronClusterConfig(
            x_axis_total_neurons=2,
            y_axis_total_neurons=1,
            z_axis_total_neurons=1,
            initial_x_axis_total_neurons=1,
            initial_y_axis_total_neurons=1,
            initial_z_axis_total_neurons=1,
            max_steps=1,
            growth_threshold=3,
            growth_warmup_steps=3,
            neuron_config=self.full_sampler_neuron_config(),
        )
        source = global_config.build()
        local_config = replace(global_config, growth_local_maturity_flag=True)
        target = local_config.build()
        inputs = torch.ones(self.batch_size, self.input_dim)
        source(inputs)
        parent = source.cluster["neuron_1_1_1"]
        self.assertEqual(int(parent.batch_counter), 2)

        with pytest.raises(RuntimeError, match="invalid routed training age"):
            target.load_state_dict(source.state_dict(), strict=True)

        loaded_parent = target.cluster["neuron_1_1_1"]
        self.assertEqual(int(loaded_parent.batch_counter), 0)
        self.assertEqual(int(loaded_parent.routed_training_calls), 0)
        source(inputs)
        self.assertEqual(int(source.cluster["neuron_2_1_1"].warmup_remaining_steps), 3)

        with pytest.raises(RuntimeError, match="invalid routed training age"):
            target.load_state_dict(source.state_dict(), strict=True)

        self.assertEqual(tuple(target.cluster), ("neuron_1_1_1",))
        global_target = global_config.build()
        global_target.load_state_dict(source.state_dict(), strict=True)
        self.assertEqual(
            int(global_target.cluster["neuron_2_1_1"].warmup_remaining_steps), 3
        )

    def build_warming_local_maturity_cluster(self):
        config = NeuronClusterConfig(
            x_axis_total_neurons=3,
            y_axis_total_neurons=1,
            z_axis_total_neurons=1,
            initial_x_axis_total_neurons=1,
            initial_y_axis_total_neurons=1,
            initial_z_axis_total_neurons=1,
            max_steps=1,
            growth_threshold=1,
            growth_local_maturity_flag=True,
            growth_warmup_steps=4,
            max_total_growths=1,
            neuron_config=self.full_sampler_neuron_config(),
        )
        source = config.build()
        inputs = torch.ones(self.batch_size, self.input_dim)
        source(inputs)
        source(inputs)
        _, child_name = source.cluster.keys()
        self.assertEqual(int(source.cluster[child_name].routed_training_calls), 1)
        return config, source, child_name

    def test_local_warmup_restores_from_age_and_target_length(self) -> None:
        config, source, child_name = self.build_warming_local_maturity_cluster()
        for duration in (4, 2):
            target = replace(config, growth_warmup_steps=duration).build()
            target.load_state_dict(source.state_dict(), strict=True)
            self.assertEqual(
                int(target.cluster[child_name].warmup_remaining_steps), duration - 1
            )

    def test_local_warmup_rejects_incomplete_state(self) -> None:
        config, source, child_name = self.build_warming_local_maturity_cluster()
        key = f"cluster.{child_name}.warmup_remaining_steps"
        for value in (None, torch.tensor(-1), torch.tensor([30])):
            state = source.state_dict()
            if value is None:
                del state[key]
            else:
                state[key] = value
            with pytest.raises(RuntimeError, match="warmup_remaining_steps"):
                config.build().load_state_dict(state)
        with pytest.raises(RuntimeError, match="Unexpected warmup"):
            replace(config, growth_warmup_steps=None).build().load_state_dict(
                source.state_dict()
            )

    def test_local_warmup_requires_a_live_parent_only_while_used(self) -> None:
        config, source, child_name = self.build_warming_local_maturity_cluster()
        state = source.state_dict()
        absent_x = 3 if child_name == "neuron_1_1_1" else 1
        state[f"cluster.{child_name}.growth_parent_coordinate"] = torch.tensor(
            [absent_x, 1, 1]
        )

        target = config.build()
        with pytest.raises(RuntimeError, match="invalid growth parent"):
            target.load_state_dict(state, strict=True)

        target = replace(config, growth_warmup_steps=2).build()
        target.load_state_dict(state, strict=True)
        self.assertIn(child_name, target.cluster)

    def test_local_maturity_rejects_invalid_routed_training_ages(self) -> None:
        config, source, child_name = self.build_warming_local_maturity_cluster()
        for age in (torch.tensor(-1), torch.tensor(1.0), torch.tensor([1])):
            with self.subTest(age=age):
                state = source.state_dict()
                state[f"cluster.{child_name}.routed_training_calls"] = age
                target = config.build()

                with pytest.raises(RuntimeError, match="invalid routed training age"):
                    target.load_state_dict(state, strict=True)

    def test_dynamic_strict_load_inherits_template_context_by_role(self) -> None:
        base_neuron_config = self.neuron_config()
        context_neuron_config = NeuronConfig(
            nucleus_config=NucleusConfig(
                model_config=CheckpointContextProjectionConfig(
                    input_dim=self.input_dim,
                    output_dim=self.input_dim,
                )
            ),
            axons_config=base_neuron_config.axons_config,
            terminal_config=base_neuron_config.terminal_config,
            coordinate_embedding_flag=base_neuron_config.coordinate_embedding_flag,
        )
        source = self.build_cluster(
            capacity=2,
            initial=1,
            neuron_config=context_neuron_config,
        )
        source.cluster["neuron_2_1_1"] = source.initialize_neuron(2, 1, 1)
        target = self.build_cluster(
            capacity=2,
            initial=1,
            neuron_config=context_neuron_config,
        ).double()
        template = target.cluster["neuron_1_1_1"]
        template_model = template.nucleus.model
        template_model.runtime_context_marker.data = (
            template_model.runtime_context_marker.data.float()
        )
        template_model.runtime_context_buffer = (
            template_model.runtime_context_buffer.float()
        )
        expected_parameter_contexts = {
            name: (parameter.device, parameter.dtype)
            for name, parameter in template.named_parameters(remove_duplicate=False)
        }
        expected_buffer_contexts = {
            name: (buffer.device, buffer.dtype)
            for name, buffer in template.named_buffers(remove_duplicate=False)
        }

        target.load_state_dict(source.state_dict(), strict=True)

        reconstructed = target.cluster["neuron_2_1_1"]
        self.assertEqual(
            {
                name: (parameter.device, parameter.dtype)
                for name, parameter in reconstructed.named_parameters(
                    remove_duplicate=False
                )
            },
            expected_parameter_contexts,
        )
        self.assertEqual(
            {
                name: (buffer.device, buffer.dtype)
                for name, buffer in reconstructed.named_buffers(remove_duplicate=False)
            },
            expected_buffer_contexts,
        )

    def test_runtime_validation_rejects_missing_atrophy_counter(
        self,
    ) -> None:
        source = self.build_cluster(capacity=1)
        incomplete_state = {
            key: value.clone()
            for key, value in source.state_dict().items()
            if not key.endswith(".atrophy_counter")
        }
        target = self.build_cluster(capacity=1)
        with pytest.raises(InvalidCheckpointContinuation, match="atrophy_counter"):
            _validate_checkpoint_model(incomplete_state, target)

        atrophy_keys = [
            key for key in target.state_dict() if key.endswith(".atrophy_counter")
        ]
        self.assertTrue(atrophy_keys)
        for key in atrophy_keys:
            self.assertEqual(int(target.state_dict()[key]), 0)

    def test_empty_non_strict_state_does_not_erase_live_topology(self) -> None:
        model = self.build_cluster(capacity=2, initial=2)
        original_neurons = dict(model.cluster.items())

        incompatible = model.load_state_dict({}, strict=False)

        self.assertTrue(incompatible.missing_keys)
        self.assertEqual(incompatible.unexpected_keys, [])
        self.assertEqual(tuple(model.cluster), tuple(original_neurons))
        for name, neuron in original_neurons.items():
            self.assertIs(model.cluster[name], neuron)

    def test_malformed_warmup_key_remains_unexpected_without_creating_topology(
        self,
    ) -> None:
        model = self.build_cluster(capacity=1)
        original_neuron = model.cluster["neuron_1_1_1"]
        state = model.state_dict()
        malformed_key = "cluster.metadata.warmup_remaining_steps"
        state[malformed_key] = torch.tensor(7, dtype=torch.int64)

        incompatible = model.load_state_dict(state, strict=False)

        self.assertEqual(incompatible.missing_keys, [])
        self.assertEqual(incompatible.unexpected_keys, [malformed_key])
        self.assertEqual(tuple(model.cluster), ("neuron_1_1_1",))
        self.assertIs(model.cluster["neuron_1_1_1"], original_neuron)
        self.assertNotIn("metadata", model.cluster)

    def test_malformed_warmup_key_does_not_hide_later_valid_warmup_state(self) -> None:
        model = self.build_cluster(capacity=1)
        model.growth_warmup_steps = 3
        original_state = model.state_dict()
        malformed_key = "cluster.metadata.warmup_remaining_steps"
        valid_key = "cluster.neuron_1_1_1.warmup_remaining_steps"
        incoming_state = original_state.__class__()
        incoming_state[malformed_key] = torch.tensor(7, dtype=torch.int64)
        incoming_state.update(original_state)
        incoming_state[valid_key] = torch.tensor(3, dtype=torch.int64)

        incompatible = model.load_state_dict(incoming_state, strict=False)

        self.assertEqual(incompatible.missing_keys, [])
        self.assertEqual(incompatible.unexpected_keys, [malformed_key])
        warmup_remaining = model.cluster["neuron_1_1_1"].warmup_remaining_steps
        self.assertEqual(warmup_remaining.dtype, torch.int64)
        self.assertEqual(int(warmup_remaining), 3)
        self.assertIn(valid_key, model.state_dict())

    def test_missing_grown_countdown_is_rejected_without_overwriting_target(
        self,
    ) -> None:
        source = self.build_cluster(capacity=2, initial=1)
        source.cluster["neuron_2_1_1"] = source.initialize_neuron(2, 1, 1)
        target = self.build_cluster(capacity=2, initial=1)
        target.growth_warmup_steps = 9
        target.cluster["neuron_2_1_1"] = target.initialize_neuron(2, 1, 1)
        child = target.cluster["neuron_2_1_1"]
        child.register_buffer(
            "warmup_remaining_steps", torch.tensor(9, dtype=torch.int64)
        )
        with pytest.raises(RuntimeError, match="Missing warmup"):
            target.load_state_dict(source.state_dict())
        self.assertIs(target.cluster["neuron_2_1_1"], child)
        self.assertEqual(int(child.warmup_remaining_steps), 9)

    def test_existing_warmup_buffer_is_loaded_without_reregistration(self) -> None:
        source = self.build_cluster(capacity=1)
        source_neuron = source.cluster["neuron_1_1_1"]
        source_neuron.register_buffer(
            "warmup_remaining_steps",
            torch.tensor(3, dtype=torch.int64),
            persistent=True,
        )
        target = self.build_cluster(capacity=1)
        target.growth_warmup_steps = 9
        target_neuron = target.cluster["neuron_1_1_1"]
        target_neuron.register_buffer(
            "warmup_remaining_steps",
            torch.tensor(9, dtype=torch.int64),
            persistent=True,
        )

        incompatible = target.load_state_dict(source.state_dict(), strict=True)

        self.assertEqual(incompatible.missing_keys, [])
        self.assertEqual(incompatible.unexpected_keys, [])
        self.assertEqual(int(target_neuron.warmup_remaining_steps), 3)

    @pytest.mark.training
    def test_checkpoint_rebuild_preserves_optimizer_parameter_order(self) -> None:
        source = self.build_cluster(capacity=5, initial=1)
        source.cluster["neuron_4_1_1"] = source.initialize_neuron(4, 1, 1)
        source.cluster["neuron_2_1_1"] = source.initialize_neuron(2, 1, 1)
        self.assertEqual(
            tuple(source.cluster),
            ("neuron_3_1_1", "neuron_4_1_1", "neuron_2_1_1"),
        )
        source_optimizer = torch.optim.Adam(source.parameters(), lr=0.01)
        sum(parameter.sum() for parameter in source.parameters()).backward()
        source_optimizer.step()
        for neuron_name, marker in (
            ("neuron_4_1_1", 4.0),
            ("neuron_2_1_1", 2.0),
        ):
            parameter = source.cluster[neuron_name].nucleus.model.weight
            source_optimizer.state[parameter]["exp_avg"].fill_(marker)

        target = self.build_cluster(capacity=5, initial=1)
        target.load_state_dict(source.state_dict(), strict=True)
        target_optimizer = torch.optim.Adam(target.parameters(), lr=0.01)
        target_optimizer.load_state_dict(source_optimizer.state_dict())

        self.assertEqual(tuple(target.cluster), tuple(source.cluster))
        for neuron_name, expected_marker in (
            ("neuron_4_1_1", 4.0),
            ("neuron_2_1_1", 2.0),
        ):
            parameter = target.cluster[neuron_name].nucleus.model.weight
            torch.testing.assert_close(
                target_optimizer.state[parameter]["exp_avg"],
                torch.full_like(parameter, expected_marker),
            )

    @pytest.mark.training
    def test_checkpoint_reorders_preexisting_topology_without_replacing_modules(
        self,
    ) -> None:
        source = self.build_cluster(capacity=5, initial=1)
        source.cluster["neuron_4_1_1"] = source.initialize_neuron(4, 1, 1)
        source.cluster["neuron_2_1_1"] = source.initialize_neuron(2, 1, 1)
        source_optimizer = torch.optim.Adam(source.parameters(), lr=0.01)
        sum(parameter.sum() for parameter in source.parameters()).backward()
        source_optimizer.step()
        for neuron_name, marker in (
            ("neuron_4_1_1", 4.0),
            ("neuron_2_1_1", 2.0),
        ):
            parameter = source.cluster[neuron_name].nucleus.model.weight
            source_optimizer.state[parameter]["exp_avg"].fill_(marker)

        target = self.build_cluster(capacity=5, initial=1)
        target.cluster["neuron_2_1_1"] = target.initialize_neuron(2, 1, 1)
        target.cluster["neuron_4_1_1"] = target.initialize_neuron(4, 1, 1)
        original_modules = dict(target.cluster.items())
        self.assertEqual(
            tuple(target.cluster),
            ("neuron_3_1_1", "neuron_2_1_1", "neuron_4_1_1"),
        )

        target.load_state_dict(source.state_dict(), strict=True)
        target_optimizer = torch.optim.Adam(target.parameters(), lr=0.01)
        target_optimizer.load_state_dict(source_optimizer.state_dict())

        self.assertEqual(tuple(target.cluster), tuple(source.cluster))
        for neuron_name, original_module in original_modules.items():
            self.assertIs(target.cluster[neuron_name], original_module)
        for neuron_name, expected_marker in (
            ("neuron_4_1_1", 4.0),
            ("neuron_2_1_1", 2.0),
        ):
            parameter = target.cluster[neuron_name].nucleus.model.weight
            torch.testing.assert_close(
                target_optimizer.state[parameter]["exp_avg"],
                torch.full_like(parameter, expected_marker),
            )


if __name__ == "__main__":
    import unittest

    unittest.main()
