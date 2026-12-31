from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import torch

from emperor.linears import LinearLayer, LinearLayerConfig
from emperor.neuron import (
    NeuronCluster,
    NeuronClusterConfig,
    NeuronClusterOptimizerSyncCallback,
    NeuronRegionConfig,
    NucleusConfig,
)
from emperor.transformer import (
    TransformerEncoderLayerConfig,
    TransformerEncoderLayerState,
)
from unit.test_neuron import ModeAwareProjectionConfig, NeuronTestCase
from unit.test_transformer import linear_stack


class TestNeuronRegions(NeuronTestCase):
    def growing(self, **options):
        template = self.full_sampler_neuron_config(coordinate_embedding_flag=True)
        region = NeuronRegionConfig(
            (2, 1, 1),
            (2, 1, 1),
            NucleusConfig(LinearLayerConfig(input_dim=4, output_dim=4, bias_flag=True)),
        )
        return replace(
            NeuronClusterConfig(
                x_axis_total_neurons=2,
                y_axis_total_neurons=1,
                z_axis_total_neurons=1,
                initial_x_axis_total_neurons=1,
                max_steps=1,
                growth_threshold=1,
                neuron_config=template,
                nucleus_regions=(region,),
            ),
            **options,
        )

    def test_initial_grid_first_match_all_axes_overrides_and_private_templates(self):
        small = NeuronRegionConfig(
            (1, 2, 2), (1, 2, 2), NucleusConfig(self.projection_config(scale=3))
        )
        wide = NeuronRegionConfig(
            (1, 1, 2), (2, 2, 2), NucleusConfig(self.projection_config(scale=2))
        )
        config = self.growing(
            y_axis_total_neurons=2,
            z_axis_total_neurons=2,
            initial_x_axis_total_neurons=2,
        )
        overrides = NeuronClusterConfig(nucleus_regions=[small, wide])
        before = deepcopy(overrides)
        cluster = config.build(overrides)
        self.assertEqual(overrides, before)
        for name, site in cluster.cluster.items():
            x, y, z = (int(axis) for axis in name.split("_")[1:])
            expected = 0.25 if z == 1 else 3 if (x, y) == (1, 2) else 2
            self.assertTrue(site.nucleus.model.weight.eq(expected).all())
            torch.testing.assert_close(
                site.coordinate_embedding, self.expected_coordinate_embedding(x, y, z)
            )
        wide.nucleus_config.model_config.scale = 9
        overrides.nucleus_regions.clear()
        cluster.cluster["neuron_2_1_2"].nucleus.model_config.scale = 7
        self.assertEqual(
            cluster.initialize_neuron(2, 1, 2).nucleus.model_config.scale, 2
        )
        self.assertEqual(cluster.cluster["neuron_2_2_2"].nucleus.model_config.scale, 2)

    def test_growth_uses_child_architecture_and_reconstructs_it_before_loading(self):
        cfg = self.growing(mitosis_initialization_flag=True, growth_warmup_steps=3)
        cluster = cfg.build().double()
        parent = cluster.cluster["neuron_1_1_1"]
        with torch.no_grad():
            for parameter in parent.terminal.parameters():
                parameter.fill_(0.125)
        sample = torch.ones(2, 4, dtype=torch.float64)
        cluster(sample)
        child = cluster.cluster["neuron_2_1_1"]
        self.assertIs(cluster.cluster["neuron_1_1_1"], parent)
        self.assertIsInstance(child.nucleus.model, LinearLayer)
        self.assertTrue(child.nucleus.model_config.bias_flag)
        self.assertTrue(all(p.eq(0.125).all() for p in child.terminal.parameters()))
        self.assertTrue(all(p.dtype == torch.float64 for p in child.parameters()))
        self.assertTrue(all(p.requires_grad for p in child.nucleus.parameters()))
        child.process_signal(sample).sum().backward()
        self.assertTrue(all(p.grad is not None for p in child.nucleus.parameters()))
        saved = deepcopy(cluster.state_dict())
        restored = (
            self.growing(mitosis_initialization_flag=True, growth_warmup_steps=3)
            .build()
            .double()
            .eval()
        )
        original = restored.cluster["neuron_1_1_1"]
        rng = torch.random.get_rng_state()
        restored.load_state_dict(saved, strict=True)
        torch.testing.assert_close(torch.random.get_rng_state(), rng)
        self.assertIs(restored.cluster["neuron_1_1_1"], original)
        recovered = restored.cluster["neuron_2_1_1"]
        self.assertIsInstance(recovered.nucleus.model, LinearLayer)
        self.assertFalse(recovered.nucleus.training)
        torch.testing.assert_close(restored.state_dict(), saved)
        torch.testing.assert_close(restored(sample), cluster.eval()(sample))

    def test_cross_region_same_shape_starts_fresh_and_students_are_never_inherited(
        self,
    ):
        region = NeuronRegionConfig(
            (2, 1, 1), (2, 1, 1), NucleusConfig(self.projection_config(scale=0.75))
        )
        for regions, expected in (((region,), 0.75), ((), 0.5)):
            with self.subTest(regions=regions):
                cluster = self.growing(
                    nucleus_regions=regions, mitosis_initialization_flag=True
                ).build()
                parent = cluster.cluster["neuron_1_1_1"]
                parent.nucleus.model.weight.detach().fill_(0.5)
                optimizer = torch.optim.SGD(cluster.parameters(), lr=0.01)
                callback = NeuronClusterOptimizerSyncCallback()
                trainer = SimpleNamespace(optimizers=[optimizer])
                callback.sync_optimizers(trainer, cluster)
                student = parent.attach_student(NucleusConfig(self.projection_config()))
                with patch.object(student, "forward", side_effect=AssertionError):
                    cluster(torch.ones(1, 4))
                child = cluster.cluster["neuron_2_1_1"]
                self.assertIsNone(child.student)
                self.assertTrue(child.nucleus.model.weight.eq(expected).all())
                callback.sync_optimizers(trainer, cluster)
                self.assertTrue(
                    set(student.parameters()).isdisjoint(
                        optimizer.param_groups[0]["params"]
                    )
                )
                restored = cluster.cfg.build()
                restored.cluster["neuron_1_1_1"].attach_student(student.cfg)
                restored.load_state_dict(cluster.state_dict(), strict=True)

    def test_unseen_roles_join_the_unique_group_on_growth_or_load(self):
        for parameterless in (True, False):
            with self.subTest(parameterless=parameterless):
                cfg = self.growing()
                if parameterless:
                    cfg.neuron_config.nucleus_config = NucleusConfig(
                        ModeAwareProjectionConfig(4)
                    )
                grown = cfg.build()
                grown(torch.ones(1, 4))
                for restore in (True, False):
                    cluster = cfg.build()
                    trainer = SimpleNamespace(
                        optimizers=[
                            torch.optim.Adam(
                                [
                                    {
                                        "params": list(cluster.parameters()),
                                        "param_names": list(
                                            dict(cluster.named_parameters())
                                        ),
                                    }
                                ]
                            )
                        ]
                    )
                    sync = NeuronClusterOptimizerSyncCallback()
                    if restore:
                        cluster.load_state_dict(grown.state_dict())
                    else:
                        sync.sync_optimizers(trainer, cluster)
                        cluster(torch.ones(1, 4))
                    sync.sync_optimizers(trainer, cluster)
                    sync.sync_optimizers(trainer, cluster)
                    group = trainer.optimizers[0].param_groups[0]
                    self.assertEqual(
                        group["param_names"], list(dict(cluster.named_parameters()))
                    )
                    self.assertEqual(
                        list(map(id, group["params"])),
                        list(map(id, cluster.parameters())),
                    )

    def test_new_roles_do_not_guess_between_optimizer_groups(self):
        cfg = self.growing()
        cfg.neuron_config.nucleus_config = NucleusConfig(
            self.lifecycle_projection_config("distinct_mitosis_parameters")
        )
        cluster = cfg.build()
        params = list(cluster.parameters())
        optimizer = torch.optim.SGD([{"params": params[:1]}, {"params": params[1:]}])
        cluster(torch.ones(1, 4))
        with self.assertWarnsRegex(UserWarning, "unique optimizer parameter group"):
            NeuronClusterOptimizerSyncCallback().sync_optimizers(
                SimpleNamespace(optimizers=[optimizer]), cluster
            )
        optimized = {id(p) for group in optimizer.param_groups for p in group["params"]}
        child = cluster.cluster["neuron_2_1_1"].nucleus.model
        self.assertFalse(any(id(p) in optimized for p in child.parameters()))

    def test_incompatible_regions_are_rejected_before_topology_or_weights_change(self):
        source = self.growing().build()
        source(torch.ones(1, 4))
        saved = source.state_dict()
        for cfg in (self.growing(), self.growing(nucleus_regions=None)):
            if cfg.nucleus_regions:
                # Identical keys and shapes, different model behavior.
                cfg.neuron_config.nucleus_config.model_config.scale = 3
            destination = cfg.build()
            before = deepcopy(destination.state_dict())
            with self.assertRaisesRegex(RuntimeError, "nucleus regions"):
                destination.load_state_dict(saved, strict=False)
            torch.testing.assert_close(destination.state_dict(), before)
            self.assertEqual(len(destination.cluster), 1)

    def test_incompatible_runtime_output_cannot_broadcast_across_routes(self):
        site = self.growing().build().initialize_neuron(2, 1, 1)
        site.nucleus.model = torch.nn.Linear(4, 1)
        with self.assertRaisesRegex(ValueError, "signal shape"):
            site.process_signal_state(torch.ones(2, 4))

        state = TransformerEncoderLayerState(torch.ones(2, 3, 4))
        with patch.object(site.nucleus, "forward", return_value=state.hidden):
            with self.assertRaisesRegex(TypeError, "sequence state type"):
                site(state)
        wrong = replace(state, hidden=state.hidden[..., :1])
        with patch.object(site.nucleus, "forward", return_value=wrong):
            with self.assertRaisesRegex(ValueError, "feature dimensions"):
                site(state)

    def test_bad_regions_fail_before_parameter_allocation_even_outside_initial_grid(
        self,
    ):
        region = self.growing().nucleus_regions[0]
        cases = (
            (region, TypeError, "ordered"),
            ([None], TypeError, "NeuronRegionConfig"),
            ([replace(region, minimum=(1, 2))], TypeError, "corners"),
            ([replace(region, minimum=(True, 1, 1))], TypeError, "integer"),
            ([replace(region, minimum=(0, 1, 1))], ValueError, "positive"),
            ([replace(region, maximum=(1, 1, 1))], ValueError, "bounds"),
            ([replace(region, maximum=(2, 1, 2))], ValueError, "capacity"),
            ([replace(region, nucleus_config=None)], TypeError, "NucleusConfig"),
            (
                [
                    replace(
                        region,
                        nucleus_config=NucleusConfig(
                            TransformerEncoderLayerConfig(embedding_dim=8)
                        ),
                    )
                ],
                ValueError,
                "embedding_dim",
            ),
            (
                [replace(region, nucleus_config=NucleusConfig())],
                ValueError,
                "model_config",
            ),
            (
                [replace(region, nucleus_config=NucleusConfig(linear_stack(4, 2)))],
                ValueError,
                "feature dimension",
            ),
        )
        for regions, exception, message in cases:
            with self.subTest(message=message):
                rng = torch.random.get_rng_state()
                with self.assertRaisesRegex(exception, message):
                    self.growing(nucleus_regions=regions).build()
                torch.testing.assert_close(torch.random.get_rng_state(), rng)

    def test_empty_regions_preserve_uniform_growth_weights_rng_and_trace(self):
        seed = torch.random.get_rng_state()
        normal = self.growing(nucleus_regions=None).build()
        expected, loss, trace = normal(torch.ones(1, 4), return_trace=True)
        expected_rng = torch.random.get_rng_state()
        self.assertNotIn("region_identity", normal.state_dict())
        torch.random.set_rng_state(seed)
        empty = NeuronCluster(self.growing(), NeuronClusterConfig(nucleus_regions=[]))
        result, actual_loss, actual_trace = empty(torch.ones(1, 4), return_trace=True)
        torch.testing.assert_close(torch.random.get_rng_state(), expected_rng)
        torch.testing.assert_close((result, actual_loss), (expected, loss))
        torch.testing.assert_close(
            actual_trace.entry_selected_coordinates, trace.entry_selected_coordinates
        )
        torch.testing.assert_close(normal.state_dict(), empty.state_dict())
        empty.load_state_dict(normal.state_dict(), strict=True)
