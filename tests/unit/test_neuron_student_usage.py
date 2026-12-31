from dataclasses import replace
from unittest.mock import patch

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from emperor.linears import LinearLayerConfig
from emperor.neuron import NeuronRegionConfig, NucleusConfig
from unit import test_neuron_regions
from unit.test_neuron import ScriptedSampler


def usage_config(**options):
    template = test_neuron_regions.TestNeuronRegions().growing(**options)
    region = NeuronRegionConfig(
        minimum=(1, 1, 1),
        maximum=(2, template.y_axis_total_neurons, 1),
        nucleus_config=template.neuron_config.nucleus_config,
        student_after_batches=5,
        student_config=NucleusConfig(
            LinearLayerConfig(input_dim=4, output_dim=4, bias_flag=True)
        ),
    )
    return replace(template, nucleus_regions=(region,))


def route_to(site, coordinate):
    index = site.terminal.neuron_connections.tolist().index(list(coordinate))
    site.terminal.sampler = ScriptedSampler([index], [1.0])


def test_growth_does_not_count_birth_or_warmup_reference_as_processed_batches():
    cluster = usage_config(
        y_axis_total_neurons=2,
        growth_local_maturity_flag=True,
        growth_warmup_steps=4,
        max_total_growths=1,
    ).build()
    cluster.entry_sampler = ScriptedSampler([0], [1.0])
    first, second = cluster.cluster.values()
    route_to(first, (1, 2, 1))
    inputs = torch.ones(3, 4)
    cluster(inputs)
    assert len(cluster.cluster) == 3
    assert first.processed_batches.item() == second.processed_batches.item() == 1
    child = next(
        site for site in cluster.cluster.values() if site not in (first, second)
    )
    assert child.processed_batches.item() == 0

    # Reach the child from the other entry so its birth parent is reference-only.
    parent_index = cluster.entry_coordinates.tolist().index(
        child.growth_parent_coordinate.tolist()
    )
    parent, sender = ((first, second), (second, first))[parent_index]
    assert parent.batch_counter.item() == 0
    cluster.entry_sampler = ScriptedSampler([1 - parent_index], [1.0])
    route_to(sender, (2, child.terminal.y_axis_position, 1))
    with patch.object(parent.nucleus, "forward", wraps=parent.nucleus.forward) as ref:
        cluster(inputs)
    ref.assert_called_once()
    assert parent.processed_batches.item() == 1
    assert sender.processed_batches.item() == 2
    assert child.processed_batches.item() == 1


def test_revisits_count_once_and_eval_and_empty_batches_do_not_count():
    cluster = usage_config(growth_threshold=None, max_steps=2).build()
    site = cluster.cluster["neuron_1_1_1"]
    route_to(site, (1, 1, 1))
    inputs = torch.ones(3, 4)
    cluster.eval()(inputs)
    cluster.train()(inputs[:0])
    assert site.processed_batches.item() == 0
    cluster(inputs)
    assert site.batch_counter.item() == 3
    assert site.processed_batches.item() == 1
    saved = site.state_dict()["processed_batches"]
    assert saved.dtype == torch.long and saved.shape == ()


def test_reentrant_checkpoint_counts_the_forward_only():
    cluster = usage_config(growth_threshold=None).build()
    site = cluster.cluster["neuron_1_1_1"]
    route_to(site, (2, 1, 1))
    inputs = torch.ones(3, 4, requires_grad=True)
    with patch.object(site.nucleus, "forward", wraps=site.nucleus.forward) as run:
        outputs, _ = checkpoint(cluster, inputs, use_reentrant=True)
        assert site.processed_batches.item() == 1
        outputs.sum().backward()
    assert run.call_count == 2
    assert inputs.grad is not None
    assert site.processed_batches.item() == 1


def test_preparation_during_a_visit_is_rejected_and_can_retry_between_batches():
    cluster = usage_config(growth_threshold=None).build()
    site = cluster.cluster["neuron_1_1_1"]
    route_to(site, (2, 1, 1))
    inputs = torch.ones(3, 4)
    for _ in range(5):
        cluster(inputs)
    assert site.processed_batches.item() == 5
    assert site.student is None

    def prepare_during_visit(module, args):
        cluster.prepare_student(1, 1, 1)

    with (
        site.nucleus.register_forward_pre_hook(prepare_during_visit),
        pytest.raises(RuntimeError, match="between batches"),
    ):
        cluster(inputs)
    assert site.student is None
    assert site.processed_batches.item() == 5
    cluster.prepare_student(1, 1, 1)
    assert site.student is not None


@pytest.mark.parametrize(
    "change,error,match",
    [
        (dict(student_config=None), ValueError, "together"),
        (dict(student_after_batches=None), ValueError, "together"),
        (dict(student_after_batches=False), TypeError, "integer"),
        (dict(student_after_batches=0), ValueError, "positive"),
        (dict(student_config=object()), TypeError, "NucleusConfig"),
        (
            dict(
                student_config=NucleusConfig(
                    LinearLayerConfig(input_dim=4, output_dim=2)
                )
            ),
            ValueError,
            "feature dimension",
        ),
    ],
)
def test_invalid_target_or_threshold_rejected_at_configuration(change, error, match):
    cfg = usage_config()
    cfg.nucleus_regions = (replace(cfg.nucleus_regions[0], **change),)
    with pytest.raises(error, match=match):
        cfg.build()


def test_restore_individual_progress_before_and_after_preparation_and_growth():
    cfg = usage_config(mitosis_initialization_flag=True)
    source = cfg.build().double()
    source(torch.ones(3, 4, dtype=torch.float64))
    parent, child = source.cluster.values()
    assert parent.processed_batches.item() == 1
    assert child.processed_batches.item() == 0
    child.processed_batches.fill_(5)

    ready = cfg.build().double()
    ready.load_state_dict(source.state_dict(), strict=True)
    parent, child = ready.cluster.values()
    assert parent.processed_batches.item() == 1
    assert child.processed_batches.item() == 5
    assert child.student is None and ready.prepare_student(1, 1, 1) is None
    with pytest.raises(RuntimeError, match="prepare_student"):
        parent.attach_student(cfg.nucleus_regions[0].student_config)
    random_state = torch.random.get_rng_state()
    student = ready.prepare_student(2, 1, 1)
    assert student is not None
    torch.testing.assert_close(torch.random.get_rng_state(), random_state)
    with torch.no_grad():
        for p in student.parameters():
            p.fill_(0.42)
    saved = ready.state_dict()

    for destination in (source, cfg.build().double().eval()):
        random_state = torch.random.get_rng_state()
        destination.load_state_dict(saved, strict=True)
        torch.testing.assert_close(torch.random.get_rng_state(), random_state)
        first, recovered = destination.cluster.values()
        assert first.student is None
        assert recovered.student is not None
        assert recovered.student.training == destination.training
        assert destination.prepare_student(2, 1, 1) is None
        torch.testing.assert_close(destination.state_dict(), saved)
        probe = torch.ones(3, 4, dtype=torch.float64)
        torch.testing.assert_close(
            recovered.imitation_loss(probe), child.imitation_loss(probe)
        )
        assert recovered.processed_batches.item() == 5
        attached = recovered.student
        destination.load_state_dict(saved, strict=True)
        assert recovered.student is attached


def test_reject_invalid_student_state_before_modifying_grid():
    cfg = usage_config()
    source = cfg.build()
    source(torch.ones(3, 4))
    child = source.cluster["neuron_2_1_1"]
    child.processed_batches.fill_(5)
    without = source.state_dict()
    source.prepare_student(2, 1, 1)
    saved = source.state_dict()
    counter = "cluster.neuron_2_1_1.processed_batches"
    weight = next(k for k in saved if ".student." in k)
    for change, message in (
        ({counter: torch.tensor(-1)}, "invalid counter"),
        ({counter: torch.tensor(4)}, "threshold"),
        ({weight: torch.ones(1, 2, 3)}, "student parameter"),
    ):
        destination = cfg.build()
        with pytest.raises(RuntimeError, match=message):
            destination.load_state_dict(saved | change, strict=False)
        assert len(destination.cluster) == 1

    with pytest.raises(RuntimeError, match="fresh site"):
        source.load_state_dict(without)
    cfg.nucleus_regions[0].student_after_batches += 1
    with pytest.raises(RuntimeError, match="nucleus regions"):
        cfg.build().load_state_dict(saved)


def test_prepare_refuses_inference_backward_and_multiple_ranks():
    cluster = usage_config(growth_threshold=None).build()
    site = cluster.cluster["neuron_1_1_1"]
    site.processed_batches.fill_(5)
    with torch.inference_mode(), pytest.raises(RuntimeError, match="between batches"):
        cluster.prepare_student(1, 1, 1)
    x = torch.ones(2, 4, requires_grad=True)
    with (
        x.register_hook(lambda _: cluster.prepare_student(1, 1, 1)),
        pytest.raises(RuntimeError, match="between batches"),
    ):
        x.sum().backward()
    with (
        patch("torch.distributed.is_available", return_value=True),
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=2),
    ):
        with pytest.raises(ValueError, match="single-rank"):
            cluster.prepare_student(1, 1, 1)
        with pytest.raises(ValueError, match="single-rank"):
            cluster(torch.ones(2, 4))
    assert site.student is None and site.processed_batches.item() == 5
