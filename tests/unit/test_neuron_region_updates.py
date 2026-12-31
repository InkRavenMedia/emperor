from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from emperor.neuron import NeuronClusterOptimizerSyncCallback
from unit import test_neuron_regions
from unit.test_neuron import ScriptedSampler
from unit.test_neuron_student_usage import route_to


def routed_cluster(**policy):
    template = test_neuron_regions.TestNeuronRegions().growing(
        initial_x_axis_total_neurons=2, growth_threshold=None
    )
    region = replace(template.nucleus_regions[0], freeze_after_batches=1, **policy)
    cluster = replace(
        template,
        neuron_config=replace(template.neuron_config, coordinate_embedding_flag=False),
        nucleus_regions=(region,),
    ).build()
    cluster.entry_sampler = ScriptedSampler([0], [1.0])
    first, second = cluster.cluster.values()
    route_to(first, (2, 1, 1))
    with torch.no_grad():
        second.nucleus.model.weight_params.copy_(torch.eye(4))
    return cluster, first, second


@pytest.mark.parametrize("detach", [False, True])
def test_periodic_updates_only_detach_hidden_on_frozen_batches(detach):
    cluster, first, second = routed_cluster(
        update_interval_batches=2, detach_frozen_output=detach
    )
    for batch in range(1, 7):
        cluster.zero_grad(set_to_none=True)
        inputs = torch.ones(2, 4, requires_grad=True)
        outputs, _ = cluster(inputs)
        torch.testing.assert_close(outputs, torch.ones_like(inputs))
        assert second.processed_batches.item() == batch
        weight = second.nucleus.model.weight_params
        assert weight.requires_grad
        # A downstream readout keeps backward valid even for detached outputs.
        readout = torch.ones(4, requires_grad=True)
        (outputs @ readout).sum().backward()
        updating = batch in (1, 3, 5)
        if updating:
            torch.testing.assert_close(weight.grad, torch.full_like(weight, 2))
        else:
            assert weight.grad is None
        upstream = first.nucleus.model.weight
        if detach and not updating:
            for grad in (inputs.grad, upstream.grad):
                assert grad is None or grad.count_nonzero() == 0
        else:
            torch.testing.assert_close(inputs.grad, torch.ones_like(inputs))
            torch.testing.assert_close(upstream.grad, torch.full_like(upstream, 2))


@pytest.mark.training
def test_frozen_site_skips_adamw_momentum_and_decay_until_explicit_resume():
    cluster, first, second = routed_cluster()
    optimizer = torch.optim.AdamW(cluster.parameters(), lr=0.01, weight_decay=0.1)
    inputs = torch.ones(2, 4)
    earlier = first.nucleus.model.weight
    weight = second.nucleus.model.weight_params
    bias = second.nucleus.model.bias_params
    cluster(inputs)[0].sum().backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    for parameter in (weight, bias):
        assert optimizer.state[parameter]["exp_avg"].count_nonzero() > 0

    bias.requires_grad_(False)
    original_flags = {p: p.requires_grad for p in second.parameters()}
    before = {p: p.detach().clone() for p in second.parameters()}
    state = {p: deepcopy(optimizer.state.get(p, {})) for p in second.parameters()}
    previous = earlier.detach().clone()
    # Stale gradients would let AdamW update even a non-trainable parameter.
    for p in second.parameters():
        p.grad = torch.ones_like(p)
    outputs, _ = cluster(inputs)
    assert {p: p.requires_grad for p in second.parameters()} == original_flags
    outputs.sum().backward()
    assert all(p.grad is None for p in second.parameters())
    optimizer.step()
    assert not torch.equal(previous, earlier)
    for p in second.parameters():
        assert torch.equal(before[p], p)
        torch.testing.assert_close(optimizer.state.get(p, {}), state[p], rtol=0, atol=0)

    optimizer.zero_grad(set_to_none=True)
    cluster.resume_updates(2, 1, 1)
    cluster(inputs)[0].sum().backward()
    assert weight.grad is not None
    assert not bias.requires_grad and bias.grad is None
    optimizer.step()
    assert not torch.equal(before[weight], weight)
    assert torch.equal(before[bias], bias)
    torch.testing.assert_close(optimizer.state[bias], state[bias], rtol=0, atol=0)


def test_frozen_and_resumed_eligibility_survives_reload_and_eval():
    cluster, _, site = routed_cluster()
    inputs = torch.ones(3, 4)
    cluster(inputs)
    assert site.processed_batches.item() == 1
    assert not site.updates_resumed
    saved = deepcopy(cluster.state_dict())
    assert not any("student" in key for key in saved)
    restored, _, recovered = routed_cluster()
    restored.load_state_dict(saved)
    weight = recovered.nucleus.model.weight_params
    restored.eval()(inputs)[0].sum().backward()
    assert weight.grad is not None
    assert recovered.processed_batches.item() == 1
    restored.train()(inputs)[0].sum().backward()
    assert weight.grad is None
    assert recovered.processed_batches.item() == 2
    restored.resume_updates(2, 1, 1)
    cluster.load_state_dict(restored.state_dict())
    cluster(inputs)[0].sum().backward()
    assert site.nucleus.model.weight_params.grad is not None
    assert site.updates_resumed and site.processed_batches.item() == 3
    for field in ("processed_batches", "updates_resumed"):
        bad = saved.copy()
        del bad[f"cluster.neuron_2_1_1.{field}"]
        with pytest.raises(RuntimeError, match=field):
            cluster.load_state_dict(bad, strict=False)


def test_failed_frozen_visit_restores_eligibility_and_flags():
    from unittest.mock import patch

    cluster, _, site = routed_cluster(detach_frozen_output=True)
    site.processed_batches.fill_(1)
    original = [p.requires_grad for p in site.parameters()]
    with (
        patch.object(site.nucleus, "forward", side_effect=ValueError("broken")),
        pytest.raises(ValueError, match="broken"),
    ):
        cluster(torch.ones(1, 4))
    assert site.processed_batches.item() == 1
    assert (
        not site.detach_output
        and [p.requires_grad for p in site.parameters()] == original
    )


@pytest.mark.parametrize(
    "policy,error",
    [
        ({"freeze_after_batches": False}, TypeError),
        ({"freeze_after_batches": -1}, ValueError),
        ({"freeze_after_batches": 1, "update_interval_batches": 0}, ValueError),
        ({"freeze_after_batches": 1, "detach_frozen_output": 1}, TypeError),
        ({"update_interval_batches": 2}, ValueError),
        ({"detach_frozen_output": True}, ValueError),
    ],
)
def test_invalid_update_schedule_rejected(policy, error):
    cfg = test_neuron_regions.TestNeuronRegions().growing()
    cfg.nucleus_regions = (replace(cfg.nucleus_regions[0], **policy),)
    with pytest.raises(error):
        cfg.build()


def test_freezing_rejects_local_feedback_and_checkpoint_recomputation():
    from torch.utils.checkpoint import checkpoint

    from unit.test_neuron_local_routing import _local_tensor_config

    cluster, _, site = routed_cluster()
    with pytest.raises(ValueError, match="local learning"):
        _local_tensor_config(nucleus_regions=cluster.nucleus_regions).build()
    inputs = torch.ones(2, 4, requires_grad=True)
    outputs, _ = checkpoint(cluster, inputs, use_reentrant=True)
    with pytest.raises(RuntimeError, match="activation checkpoint"):
        outputs.sum().backward()
    assert site.processed_batches.item() == 1


def test_optimizer_sync_rejects_accumulation_with_regional_freezing():
    cluster, _, _ = routed_cluster()
    cluster.automatic_optimization = True
    trainer = SimpleNamespace(accumulate_grad_batches=2, strategy=None)
    with pytest.raises(RuntimeError, match="accumulate_grad_batches=1"):
        NeuronClusterOptimizerSyncCallback().setup(trainer, cluster, "fit")
