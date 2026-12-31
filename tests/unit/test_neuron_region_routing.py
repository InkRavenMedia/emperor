"""Exercise the ViT example's real processors with deterministic route decisions."""

from copy import deepcopy
from unittest.mock import patch

import pytest
import torch

from emperor.layers import TinyRecursiveModelRecurrentConfig
from emperor.transformer import TransformerEncoderLayerState
from unit.test_neuron import ScriptedSampler
from unit.test_neuron_region_encoders import square_ring_config


@torch.no_grad()
def test_core_halt_skips_all_outer_processors_and_only_continuing_rows_reach_outer_ring():
    cluster = square_ring_config().build().eval()
    # Make the path available, without requiring any particular growth order.
    for x in (11, 10, 8, 9):
        cluster.add_neuron(
            cluster.cluster, f"neuron_{x}_6_1", cluster.initialize_neuron(x, 6, 1)
        )
    far = cluster.cluster["neuron_10_6_1"]
    assert isinstance(far.nucleus.model_config, TinyRecursiveModelRecurrentConfig)
    center = cluster.entry_coordinates.tolist().index([6, 6, 1])
    cluster.entry_sampler = ScriptedSampler([center], [1.0])
    visits = []
    for x in range(6, 12):
        site = cluster.cluster[f"neuron_{x}_6_1"]
        site.nucleus.register_forward_pre_hook(
            lambda module, args, x=x: visits.append((x, len(args[0].hidden)))
        )
        if x < 11:
            # Use only legal connections of this site's actual terminal.
            index = site.terminal.neuron_connections.tolist().index([x + 1, 6, 1])
            site.terminal.sampler = ScriptedSampler([index], [1.0])

    def gate(hidden):
        # Stick-breaking logits for (continue, halt). Row zero always exits.
        logits = hidden.new_zeros(len(hidden), 2)
        logits[0, 1] = 20
        logits[1:, 0] = 20
        return logits

    state = TransformerEncoderLayerState(torch.randn(2, 5, 8))
    with patch.object(cluster.halting_model.halting_gate_model, "forward_hidden", gate):
        early, trace = cluster(
            TransformerEncoderLayerState(state.hidden[:1]), return_trace=True
        )
        assert trace.entry_halt_mask.tolist() == [True]
        assert not trace.steps
        assert visits == [(6, 1)]
        visits.clear()
        mixed, trace = cluster(state, return_trace=True)
    assert trace.entry_halt_mask.tolist() == [True, False]
    assert visits == [(6, 2), (7, 1), (8, 1), (9, 1), (10, 1), (11, 1)]
    assert len(trace.steps) == cluster.max_steps == 5
    assert torch.isfinite(mixed.hidden).all()
    torch.testing.assert_close(mixed.hidden[:1], early.hidden)


@torch.no_grad()
def test_regional_checkpoint_preserves_distinct_recurrent_models_and_limits():
    cfg = square_ring_config()
    cluster = cfg.build().eval()
    state = TransformerEncoderLayerState(torch.randn(1, 5, 8))
    names = []
    for x in (8, 9, 10, 11):
        name = f"neuron_{x}_6_1"
        names.append(name)
        site = cluster.initialize_neuron(x, 6, 1)
        cluster.add_neuron(cluster.cluster, name, site)
        site(state)
    saved = deepcopy(cluster.state_dict())
    restored = square_ring_config().build().eval()
    restored.load_state_dict(saved, strict=True)
    assert tuple(restored.cluster) == tuple(cluster.cluster)
    for name in names:
        original = cluster.cluster[name]
        recovered = restored.cluster[name]
        assert type(recovered.nucleus.model) is type(original.nucleus.model)
        torch.testing.assert_close(recovered(state).hidden, original(state).hidden)
    # A different future maximum can have exactly the same parameter shapes.
    changed = square_ring_config()
    changed.nucleus_regions[2].nucleus_config.model_config.max_steps = 9
    incompatible = changed.build()
    with pytest.raises(RuntimeError, match="nucleus regions"):
        incompatible.load_state_dict(saved)
    assert len(incompatible.cluster) == 9
