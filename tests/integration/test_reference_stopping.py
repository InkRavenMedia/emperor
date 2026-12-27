import pytest
import torch

from integration.test_prediction_stopping import classifier


def test_repeated_calibration_rank_cap_and_leakage():
    from emperor.halting import ExitIdentity, SpikeCPConfig

    identity = ExitIdentity("model", ("a", "b", "c"), "normalized", 2)
    truth = torch.tensor(
        [[0.8, 0.9], [0.7, 0.85], [0.5, 0.7], [0.4, 0.3]], dtype=torch.float64
    )
    logits = torch.stack((truth, (1 - truth) / 2, (1 - truth) / 2), -1).log()
    logits[-1, 1] = torch.tensor([0.3, 0.3, 0.4], dtype=torch.float64).log()
    policy = SpikeCPConfig(target=0.6, max_size=1)
    calibration = policy.calibrate(
        identity, ("1", "2", "3", "4"), logits, torch.zeros(4, dtype=torch.long)
    )
    with pytest.raises(ValueError):
        calibration.start(identity, ("1",))
    run = calibration.start(identity, ("5", "6"))
    assert run.observe(
        torch.tensor([[0.4, 0.4, 0.2], [0.34, 0.33, 0.33]], dtype=torch.float64).log()
    ).tolist() == [False, True]
    assert run.observe(
        torch.tensor([[0.3, 0.3, 0.4], [0.9, 0.05, 0.05]], dtype=torch.float64).log()
    ).all()
    assert run.sets.tolist() == [[True, True, True], [False, False, False]]
    assert run.depths.tolist() == [2, 1]


def test_calibrated_model_inference_and_stale_state():
    from emperor.halting import ExitIdentity, SpikeCPConfig

    model, calls = classifier(None)
    signature = ExitIdentity.capture(model, tuple(map(str, range(10))), "mnist", 4)
    cfg = SpikeCPConfig(target=0.1, max_size=1)
    logits = torch.zeros(6, 4, 10)
    logits[:, :, 0] = 50.0
    calibration = cfg.calibrate(
        signature, tuple(map(str, range(6))), logits, torch.zeros(6, dtype=torch.long)
    )
    with calibration.bind(model, signature, ("x", "y")) as run:
        model(torch.ones(2, 1, 28, 28))
    assert calls == [2]
    assert not run.sets.any()
    with torch.no_grad():
        next(model.parameters()).add_(1.0)
    with pytest.raises(ValueError, match="stale"):
        with calibration.bind(model, signature, ("x", "y")):
            pytest.fail()


def test_raee_confidence_and_distance_votes():
    from emperor.halting import ExitIdentity, RetrievalExitConfig

    identity = ExitIdentity("model", ("a", "b"), "normalized", 2)
    keys = torch.tensor([[1.0, 0.0], [1.0, 1.0]])
    confidence = torch.tensor([[0.9, 0.95], [0.92, 0.89]], dtype=torch.float64)
    logits = torch.stack((confidence, 1 - confidence), -1).log()
    boundary = logits[0, 0].softmax(-1)[0].item()
    cfg = RetrievalExitConfig(neighbors=2, confidence_threshold=boundary)
    index = cfg.index(
        identity, ("a", "b"), keys, logits, torch.zeros(2, dtype=torch.long)
    )
    assert index.start(identity, ("c", "d", "e")).select(
        torch.tensor([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])
    ).tolist() == [1, 2, 1]
    with pytest.raises(ValueError):
        index.start(identity, ("b",))


def test_retrieval_exit_uses_input_keys_and_skips_all_probes():
    from emperor.halting import ExitIdentity, RetrievalExitConfig

    model, calls = classifier(None, local=True)
    identity = ExitIdentity.capture(model, tuple(map(str, range(10))), "mnist", 4)
    keys = torch.zeros(2, 40)
    logits = torch.zeros(2, 4, 10)
    logits[:, 1, 0] = 50.0
    index = RetrievalExitConfig(neighbors=2).index(
        identity, ("1", "2"), keys, logits, torch.zeros(2, dtype=torch.long)
    )
    heads = []
    model.output.register_forward_hook(lambda m, x, y: heads.append(1))
    with index.bind(model, identity, ("x", "y")) as run:
        model(torch.ones(2, 1, 28, 28))
    assert run.depths.tolist() == [2, 2]
    assert calls == [2, 2]
    assert len(heads) == 1


@pytest.mark.parametrize("floating", [False, True])
def test_retrieval_canonicalizes_padding_before_selecting_depth(floating):
    from emperor.halting import ExitIdentity, RetrievalExitConfig, TaskReadout
    from emperor.neuron import NeuronCluster
    from emperor.transformer import TransformerEncoderLayerState

    model, calls = classifier(None)
    cluster = next(m for m in model.modules() if isinstance(m, NeuronCluster))
    identity = ExitIdentity.capture(model, tuple(map(str, range(10))), "mnist", 4)
    keys = torch.zeros(2, 5, cluster.input_dim)
    keys[1, 1] = 100
    logits = torch.zeros(2, 4, 10)
    logits[0, 0, 0] = logits[1, 2, 0] = 50
    index = RetrievalExitConfig(neighbors=1).index(
        identity,
        ("ref0", "ref1"),
        keys.flatten(1),
        logits,
        torch.zeros(2, dtype=torch.long),
    )
    hidden = keys.clone()
    hidden[0, 1] = torch.nan
    mask = torch.zeros(2, 5, dtype=torch.bool)
    mask[:, 1] = True
    if floating:
        mask = torch.zeros_like(mask, dtype=torch.float).masked_fill(mask, -torch.inf)
    state = TransformerEncoderLayerState(hidden=hidden, key_padding_mask=mask)
    with (
        index.bind(model, identity, ("x", "y")) as run,
        TaskReadout.bind(model._predict),
    ):
        cluster(state)
    assert run.depths.tolist() == [1, 1]
    assert calls == [2]
    assert torch.isnan(hidden[0, 1]).all() and (hidden[1, 1] == 100).all()


def test_reference_rejects_multiple_tensor_routes_per_id_before_a_visit():
    from emperor.halting import ExitIdentity, RetrievalExitConfig, TaskReadout
    from integration.test_tensor_stopping import _classifier
    from models.catalog import model_package

    model, cluster, neuron = _classifier(model_package("linears/linear"), None)
    identity = ExitIdentity.capture(model, tuple(map(str, range(10))), "mnist", 4)
    hidden = torch.zeros(2, 3, cluster.input_dim)
    index = RetrievalExitConfig(neighbors=1).index(
        identity,
        ("a", "b"),
        hidden.flatten(1),
        torch.zeros(2, 4, 10),
        torch.zeros(2, dtype=torch.long),
    )
    visits = []
    neuron.register_forward_pre_hook(lambda module, args: visits.append(1))
    with pytest.raises(ValueError, match="one tensor row"):
        with index.bind(model, identity, ("x", "y")), TaskReadout.bind(model.forward):
            cluster(hidden)
    assert not visits


def test_retrieval_rejects_modified_index():
    from emperor.halting import ExitIdentity, RetrievalExitConfig

    identity = ExitIdentity("model", ("a", "b"), "normalized", 2)
    index = RetrievalExitConfig(neighbors=1).index(
        identity,
        ("ref",),
        torch.zeros(1, 2),
        torch.zeros(1, 2, 2),
        torch.zeros(1, dtype=torch.long),
    )
    index.keys.add_(1)
    with pytest.raises(ValueError, match="modified"):
        index.start(identity, ("x",))


def test_reference_validation_precedes_scoring_and_preserves_input_state():
    from emperor.halting import ExitIdentity, SpikeCPConfig

    class RejectingValidator(ExitIdentity.VALIDATOR):
        @staticmethod
        def validate_labeled_samples(identity, ids, logits, labels):
            raise RuntimeError("rejected calibration inputs")

    class RejectingIdentity(ExitIdentity):
        VALIDATOR = RejectingValidator

    identity = RejectingIdentity("model", ("a", "b"), "normalized", 2)
    samples = ("a", "b")
    policy = SpikeCPConfig(target=0.5, max_size=3)
    logits = torch.ones(2, 2, 2)
    labels = torch.tensor([1, 0])
    with pytest.raises(ValueError, match="unique nonempty sample identifiers"):
        policy.calibrate(identity, ("a", "a"), logits, labels)
    with pytest.raises(RuntimeError, match="rejected calibration inputs"):
        policy.calibrate(identity, samples, logits, labels)
    torch.testing.assert_close(logits, torch.ones_like(logits))
    assert labels.tolist() == [1, 0]
