"""Training-only guidance through BERT's actual MLM and NSP task."""

from copy import deepcopy
from dataclasses import replace
from unittest.mock import patch

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from emperor.supervision import (
    Comparison,
    DifficultyPredictionSupervisionConfig,
    EmbeddingReconstructionSupervisionConfig,
    FuturePredictionSupervisionConfig,
    GradientOptions,
    MaskingConfig,
    MaskingOptions,
    MaskingScopeOptions,
    PredictorConfig,
    PredictorOptions,
    RelationalDistillationSupervisionConfig,
    SupervisionBatch,
    SupervisionLossOptions,
    SupervisionOptions,
    SupervisionPlan,
    SupervisionSite,
    TeacherConfig,
    TeacherOptions,
)
from models.catalog import model_package

PACKAGES = (
    "bert/linear",
    "bert/linear_adaptive",
    "bert/expert_linear",
    "bert/expert_linear_adaptive",
)
SETTINGS = dict(
    batch_size=2,
    input_dim=32,
    output_dim=32,
    hidden_dim=8,
    sequence_length=10,
    stack_num_layers=1,
    attn_num_heads=2,
    embedding_dropout_probability=0.0,
    stack_dropout_probability=0.0,
)


def _build(*objectives, package_name="bert/linear", **overrides):
    package = model_package(package_name)
    if objectives:
        overrides["output_supervision_configs"] = objectives
    config = package.build_configuration(config_overrides={**SETTINGS, **overrides})
    return package.build_model(config).train()


def _batch():
    # First row has one [MASK], one random replacement and a selected unchanged
    # word. The second row contains a contiguous span and trailing padding.
    ids = torch.tensor(
        [[2, 4, 8, 9, 3, 10, 11, 3, 0, 0], [2, 4, 4, 4, 3, 6, 3, 0, 0, 0]]
    )
    labels = torch.full_like(ids, -100)
    labels[0, 1:4] = torch.tensor([20, 21, 9])
    labels[1, 1:4] = torch.tensor([22, 23, 24])
    segments = torch.tensor(
        [[0, 0, 0, 0, 0, 1, 1, 1, 0, 0], [0, 0, 0, 0, 0, 1, 1, 0, 0, 0]]
    )
    return ids, labels, ids.ne(0).long(), segments, torch.tensor([0, 1])


class _Capture:
    def __init__(self):
        self.inputs = []

    def before(self, module: nn.Module, args: tuple[object, ...]):
        self.inputs.append(args[0])


@pytest.mark.parametrize("package_name", PACKAGES)
def test_full_task_adds_guidance_once_without_changing_student_logits(package_name):
    torch.manual_seed(1001)
    baseline = _build(package_name=package_name)
    torch.manual_seed(1001)
    model = _build(
        EmbeddingReconstructionSupervisionConfig(weight=0.4),
        package_name=package_name,
    )
    batch = _batch()
    ids, labels, attention, segments, nsp = batch
    clean = ids.clone()
    clean[0, 1:3] = torch.tensor([20, 21])
    clean[1, 1:4] = torch.tensor([22, 23, 24])
    capture = _Capture()
    state = torch.random.get_rng_state()
    with baseline.mlm_dense.register_forward_pre_hook(capture.before):
        with torch.no_grad():
            baseline(clean, attention, segments)
        torch.random.set_rng_state(state)
        ordinary = baseline._model_step_outputs(batch)
    after_task = torch.random.get_rng_state()
    target, student = capture.inputs
    row_a = F.smooth_l1_loss(student[0, 1:3], target[0, 1:3])
    row_b = F.smooth_l1_loss(student[1, 1:4], target[1, 1:4])
    expected = 0.4 * (row_a + row_b) / 2
    torch.random.set_rng_state(state)
    heads = _Capture()
    stack = _Capture()
    with (
        model.mlm_dense.register_forward_pre_hook(heads.before),
        model.transformer.register_forward_pre_hook(stack.before),
    ):
        result = model._model_step_outputs(batch)
    (packed,) = stack.inputs
    assert packed.hidden.shape == (4, 10, 8)
    assert torch.equal(packed.key_padding_mask, ~attention.bool().repeat(2, 1))
    assert len(heads.inputs) == 1
    torch.testing.assert_close(torch.random.get_rng_state(), after_task)
    torch.testing.assert_close(
        result.mlm_logits, ordinary.mlm_logits, rtol=1e-5, atol=3e-6
    )
    torch.testing.assert_close(
        result.nsp_logits, ordinary.nsp_logits, rtol=1e-5, atol=3e-6
    )
    torch.testing.assert_close(result.mlm_labels, labels)
    torch.testing.assert_close(
        result.mlm_loss, F.cross_entropy(result.mlm_logits.transpose(1, 2), labels)
    )
    torch.testing.assert_close(result.nsp_loss, F.cross_entropy(result.nsp_logits, nsp))
    assert expected.item() > 0
    if "expert" in package_name:
        assert ordinary.auxiliary_loss.item() > 0
    torch.testing.assert_close(
        result.auxiliary_loss, ordinary.auxiliary_loss + expected
    )
    torch.testing.assert_close(result.total_loss, ordinary.total_loss + expected)
    result.total_loss.backward()
    assert all(
        p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()
    )


@pytest.mark.parametrize("joint", (False, True))
def test_task_guidance_reaches_encoder_and_obeys_reference_gradient_policy(joint):
    teacher = TeacherConfig(gradient=GradientOptions.BOTH) if joint else None
    model = _build(EmbeddingReconstructionSupervisionConfig(teacher_config=teacher))
    capture = _Capture()
    with model.supervision.objectives[0].register_forward_pre_hook(capture.before):
        result = model._model_step_outputs(_batch())
    example: Comparison = capture.inputs[0]
    assert example.target.requires_grad is joint
    assert example.student.requires_grad
    assert example.weights.nonzero().tolist() == [
        [0, 1],
        [0, 2],
        [1, 1],
        [1, 2],
        [1, 3],
    ]
    result.auxiliary_loss.backward()
    embedding = model.token_embedding.weight.grad
    assert (embedding[20:25].abs().sum().item() > 0) is joint
    assert embedding[4].abs().sum().item() > 0
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in model.transformer.parameters()
    )
    assert model.nsp_head.weight.grad is None
    assert model.mlm_dense.weight.grad is None


def test_changing_only_hidden_labels_cannot_change_the_student():
    model = _build(EmbeddingReconstructionSupervisionConfig())
    ids, labels, attention, segments, nsp = _batch()
    changed = labels.clone()
    changed[:, 1] = torch.tensor([27, 28])
    capture = _Capture()
    with model.supervision.objectives[0].register_forward_pre_hook(capture.before):
        first = model._model_step_outputs((ids, labels, attention, segments, nsp))
        second = model._model_step_outputs((ids, changed, attention, segments, nsp))
    a, b = capture.inputs
    torch.testing.assert_close(a.student, b.student, rtol=0, atol=0)
    torch.testing.assert_close(first.mlm_logits, second.mlm_logits, rtol=0, atol=0)
    torch.testing.assert_close(first.nsp_logits, second.nsp_logits, rtol=0, atol=0)
    assert not torch.equal(a.target, b.target)
    assert first.auxiliary_loss != second.auxiliary_loss


def test_difficulty_uses_only_changed_tokens_and_one_vocabulary_readout():
    model = _build(
        DifficultyPredictionSupervisionConfig(
            loss=SupervisionLossOptions.MSE, weight=0.25
        )
    )
    capture = _Capture()
    head = _Capture()
    objective = model.supervision.objectives[0]
    with (
        objective.register_forward_pre_hook(capture.before),
        model.mlm_dense.register_forward_pre_hook(head.before),
    ):
        result = model._model_step_outputs(_batch())
    assert len(head.inputs) == 1
    example = capture.inputs[0]
    assert not example.errors.requires_grad
    expected = F.cross_entropy(
        result.mlm_logits.detach().transpose(1, 2), result.mlm_labels, reduction="none"
    )
    expected[0, 3] = 0  # Selected by MLM but unchanged in the student.
    torch.testing.assert_close(example.errors, expected)
    prediction = objective.predictor(head.inputs[0]).squeeze(-1)
    squared = (prediction - expected).square()
    reference = 0.25 * (squared[0, 1:3].mean() + squared[1, 1:4].mean()) / 2
    torch.testing.assert_close(result.auxiliary_loss, reference)
    result.auxiliary_loss.backward()
    assert objective.predictor.weight.grad.abs().sum() > 0
    assert model.mlm_dense.weight.grad is None


def test_prefix_specials_ignored_unchanged_attention_holes_and_all_padding():
    model = _build(EmbeddingReconstructionSupervisionConfig(diagnostics_flag=True))
    ids = torch.tensor([[2, 4, 1, 3, 6, 7, 8, 9, 0, 4], [0] * 10])
    # Even malformed labels on protected positions cannot unmask them.
    labels = torch.tensor([[25, 16, 11, 12, 6, 22, -100, 2, 13, -100], [-100] * 10])
    attention = ids.ne(0)
    attention[0, 5] = False
    batch = (ids, labels, attention, torch.zeros_like(ids), torch.tensor([0, 1]))
    before = tuple(tensor.clone() for tensor in batch)
    capture = _Capture()
    with model.supervision.objectives[0].register_forward_pre_hook(capture.before):
        result = model._model_step_outputs(batch)
    example: Comparison = capture.inputs[0]
    assert example.weights.nonzero().tolist() == [[0, 1]]
    assert example.valid.nonzero().tolist() == [[0, 1], [0, 4], [0, 6]]
    assert torch.isfinite(result.total_loss)
    result.total_loss.backward()
    assert all(
        p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()
    )
    for actual, original in zip(batch, before, strict=True):
        torch.testing.assert_close(actual, original)
    labels.fill_(-100)
    empty = model._model_step_outputs(batch)
    assert empty.auxiliary_loss.item() == 0
    assert empty.mlm_loss.item() == 0
    torch.testing.assert_close(empty.total_loss, empty.nsp_loss)


@pytest.mark.parametrize("policy", (MaskingOptions.TOKENS, MaskingOptions.SPAN))
def test_explicit_input_mask_is_a_separate_view_with_real_mlm_loss(policy):
    model = _build(
        EmbeddingReconstructionSupervisionConfig(
            mask_config=MaskingConfig(option=policy, ratio=0.5)
        )
    )
    ids, labels, attention, segments, nsp = _batch()
    logits, nsp_logits, _ = model(ids, attention, segments)
    capture = _Capture()
    with model.supervision.objectives[0].register_forward_pre_hook(capture.before):
        result = model._model_step_outputs((ids, labels, attention, segments, nsp))
    example: Comparison = capture.inputs[0]
    assert not (example.weights.bool() & ~example.valid).any()
    for weights in example.weights:
        columns = weights.nonzero().flatten()
        assert columns.numel() == 2
        if policy is MaskingOptions.SPAN:
            assert columns[1] == columns[0] + 1
    torch.testing.assert_close(result.mlm_logits, logits, rtol=1e-5, atol=3e-6)
    torch.testing.assert_close(result.nsp_logits, nsp_logits, rtol=1e-5, atol=3e-6)
    assert result.auxiliary_loss > 0
    result.total_loss.backward()
    assert model.token_embedding.weight.grad.abs().sum().item() > 0


def test_public_shorthand_and_validation_skip_extra_passes():
    model = _build(
        output_supervision_option=SupervisionOptions.EMBEDDING_RECONSTRUCTION
    )
    batch = _batch()
    with patch.object(model, "log_dict"):
        guided = model.training_step(batch, 0)
        with patch.object(model.supervision, "forward", side_effect=AssertionError):
            ordinary = model.validation_step(batch, 0)
            torch.testing.assert_close(model.test_step(batch, 0), ordinary)
            model.eval()
            torch.testing.assert_close(model._model_step(batch), ordinary)
            model.train()
            with torch.no_grad():
                torch.testing.assert_close(model._model_step(batch), ordinary)
    assert guided > ordinary


def test_local_span_keeps_task_dropout_and_step_identity_on_resume():
    options = dict(
        layer_supervision_configs=[
            EmbeddingReconstructionSupervisionConfig(
                mask_config=MaskingConfig(
                    scope=MaskingScopeOptions.LOCAL,
                    option=MaskingOptions.SPAN,
                    ratio=0.5,
                )
            )
        ],
        embedding_dropout_probability=0.3,
        stack_dropout_probability=0.2,
    )
    model = _build(**options)
    ids, labels, attention, segments, nsp = _batch()
    batch = (ids, labels, attention, segments, nsp)
    state = torch.random.get_rng_state()
    ordinary = model(ids, attention, segments)
    next_draw = torch.rand(3)
    torch.random.set_rng_state(state)
    result = model._model_step_outputs(batch)
    torch.testing.assert_close(torch.rand(3), next_draw)
    torch.testing.assert_close(result.mlm_logits, ordinary[0], rtol=1e-5, atol=3e-6)
    torch.testing.assert_close(result.nsp_logits, ordinary[1], rtol=1e-5, atol=3e-6)
    assert result.auxiliary_loss > 0
    result.auxiliary_loss.backward()
    assert model.token_embedding.weight.grad.abs().sum() > 0
    restored = _build(**options)
    restored.load_state_dict(model.state_dict(), strict=True)
    state = torch.random.get_rng_state()
    expected = model._model_step_outputs(batch)
    torch.random.set_rng_state(state)
    resumed = restored._model_step_outputs(batch)
    torch.testing.assert_close(resumed.auxiliary_loss, expected.auxiliary_loss)
    torch.testing.assert_close(resumed.total_loss, expected.total_loss)


class _ProjectionCapture:
    def __init__(self):
        self.projections = []

    def __call__(self, module: nn.Module, args: tuple[object, ...], output):
        self.projections.append(output.detach().clone())


@pytest.mark.parametrize("package_name", ("bert/linear", "bert/linear_adaptive"))
def test_named_query_projection_matches_time_major_rows_and_tokens(package_name):
    path = "transformer.layers.0.model.self_attention_layer.model.projector.query_model.layers.0.model"
    model = _build(
        package_name=package_name,
        linear_supervision_configs=[
            EmbeddingReconstructionSupervisionConfig(path=path)
        ],
    )
    ids, labels, attention, segments, nsp = _batch()
    clean = torch.where(labels != -100, labels, ids)
    projection = model.get_submodule(path)
    raw = _ProjectionCapture()
    with projection.register_forward_hook(raw):
        model(ids, attention, segments)
        model(clean, attention, segments)
    capture = _Capture()
    with model.supervision.objectives[0].register_forward_pre_hook(capture.before):
        result = model._model_step_outputs((ids, labels, attention, segments, nsp))
    example = capture.inputs[0]
    # Attention flattens [sequence, batch, width] before the raw projection.
    # Check every position independently, including padding and row order.
    for flat, aligned in zip(
        raw.projections, (example.student, example.target), strict=True
    ):
        expected = flat.view(ids.size(1), ids.size(0), -1).transpose(0, 1)
        torch.testing.assert_close(aligned, expected)
    result.auxiliary_loss.backward()
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0 for p in projection.parameters()
    )


@pytest.mark.parametrize("batch_first", (True, False))
def test_padding_compacted_feed_forward_projection_restores_exact_positions(
    batch_first,
):
    # The ordinary dense BERT path passes all rows to its feed-forward module.
    # Exercise that module's padding-aware entry point with internal holes too.
    model = _build()
    feed_forward = model.transformer.layers[0].model.feed_forward_layer.model
    projection = feed_forward.model.layers[0].model
    plan = SupervisionPlan.for_model(
        feed_forward,
        hidden_dim=8,
        settings={
            SupervisionSite.LINEAR: (
                EmbeddingReconstructionSupervisionConfig(path="model.layers.0.model"),
            )
        },
    )
    valid = torch.tensor(
        [[True, False, True, True, False], [False, True, False, True, False]]
    )
    hidden = torch.randn(2, 5, 8, requires_grad=True)
    clean = torch.randn_like(hidden, requires_grad=True)
    capture = _Capture()
    with plan.objectives[0].register_forward_pre_hook(capture.before):
        guided = plan(
            feed_forward,
            hidden if batch_first else hidden.transpose(0, 1),
            clean if batch_first else clean.transpose(0, 1),
            batch=SupervisionBatch(valid=valid, support=valid.float()),
            encoder_kwargs={"padding_mask": ~valid, "batch_first": batch_first},
        )
        loss = guided.loss()
    example = capture.inputs[0]
    with torch.no_grad():
        for source, restored in ((hidden, example.student), (clean, example.target)):
            expected = torch.zeros_like(restored)
            expected[valid] = projection(source[valid])
            torch.testing.assert_close(restored, expected)
    loss.backward()
    assert hidden.grad[valid].abs().sum() > 0
    assert hidden.grad[~valid].count_nonzero() == 0
    assert clean.grad is None


def test_pairing_named_bert_blocks_backpropagates_only_to_the_source():
    model = _build(
        stack_num_layers=2,
        block_supervision_configs=[
            FuturePredictionSupervisionConfig(
                path="transformer.layers.0", target_path="transformer.layers.1"
            )
        ],
    )
    result = model._model_step_outputs(_batch())
    result.auxiliary_loss.backward()
    source, target = model.transformer.layers
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0 for p in source.parameters()
    )
    assert all(p.grad is None for p in target.parameters())


def test_nested_bert_task_combines_block_recurrence_and_neuron_guidance():
    objective = EmbeddingReconstructionSupervisionConfig(diagnostics_flag=True)
    model = _build(
        recurrent_flag=True,
        cluster_flag=True,
        layer_supervision_configs=[
            objective,
            RelationalDistillationSupervisionConfig(diagnostics_flag=True),
        ],
        recurrent_supervision_configs=[replace(objective, weight=0.07)],
        neuron_supervision_configs=[replace(objective, weight=0.02)],
    )
    result = model._model_step_outputs(_batch())
    terms = [v for k, v in model.supervision.diagnostics.items() if k.endswith(".loss")]
    assert len(terms) == 4
    assert all(loss > 0 and not loss.requires_grad for loss in terms)
    torch.testing.assert_close(result.auxiliary_loss, torch.stack(terms).sum())
    result.total_loss.backward()
    assert model.token_embedding.weight.grad.abs().sum() > 0


def test_training_labels_are_released_after_a_failed_comparison():
    model = _build(EmbeddingReconstructionSupervisionConfig())
    batch = _batch()
    ids, _, attention, segments, _ = batch
    with patch.object(
        model.supervision.objectives[0],
        "forward",
        side_effect=RuntimeError("criterion failed"),
    ):
        with pytest.raises(RuntimeError, match="criterion failed"):
            model._model_step(batch)
        _, _, auxiliary = model(ids, attention, segments)
        assert auxiliary.item() == 0
    model._model_step(batch).backward()


@pytest.mark.parametrize("enabled", [True, False])
def test_injected_causal_attention_is_rejected_before_encoder_initialization(enabled):
    package = model_package("bert/linear")
    causal = package.build_configuration(
        config_overrides={
            **SETTINGS,
            "causal_attention_mask_flag": True,
            "attn_enabled_flag": enabled,
        }
    )
    guided = package.build_configuration(
        config_overrides={
            **SETTINGS,
            "output_supervision_option": SupervisionOptions.EMBEDDING_RECONSTRUCTION,
        }
    )
    config = replace(
        guided,
        experiment_config=replace(
            guided.experiment_config,
            encoder_config=causal.experiment_config.encoder_config,
        ),
    )
    state = torch.random.get_rng_state()
    with pytest.raises(ValueError, match="bidirectional|causal_attention_mask_flag"):
        package.build_model(config)
    torch.testing.assert_close(torch.random.get_rng_state(), state)


def test_predictor_and_ema_are_registered_before_optimizer_and_restore_strictly():
    objective = EmbeddingReconstructionSupervisionConfig(
        teacher_config=TeacherConfig(option=TeacherOptions.EMA, ema_decay=0.75),
        predictor_config=PredictorConfig(option=PredictorOptions.LINEAR),
    )
    model = _build(objective)
    optimizer = model.configure_optimizers()
    parameters = {id(p) for group in optimizer.param_groups for p in group["params"]}
    assert all(id(p) in parameters for p in model.supervision.parameters())
    first = model.supervision.encoder_averages[0].weight_0
    original = first.clone()
    for _ in range(2):
        model._model_step_outputs(_batch()).total_loss.backward()
    torch.testing.assert_close(first, original)
    restored = _build(objective)
    restored.load_state_dict(model.state_dict(), strict=True)
    torch.testing.assert_close(
        restored._model_step(_batch()), model._model_step(_batch())
    )
    incompatible = _build(replace(objective, weight=0.98))
    with pytest.raises(ValueError, match="supervision settings"):
        incompatible.load_state_dict(model.state_dict(), strict=True)


@pytest.mark.training
def test_ema_follows_successful_adam_step_once():
    objective = EmbeddingReconstructionSupervisionConfig(
        teacher_config=TeacherConfig(option=TeacherOptions.EMA, ema_decay=0.75)
    )
    model = _build(objective)
    optimizer = model.configure_optimizers()
    teacher = model.supervision.encoder_averages[0].weight_0
    initial = teacher.clone()
    model._model_step(_batch()).backward()
    optimizer.step()
    assert not torch.equal(model.token_embedding.weight, initial)
    torch.testing.assert_close(
        teacher, initial.lerp(model.token_embedding.weight, 0.25)
    )
    resumed = _build(objective)
    resumed.load_state_dict(model.state_dict(), strict=True)
    resumed_adam = resumed.configure_optimizers()
    resumed_adam.load_state_dict(deepcopy(optimizer.state_dict()))
    for student, adam in ((model, optimizer), (resumed, resumed_adam)):
        adam.zero_grad()
        student._model_step(_batch()).backward()
        adam.step()
    torch.testing.assert_close(
        resumed.token_embedding.weight, model.token_embedding.weight
    )
    torch.testing.assert_close(
        resumed.supervision.encoder_averages[0].weight_0, teacher
    )
    before_invalid = [buffer.clone() for buffer in model.supervision.buffers()]
    # Adam can commit a nonfinite parameter if a caller bypasses normal clipping.
    # A rejected EMA update may not even partially overwrite the last good teacher.
    model.token_type_embedding.weight.grad.fill_(float("nan"))
    with pytest.raises(ValueError, match="finite"):
        optimizer.step()
    for before, after in zip(before_invalid, model.supervision.buffers(), strict=True):
        torch.testing.assert_close(before, after)


@pytest.mark.parametrize("package_name", PACKAGES)
def test_ema_drift_respects_compacted_attention_rows(package_name):
    from copy import deepcopy

    from models.bert._supervision import BertEncoderView

    torch.manual_seed(47)
    term = EmbeddingReconstructionSupervisionConfig(
        teacher_config=TeacherConfig(option=TeacherOptions.EMA)
    )
    model = _build(term, package_name=package_name)
    encoder = BertEncoderView(model)
    reference = deepcopy(encoder)
    with torch.no_grad():
        for param in encoder.parameters():
            param.add_(torch.randn_like(param) * 0.05)
    ids, labels, attention, segments, _ = _batch()
    clean = torch.where(labels != -100, labels, ids)
    capture = _Capture()
    initial = torch.random.get_rng_state()
    with model.supervision.objectives[0].register_forward_pre_hook(capture.before):
        model._model_step_outputs(_batch())
    (comparison,) = capture.inputs
    with torch.no_grad():
        for view, tokens, expected in (
            (encoder, ids, comparison.student),
            (reference, clean, comparison.target),
        ):
            torch.random.set_rng_state(initial)
            result = view(tokens, attention_mask=attention, token_type_ids=segments)
            torch.testing.assert_close(result.hidden, expected)
