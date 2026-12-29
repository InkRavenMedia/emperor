from dataclasses import replace
from unittest.mock import patch

import pytest
import torch
from datasets import Dataset

from emperor.compression import CompressionOptions
from emperor.datasets.text.bert_pretraining import (
    BertPredictiveBatch,
    WikiText103BertHierarchical,
)
from emperor.embedding.hierarchical.decoder import END_OF_DOCUMENT, END_OF_TOKEN
from emperor.layers import AttentionResidualConfig
from emperor.linears import LinearLayerConfig
from emperor.neuron import NeuronSequenceRoutingOptions
from emperor.supervision import (
    EmbeddingReconstructionSupervisionConfig,
    MaskingConfig,
    MaskingScopeOptions,
    SupervisionLossOptions,
    TeacherConfig,
    TeacherOptions,
)
from emperor.transformer.sequence_expansion import (
    ExpansionOwner,
    ExpansionPolicy,
    SequenceExpansionConfig,
)
from model_runtime.packages.configuration import serialize_config_value
from models.bert.expert_linear_adaptive.model import Model
from models.bert.expert_linear_adaptive.presets import ExperimentPresets
from models.catalog import model_package
from tests.model_packages.test_grouped_attention_memory import parse_overrides


def predictive_config(**options):
    return ExperimentPresets().get_config(
        dataset=WikiText103BertHierarchical,
        config_overrides={
            "batch_size": 2,
            "sequence_length": 5,
            "hierarchical_max_token_bytes": 6,
            "continuation_length": 3,
            "sequence_expansion_flag": True,
            "sequence_expansion_owner": ExpansionOwner.LAYER,
            "sequence_expansion_max_new_tokens": 3,
            "sequence_expansion_budget": 3,
            "sequence_expansion_fixed_count": 3,
            **options,
        },
    )[0]


def batch(future=("west", "side", "end")):
    return BertPredictiveBatch.collate(
        [("one", "two", "red", "blue", "five", *future), ("cat", "dog")],
        sequence_length=5,
        continuation_length=3,
        max_token_bytes=6,
        mlm_probability=0.5,
        generator=torch.Generator().manual_seed(42),
    )


def test_joint_predictive_no_leakage_and_gradients():
    a, b = batch(), batch(("a", "b", "longlong"))
    assert a.context.input_words == b.context.input_words
    model = Model(predictive_config()).eval()
    first, second = model(a.context), model(b.context)
    assert first.future.shape[:2] == (2, 3)
    assert first.original.shape[:2] == (2, 5)
    torch.testing.assert_close(first.future, second.future, rtol=0, atol=0)
    assert first.generated_indices.tolist() == [[5, 6, 7], [2, 3, 4]]
    with patch.object(model, "log_dict") as metrics:
        loss = model._training_loss(a, 0)
        loss.backward()
        assert metrics.call_args.args[0]["train/continuation/loss"] > 0
        assert torch.isfinite(model.validation_step(a, 0))
        assert torch.isfinite(model.test_step(a, 0))
    assert model.transformer.sequence_expansion.new_position_vector.grad.norm() > 0
    assert model.word_decoder.byte_embedding is model.token_embedding.byte_embedding


def package_config(**overrides):
    package = model_package("bert/expert_linear_adaptive")
    config = package.build_configuration(
        dataset=WikiText103BertHierarchical,
        config_overrides={
            "batch_size": 2,
            "sequence_length": 5,
            "hierarchical_max_token_bytes": 6,
            "continuation_length": 3,
            "sequence_expansion_flag": True,
            "sequence_expansion_max_new_tokens": 2,
            "sequence_expansion_budget": 3,
            "sequence_expansion_fixed_count": 2,
            "sequence_expansion_owner": ExpansionOwner.NEURON,
            "cluster_flag": True,
            "cluster_x_axis_total_neurons": 2,
            "cluster_nucleus_compression_flag": True,
            "cluster_nucleus_compression_slots": 3,
            "cluster_attention_residual_flag": True,
            **overrides,
        },
    )
    return package.build_model(config)


def test_sequential_neurons_grow_before_each_compressed_nucleus():
    model = package_config().eval()
    result = model(batch().context)
    assert result.generated_indices.tolist() == [[5, 6, 7], [2, 3, 4]]
    assert [r.event for r in result.state.sequence_expansions] == [1, 2]
    result.future.square().mean().backward()
    assert model.transformer.sequence_expansion.position_scale.grad.norm() > 0


def test_top_k_neuron_growth_is_charged_once():
    model = package_config(
        cluster_routing_mode=NeuronSequenceRoutingOptions.LEARNED,
        cluster_terminal_top_k=2,
        cluster_max_steps=1,
    ).eval()
    result = model(batch().context)
    assert result.state.generated_counts.max() <= 3
    assert result.state.sequence_expansions[0].selected_counts.tolist() == [2, 2]
    assert len(result.state.sequence_expansions) <= 2
    result.future.sum().backward()


def test_joint_recurrent_compression_attention_and_teacher():
    objective = EmbeddingReconstructionSupervisionConfig(
        loss=SupervisionLossOptions.COSINE, diagnostics_flag=True
    )
    model = Model(
        predictive_config(
            sequence_expansion_owner=ExpansionOwner.RECURRENT,
            recurrent_flag=True,
            recurrent_max_steps=3,
            recurrent_initial_iterations=3,
            recurrent_no_gradient_transition_count=0,
            recurrent_compression_slots=3,
            recurrent_compression_option=CompressionOptions.SOFT_SLOT,
            recurrent_residual_connection_option=AttentionResidualConfig,
            recurrent_residual_block_size=2,
            recurrent_residual_rms_norm_epsilon=1.0e-6,
            recurrent_supervision_configs=[objective],
            output_supervision_configs=[objective],
        )
    )
    with patch.object(model, "log_dict") as metrics:
        loss = model._training_loss(batch(), 0)
    assert metrics.call_args.args[0]["train/representation/loss"] > 0
    assert len(model.supervision.coverage) == 2
    loss.backward()
    assert model.transformer.step.sequence_expansion.new_position_vector.grad.norm() > 0


def test_policy_round_trip_and_wrong_owner():
    value = SequenceExpansionConfig(
        max_new_tokens=2, policy=ExpansionPolicy(budget=3, skip=2, fixed_count=2)
    )
    options = parse_overrides(
        "bert/expert_linear_adaptive",
        "--sequence-expansion-config",
        serialize_config_value(value),
        "--continuation-length",
        "3",
    )
    assert options["sequence_expansion_config"] == value
    assert options["continuation_length"] == 3
    with pytest.raises(ValueError, match="owner|requires"):
        predictive_config(sequence_expansion_owner=ExpansionOwner.RECURRENT)
    with pytest.raises(ValueError, match="Conflicting"):
        predictive_config(
            sequence_expansion_config=value,
            sequence_expansion_owner=ExpansionOwner.NEURON,
        )


def test_document_windows_and_short_documents(tmp_path):
    source = Dataset.from_dict(
        {
            "text": [
                " = First = ",
                "one two three four five. Six seven.",
                " = Next = ",
                "cat dog",
            ]
        }
    )

    class Local(WikiText103BertHierarchical):
        def _dataset(self, split):
            return source

    data = Local(
        root=tmp_path,
        num_workers=0,
        batch_size=2,
        sequence_length=5,
        continuation_length=3,
        mlm_probability=1.0,
        max_token_bytes=6,
    )
    data.setup("fit")
    data.setup("test")
    for loader in (data.val_dataloader(), data.test_dataloader()):
        actual = next(iter(loader))
        assert isinstance(actual, BertPredictiveBatch)
        assert actual.labels[0, 5, :4].tolist() == [*b"Six", END_OF_TOKEN]
        assert actual.labels[:, 5:, 0].tolist() == [
            [83, 115, END_OF_DOCUMENT],
            [END_OF_DOCUMENT, -100, -100],
        ]
        assert actual.context.attention_mask.sum(1).tolist() == [5, 2]
        assert "Six" not in actual.clean_words[0]


def test_dynamic_horizon_count_loss_and_no_label_leak():
    model = Model(
        predictive_config(
            sequence_expansion_fixed_count=None,
            sequence_expansion_model_config=LinearLayerConfig(bias_flag=True),
            sequence_expansion_allow_stop=True,
            sequence_expansion_exploration=1.0,
        )
    )
    a = batch()
    torch.manual_seed(19)
    first = model(a.context)
    torch.manual_seed(19)
    other = model(batch(("xx", "toolong", "abc")).context)
    torch.testing.assert_close(first.conditioning, other.conditioning, rtol=0, atol=0)
    assert first.generated_indices.size(1) == 3
    metrics = first.objective(
        model.word_decoder, a, model.experiment_config, evaluate=False
    )
    assert metrics["expansion/count_loss"] > 0
    metrics["expansion/count_loss"].backward()
    assert (
        model.transformer.sequence_expansion.count_predictor.weight_params.grad.norm()
        > 0
    )
    assert not any(
        p.grad is not None
        for name, p in model.word_decoder.named_parameters()
        if not name.startswith("byte_embedding.")
    )
    model.eval()
    with torch.no_grad():
        predictor = model.transformer.sequence_expansion.count_predictor
        predictor.weight_params.zero_()
        predictor.bias_params.fill_(-20.0)
        predictor.bias_params[..., 0] = 20.0
    result = model(a.context)
    assert result.generated_indices.numel() == 0
    assert result.state.expansion_events[0][-1] == "stop"


def test_no_targets_support_empty_and_oversized_words():
    data = BertPredictiveBatch.collate(
        [(), ("toolong",) * 8],
        sequence_length=5,
        continuation_length=3,
        max_token_bytes=6,
        mlm_probability=0.0,
    )
    assert data.oversized_word_count == 8
    model = Model(
        predictive_config(sequence_expansion_budget=0, continuation_weight=0.0)
    )
    result = model(data.context)
    loss = result.objective(
        model.word_decoder, data, model.experiment_config, evaluate=True
    )
    assert loss["mlm/loss"] == loss["continuation/loss"] == 0
    loss["loss"].backward()


@pytest.mark.parametrize("placement", ["layer", "neuron"])
def test_restored_teacher_sites_and_ema(placement):
    objective = EmbeddingReconstructionSupervisionConfig(
        teacher_config=TeacherConfig(option=TeacherOptions.EMA, ema_decay=0.75),
        diagnostics_flag=True,
    )
    options = {
        placement + "_supervision_configs": [objective],
        "output_supervision_configs": [objective],
    }

    def build():
        return (
            package_config(**options)
            if placement == "neuron"
            else Model(predictive_config(**options))
        )

    model = build()
    a = batch()
    teacher = model.supervision.encoder_averages[0]
    initial = teacher.weight_0.clone()
    with patch.object(model, "log_dict") as metrics:
        loss = model.training_step(a, 0)
    assert metrics.call_args.args[0]["train/representation/loss"] > 0
    assert len(model.supervision.coverage) >= 2
    loss.backward()
    assert all(p.grad is None for p in teacher.parameters())
    torch.testing.assert_close(teacher.weight_0, initial)
    restored = build()
    restored.load_state_dict(model.state_dict(), strict=True)
    torch.testing.assert_close(
        restored.eval()(a.context).conditioning, model.eval()(a.context).conditioning
    )


def test_reject_fresh_local_mask():
    objective = EmbeddingReconstructionSupervisionConfig(
        mask_config=MaskingConfig(scope=MaskingScopeOptions.LOCAL)
    )
    with pytest.raises(ValueError, match="input mask"):
        Model(predictive_config(layer_supervision_configs=[objective]))


def test_decoder_causality_and_per_word_reduction():
    a = batch()
    model = Model(predictive_config()).eval()
    result = model(a.context)
    words = a.labels[:, :, :-1].clamp_min(0)
    mask = a.labels[:, :, 0] != -100
    lengths = (a.labels != -100).sum(-1).sub(1).clamp_min(0)
    decoded = model.word_decoder(result.conditioning, words, lengths, mask)
    altered = words.clone()
    altered[0, 5, 2] += 1
    other = model.word_decoder(result.conditioning, altered, lengths, mask)
    offset = decoded.token_offsets[5]
    torch.testing.assert_close(
        decoded.logits[offset : offset + 3],
        other.logits[offset : offset + 3],
        rtol=0,
        atol=0,
    )
    ce = torch.nn.functional.cross_entropy(
        decoded.logits.float(), a.labels[a.labels != -100], reduction="none"
    )
    losses = torch.stack(
        [group.mean() for group in ce.split((lengths[mask] + 1).tolist())]
    )
    mlm = losses[mask.nonzero()[:, 1] < 5]
    continuation = losses[mask.nonzero()[:, 1] >= 5]
    metrics = result.objective(
        model.word_decoder, a, model.experiment_config, evaluate=True
    )
    torch.testing.assert_close(metrics["mlm/loss"], mlm.mean())
    torch.testing.assert_close(metrics["continuation/loss"], continuation.mean())
    assert metrics["continuation/available_words"] == 3
    assert model.predict_words(a.context).shape == a.labels.shape


@pytest.mark.parametrize("adaptive_trm", [False, True])
def test_inspection_combined_20_to_50_with_32_slots(adaptive_trm):
    from model_runtime.inspection.errors import InspectionError
    from model_runtime.inspection.materialization import materialize_inspection
    from model_runtime.inspection.records import InspectionRequest
    from model_runtime.inspection.schema import configuration_schema
    from model_runtime.inspection.service import validate_configuration

    p = model_package("bert/expert_linear_adaptive")
    fields = {f.key: f for f in configuration_schema(p).fields}
    assert fields["SEQUENCE_EXPANSION_OWNER"].choices == (
        "DISABLED",
        "LAYER",
        "RECURRENT",
        "NEURON",
    )
    assert fields["CONTINUATION_LENGTH"].value_type == "int"
    overrides = {
        "batch_size": 2,
        "sequence_length": 20,
        "hierarchical_max_token_bytes": 8,
        "continuation_length": 30,
        "context_mask_probability": 0.4,
        "sequence_expansion_flag": True,
        "sequence_expansion_owner": "RECURRENT",
        "sequence_expansion_max_new_tokens": 15,
        "sequence_expansion_fixed_count": 15,
        "sequence_expansion_budget": 30,
        "recurrent_flag": True,
        "recurrent_max_steps": 4,
        "recurrent_initial_iterations": 4,
        "recurrent_no_gradient_transition_count": 0,
        "recurrent_compression_option": "SOFT_SLOT",
        "recurrent_compression_slots": 32,
        "recurrent_residual_connection_option": "AttentionResidualConfig",
        "recurrent_residual_block_size": 2,
        "recurrent_residual_rms_norm_epsilon": 1e-6,
        "recurrent_supervision_option": "EMBEDDING_RECONSTRUCTION",
        "recurrent_supervision_loss": "COSINE",
        "output_supervision_option": "EMBEDDING_RECONSTRUCTION",
        "output_supervision_loss": "MSE",
    }
    if adaptive_trm:
        overrides.pop("recurrent_max_steps")
        overrides.pop("sequence_expansion_fixed_count")
        overrides.update(
            recurrent_composition_option="TinyRecursiveModelRecurrentConfig",
            recurrent_answer_update_count=10,
            recurrent_initial_iterations=10,
            recurrent_latent_updates_per_answer_update=1,
            sequence_expansion_first=2,
            sequence_expansion_skip=1,
            sequence_expansion_cutoff=5,
            sequence_expansion_model_option="LINEAR",
            sequence_expansion_model_bias_flag=True,
            sequence_expansion_allow_stop=True,
            sequence_expansion_exploration=1.0,
        )
    request = InspectionRequest(
        "baseline", overrides, dataset="wiki-text2-bert-hierarchical"
    )
    model = materialize_inspection(p, request).model
    data = BertPredictiveBatch.collate(
        [["red"] * 20 + ["blue"] * 30, ["sun"] * 20 + ["rain"] * 30],
        sequence_length=20,
        continuation_length=30,
        max_token_bytes=8,
        mlm_probability=0.4,
        generator=torch.Generator().manual_seed(7),
    )
    with patch.object(model, "log_dict") as metrics:
        loss = model.training_step(data, 0)
    values = metrics.call_args.args[0]
    assert (
        values["train/compression/input_length"]
        == values["train/compression/restored_length"]
        == 50
    )
    assert values["train/compression/slots_length"] == 32
    assert values["train/continuation/coverage"] == 1
    assert values["train/representation/loss"] > 0
    loss.backward()
    expansion = model.transformer.step.sequence_expansion
    if adaptive_trm:
        assert (
            values["train/expansion/events/recurrent_2_0/added"]
            == values["train/expansion/events/recurrent_4_1/added"]
            == 15
        )
        assert expansion.count_predictor.weight_params.grad.norm() > 0
    for parameter in (
        model.transformer.step.compressor.scorer.weight_params,
        expansion.position_scale,
        expansion.new_position_vector,
    ):
        assert parameter.grad.isfinite().all() and parameter.grad.norm() > 0
    with pytest.raises(InspectionError, match="budget"):
        validate_configuration(
            p,
            replace(request, overrides={**overrides, "sequence_expansion_budget": 31}),
        )


@pytest.mark.parametrize("variant", ["MultiRate", "FixedPoint", "EnergyDescent"])
def test_entry_before_solver_initialization(variant):
    from model_runtime.inspection.materialization import materialize_inspection
    from model_runtime.inspection.records import InspectionRequest

    package = model_package("bert/expert_linear_adaptive")
    config = {
        "batch_size": 2,
        "sequence_length": 5,
        "hierarchical_max_token_bytes": 6,
        "continuation_length": 3,
        "sequence_expansion_flag": True,
        "sequence_expansion_owner": "RECURRENT",
        "sequence_expansion_on_entry": True,
        "sequence_expansion_max_new_tokens": 3,
        "sequence_expansion_fixed_count": 3,
        "sequence_expansion_budget": 3,
        "recurrent_flag": True,
        "recurrent_composition_option": variant + "RecurrentConfig",
        "recurrent_max_steps": 2,
        "recurrent_initial_iterations": 2,
        "recurrent_no_gradient_transition_count": 0,
        "recurrent_compression_option": "SOFT_SLOT",
        "recurrent_compression_slots": 12,
    }
    model = materialize_inspection(
        package,
        InspectionRequest("baseline", config, dataset="wiki-text2-bert-hierarchical"),
    ).model
    result = model(batch().context)
    assert (
        result.generated_indices.size(1) == 3
        and result.state.compression_lengths[0][1] == 12
    )
    result.future.square().mean().backward()
    assert model.transformer.step.sequence_expansion.position_scale.grad.norm() > 0


def test_changed_reference_and_withheld_content_cannot_affect_live_conditioning():
    objective = EmbeddingReconstructionSupervisionConfig(
        loss=SupervisionLossOptions.SMOOTH_L1, diagnostics_flag=True
    )
    model = Model(
        predictive_config(
            output_supervision_configs=[objective],
            sequence_expansion_fixed_count=None,
            sequence_expansion_model_config=LinearLayerConfig(bias_flag=True),
            sequence_expansion_allow_stop=True,
            sequence_expansion_exploration=1.0,
        )
    )
    first = batch()
    other = batch(("q", "r", "verylong"))
    clean = tuple(
        tuple("kit" if chosen else word for chosen, word in zip(mask, row, strict=True))
        for mask, row in zip(
            other.context.prediction_mask, other.clean_words, strict=True
        )
    )
    other = replace(other, clean_words=clean)
    assert first.context.input_words == other.context.input_words
    assert first.clean_words != other.clean_words
    conditioning = []
    with (
        model.word_decoder.register_forward_pre_hook(
            lambda m, args: conditioning.append(args[0].detach().clone())
        ),
        patch.object(model, "log_dict") as logs,
    ):
        for sample in (first, other):
            torch.manual_seed(913)
            model.training_step(sample, 0)
    torch.testing.assert_close(conditioning[0], conditioning[1], atol=0, rtol=0)
    values = [call.args[0] for call in logs.call_args_list]
    assert (
        values[0]["train/representation/loss"] != values[1]["train/representation/loss"]
    )
    assert values[0]["train/continuation/loss"] != values[1]["train/continuation/loss"]


@pytest.mark.parametrize("cost,expected", [(0.0, 3), (2.0, 0)])
def test_count_cost_changes_detached_prefix_target(cost, expected):
    model = Model(
        predictive_config(
            count_cost=cost,
            sequence_expansion_fixed_count=None,
            sequence_expansion_model_config=LinearLayerConfig(bias_flag=True),
            sequence_expansion_allow_stop=True,
            sequence_expansion_exploration=1.0,
        )
    )
    data = batch()
    result = model(data.context)
    loss = result.objective(
        model.word_decoder, data, model.experiment_config, evaluate=False
    )
    logits = result.state.sequence_expansions[0].count_logits
    grad = torch.autograd.grad(loss["expansion/count_loss"], logits)[0]
    assert (grad[0] < 0).nonzero().flatten().tolist() == [expected]


def test_prediction_schedule_rejects_unreachable_and_degenerate_controllers():
    with pytest.raises(ValueError, match="eligible neuron"):
        package_config(sequence_expansion_first=3)
    with pytest.raises(ValueError, match="count gradient"):
        predictive_config(
            sequence_expansion_fixed_count=None,
            sequence_expansion_max_new_tokens=1,
            sequence_expansion_model_config=LinearLayerConfig(bias_flag=True),
            sequence_expansion_exploration=0.1,
        )


def test_lightning_epoch_ratios_are_partition_invariant(tmp_path):
    from lightning import Trainer
    from torch.utils.data import DataLoader

    model = Model(predictive_config(sequence_expansion_budget=2, batch_size=4)).eval()
    examples = [
        ["one", "two", "red", "a", "b", "c", "d", "e"],
        ["red", "two", "zip", "z", "z", "hi"],
        ["a"],
        ["toolong"] * 8,
    ]

    def collate(rows):
        return BertPredictiveBatch.collate(
            rows,
            sequence_length=5,
            continuation_length=3,
            max_token_bytes=6,
            mlm_probability=1.0,
        )

    trainer = Trainer(
        default_root_dir=tmp_path,
        logger=False,
        accelerator="cpu",
        devices=1,
        enable_progress_bar=False,
        enable_model_summary=False,
        enable_checkpointing=False,
    )
    combined = trainer.validate(
        model,
        dataloaders=DataLoader(examples, batch_size=4, collate_fn=collate),
        verbose=False,
    )[0]
    split = trainer.test(
        model,
        dataloaders=DataLoader(examples, batch_size=3, collate_fn=collate),
        verbose=False,
    )[0]
    assert combined["validation/continuation/coverage"] == pytest.approx(3 / 4)
    for name in (
        "loss",
        "mlm/loss",
        "mlm/exact_word_accuracy",
        "continuation/loss",
        "continuation/exact_word_recall",
        "continuation/exact_word_accuracy",
        "continuation/coverage",
        "continuation/attempted_words",
        "continuation/available_words",
        "termination/document_accuracy",
        "continuation/distance_1/loss",
        "continuation/distance_2/accuracy",
        "continuation/distance_3/coverage",
    ):
        assert split["test/" + name] == pytest.approx(
            combined["validation/" + name], abs=1e-5
        ), name
    assert split["test/continuation/available_words"] == 4
    empty = trainer.validate(
        model,
        dataloaders=DataLoader(examples[-1:], batch_size=1, collate_fn=collate),
        verbose=False,
    )[0]
    for name in (
        "mlm/loss",
        "mlm/exact_word_accuracy",
        "continuation/loss",
        "continuation/exact_word_recall",
        "continuation/coverage",
        "continuation/distance_1/loss",
        "continuation/distance_3/accuracy",
    ):
        assert empty["validation/" + name] == 0


@pytest.mark.parametrize(
    "overrides", [{"masked_word_weight": 0.0}, {"context_mask_probability": 0.0}]
)
def test_forecast_selection_is_consistent_across_callbacks_and_result(overrides):
    from types import SimpleNamespace

    from emperor.experiments import ExperimentTask
    from model_runtime.task_behavior import experiment_task_behavior
    from models.bert.expert_linear_adaptive.presets import Experiment, ExperimentPreset

    package = model_package("bert/expert_linear_adaptive")
    experiment = Experiment(ExperimentPreset.BASELINE, model_package=package)
    settings = dict(
        continuation_length=3,
        callback_checkpoint_flag=True,
        callback_early_stopping_patience=1,
        **overrides,
    )
    callbacks = experiment._load_trainer_config(settings)["callbacks"]
    key = "validation/continuation/exact_word_recall"
    assert len(callbacks) >= 2
    for callback in callbacks:
        if hasattr(callback, "monitor"):
            assert (callback.monitor, callback.mode) == (key, "max")
    run = SimpleNamespace(
        config=predictive_config(**overrides),
        experiment_task=ExperimentTask.BERT_PRETRAINING,
        preset=ExperimentPreset.BASELINE,
        dataset_type=WikiText103BertHierarchical,
        parameters={},
    )
    result = experiment._training_result(
        run,
        SimpleNamespace(
            callback_metrics={key: 0.25, "validation/mlm/exact_word_accuracy": 1.0}
        ),
    )
    assert result["rankingMetric"] == key
    assert experiment_task_behavior(run.experiment_task).ranking_score(result) == (
        1.0,
        0.25,
    )
    with pytest.raises(ValueError, match="signal"):
        predictive_config(sequence_expansion_budget=0, **overrides)


def _distributed_prediction_worker(rank, path):
    from datetime import timedelta

    from emperor.experiments.bert_pretraining import PredictiveEpoch

    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{path}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=45),
    )
    try:
        # Rank zero stops before the first word. Rank one answers two of three.
        epoch = PredictiveEpoch(3, 0.5, 0.5)
        generated = torch.full((1, 1 + 2 * rank, 1), END_OF_TOKEN)
        selected = torch.full((1, 1 + 2 * rank), bool(rank))
        valid = torch.tensor([[True, bool(rank), bool(rank)]])
        attempts = torch.tensor([[bool(rank), bool(rank), False]])
        correct = torch.tensor([[bool(rank), bool(rank), False, False]])
        epoch.update(
            losses=torch.tensor([[1.0, 2.0, 3.0, 0.0]]) * rank,
            masked=selected[:, :1],
            words=valid,
            attempted=attempts,
            end=torch.zeros_like(valid),
            correct=correct,
            selected=selected,
            generated=generated.masked_fill(~selected, -100),
            auxiliary=torch.tensor(0.0),
            oversized=0,
        )
        metrics = epoch.compute()
        assert metrics["mlm/loss"] == 1
        assert metrics["continuation/loss"] == 2.5
        assert metrics["continuation/coverage"] == 0.5
        assert metrics["continuation/exact_word_accuracy"] == 0.5
        assert metrics["continuation/exact_word_recall"] == 0.25
        assert metrics["continuation/distance_3/accuracy"] == 0
        assert metrics["continuation/distance_2/loss"] == 3
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="requires Gloo")
def test_distributed_predictive_totals_include_stopped_rows(tmp_path):
    torch.multiprocessing.spawn(
        _distributed_prediction_worker,
        args=(str(tmp_path / "rendezvous"),),
        nprocs=2,
        join=True,
    )


def test_post_fit_test_preserves_validation_ranking_and_default_monitor():
    from types import SimpleNamespace
    from unittest.mock import Mock

    from emperor.experiments import ExperimentTask
    from models.bert.expert_linear_adaptive.presets import Experiment, ExperimentPreset

    package = model_package("bert/expert_linear_adaptive")
    experiment = Experiment(ExperimentPreset.BASELINE, model_package=package)
    assert experiment._monitor_policy(
        package.runtime_defaults_spec, {"continuation_length": 3}
    ) == ("validation/mlm/exact_word_accuracy", "max")
    assert experiment._monitor_policy(package.runtime_defaults_spec, {}) == (
        "validation/loss",
        "min",
    )
    key = "validation/continuation/exact_word_recall"
    state = SimpleNamespace(
        options=SimpleNamespace(ckpt_path=None),
        training_run=SimpleNamespace(experiment_task=ExperimentTask.BERT_PRETRAINING),
        fit_metrics={},
    )
    trainer = SimpleNamespace(callback_metrics={key: 0.25}, fit=Mock())
    trainer.test = Mock(
        side_effect=lambda *args, **kwargs: trainer.callback_metrics.clear()
    )
    runtime = SimpleNamespace(
        model=object(),
        dataset=object(),
        terminal_checkpoint_callback=None,
        runtime_config={"run_test_after_fit": True},
    )
    experiment._fit_and_test_training(state, trainer, runtime)
    assert state.fit_metrics == {key: 0.25}
    assert trainer.callback_metrics == {}


def test_neuron_schedule_capacity_counts_only_eligible_visits():
    from models._sequence_expansion import expanded_sequence_capacity

    model = package_config(sequence_expansion_first=2)
    assert expanded_sequence_capacity(model.experiment_config.encoder_config, 5) == 7
    output = model.eval()(batch().context)
    assert output.state.generated_counts.tolist() == [2, 2]
    assert [r.event for r in output.state.sequence_expansions] == [2]


def test_mutated_template_is_validated_when_building_package():
    model_config = predictive_config()
    model_config.experiment_config.encoder_config.layer_config.sequence_expansion_config.policy.owner = ExpansionOwner.NEURON
    with pytest.raises(ValueError, match="NEURON"):
        model_package("bert/expert_linear_adaptive").build_model(model_config)
