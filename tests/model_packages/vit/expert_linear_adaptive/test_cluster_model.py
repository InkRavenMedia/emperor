import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from emperor.attention import SelfAttentionConfig, SparseTopKAttentionConfig
from emperor.augmentations.adaptive_parameters import (
    LowRankDynamicWeightConfig,
    MatrixWeightsMixtureConfig,
)
from emperor.datasets.image.classification import (
    JointImageClassificationWithSVHN,
    MixedImageClassification,
    Mnist,
)
from emperor.experts import SoftMixtureOfExpertsConfig
from emperor.linears import LinearLayerConfig
from emperor.neuron import (
    NeuronClusterMonitorCallback,
    NeuronClusterOptimizerSyncCallback,
)
from emperor.transformer import SequenceExpansion, TransformerEncoderLayerState
from models.catalog import model_package
from models.project_cli.main import run_experiment
from tests.model_packages.test_soft_moe_cli import cli_values
from tests.support.dataset_metadata import offline_dataset_metadata

PACKAGE = model_package("vit/expert_linear_adaptive")
SMALL = {"image_patch_size": 14, "stack_num_layers": 1}


def model(preset="baseline", *, clustered=True, **overrides):
    settings = {**SMALL, **overrides}
    if preset == "three-neuron-chain":
        settings.pop("stack_num_layers")
    else:
        settings["cluster_flag"] = clustered
    values = PACKAGE.runtime_defaults_spec.parse_overrides(settings, preset=preset)
    return PACKAGE.build_model(
        PACKAGE.build_configuration(
            PACKAGE.resolve_preset(preset), Mnist, config_overrides=values
        )
    ).eval()


def split(output):
    return output if isinstance(output, tuple) else (output, None)


def counts(trace):
    rounds = [
        trace.entry_selected_coordinates,
        *(step.selected_coordinates for step in trace.steps),
    ]
    return [coords[:, 0, 0].tolist() for coords in rounds]


def test_self_attention_selects_independent_adaptive_projections():
    expert_attention = SparseTopKAttentionConfig().registry_owner()
    self_attention = SelfAttentionConfig().registry_owner()
    assert any(isinstance(layer, expert_attention) for layer in model().modules())
    options = cli_values(
        PACKAGE,
        """
        --attention-option SelfAttentionConfig --expert-option SoftMixtureOfExpertsConfig
        --weight-option-flag true --weight-option MatrixWeightsMixtureConfig
        --weight-mixture-num-experts 48
        --attn-source-memory-flag true --attn-source-memory-chunk-size 2
        --attn-source-memory-model-option ADAPTIVE_LINEAR
        """.split(),
    )
    classifier = model(**options).train()
    assert not any(
        isinstance(layer, expert_attention) for layer in classifier.modules()
    )
    (attention,) = (
        layer for layer in classifier.modules() if isinstance(layer, self_attention)
    )
    assert attention.cfg.num_heads == 4
    assert attention.cfg.source_memory_flag is True
    assert any(
        isinstance(getattr(layer, "cfg", None), SoftMixtureOfExpertsConfig)
        for layer in classifier.modules()
    )

    projector = attention.projector
    projections = (
        projector.query_model,
        projector.key_model,
        projector.value_model,
        projector.output_model,
    )
    banks = []
    for projection in projections:
        (bank,) = (
            p
            for name, p in projection.named_parameters()
            if name.endswith("parameter_bank")
        )
        assert bank.shape == (48, 32, 32)
        banks.append(bank)
    assert len({bank.data_ptr() for bank in banks}) == 4

    logits, _ = split(classifier(torch.randn(2, 1, 28, 28)))
    assert torch.isfinite(logits).all()
    logits.square().mean().backward()
    assert all(
        bank.grad is not None and torch.isfinite(bank.grad).all() for bank in banks
    )


def test_mixed_image_cli_builds_adaptive_cluster_routers():
    options = cli_values(
        PACKAGE,
        """
        --cluster-flag true --image-patch-size 16 --stack-num-layers 1 --num-experts 3
        --attention-option SoftMixtureAttentionConfig --expert-option SoftMixtureOfExpertsConfig
        --attn-chunk-size 3 --attn-grouping-input-order SEQUENCE_FIRST
        --attn-grouping-method SumGroupingConfig --attn-grouping-scope SEQUENCE
        --attn-grouping-sequence-length 12
        --weight-option-flag true --weight-option MatrixWeightsMixtureConfig
        --weight-mixture-num-experts 24
        --cluster-routing-mode LEARNED --cluster-adaptive-router-flag true
        --cluster-x-axis-total-neurons 7 --cluster-y-axis-total-neurons 7
        --cluster-z-axis-total-neurons 1 --cluster-terminal-top-k 2
        --cluster-nucleus-compression-flag true --cluster-nucleus-compression-slots 32
        --recurrent-flag true --recurrent-compression-slots 12
        """.split(),
    )
    config = PACKAGE.build_configuration(
        dataset=MixedImageClassification, config_overrides=options
    )
    classifier = PACKAGE.build_model(config).eval()
    cluster = classifier.encoder.transformer
    neurons = list(cluster.cluster.values())
    assert len(neurons) == 49
    assert neurons[0].sequence_compressor.max_slots == 32
    assert neurons[0].nucleus.model.step.compressor.max_slots == 12

    mixture_type = MatrixWeightsMixtureConfig().registry_owner()
    width = config.hidden_dim
    summary = torch.randn(2, width)
    banks = []
    for sampler, outputs in (
        (cluster.entry_sampler, 49),
        *((neuron.terminal.sampler, 27) for neuron in neurons),
    ):
        projection = sampler.router.model.layers[0].model
        mixture = projection.adaptive_behaviour.weight_model
        assert isinstance(mixture, mixture_type)
        assert mixture.parameter_bank.shape == (24, width, outputs)
        assert sampler.sampler_config.top_k == 2
        assert sampler.sampler_config.normalize_probabilities_flag is True
        banks.append(mixture.parameter_bank)
    assert len({bank.data_ptr() for bank in banks}) == 50
    with torch.no_grad():
        entry = cluster.entry_sampler.router
        terminal = neurons[0].terminal.sampler.router
        assert entry.compute_logit_scores(summary).shape == (2, 49)
        assert terminal.compute_logit_scores(summary).shape == (2, 27)


def test_cluster_defaults_to_linear_routers_and_adaptive_flag_requires_matrix_weights():
    baseline = model()
    cluster = baseline.transformer
    terminal_sampler = next(iter(cluster.cluster.values())).terminal.sampler
    for sampler in (cluster.entry_sampler, terminal_sampler):
        assert (
            type(sampler.router.model.layers[0].layer_model_config) is LinearLayerConfig
        )

    options = cli_values(
        PACKAGE, ["--cluster-flag", "true", "--cluster-adaptive-router-flag", "true"]
    )
    with pytest.raises(ValueError, match="requires MatrixWeightsMixtureConfig"):
        PACKAGE.build_configuration(dataset=Mnist, config_overrides=options)


def test_cluster_routing_balance_cli_reaches_the_learned_cluster():
    defaults = PACKAGE.runtime_defaults_spec
    assert defaults.current_value("CLUSTER_ROUTING_BALANCE_LOSS_WEIGHT") == 0.0
    options = cli_values(
        PACKAGE,
        [
            "--cluster-flag",
            "true",
            "--cluster-routing-mode",
            "LEARNED",
            "--cluster-routing-balance-loss-weight",
            "0.025",
        ],
    )
    configuration = PACKAGE.build_configuration(dataset=Mnist, config_overrides=options)
    cluster = PACKAGE.build_model(configuration).transformer
    assert cluster.cfg.routing_balance_loss_weight == 0.025


@pytest.mark.parametrize(
    ("mode", "weight", "message"),
    [
        ("SEQUENTIAL", 0.025, "requires learned routing"),
        ("LEARNED", -0.5, "must be finite and non-negative"),
        ("LEARNED", float("inf"), "must be finite and non-negative"),
        ("LEARNED", float("nan"), "must be finite and non-negative"),
    ],
)
def test_invalid_cluster_routing_balance_option(mode, weight, message):
    with pytest.raises(ValueError, match=message):
        model(cluster_routing_mode=mode, cluster_routing_balance_loss_weight=weight)


@pytest.mark.parametrize(
    "preset",
    [
        "baseline",
        "post-norm",
        "sinusoidal",
        "attention-bias",
        "low-rank-expert-weight",
        "top1-switch-aux",
    ],
)
def test_single_neuron_matches_the_unclustered_encoder_with_identical_weights(preset):
    original = model(preset, clustered=False)
    clustered = model(preset, cluster_x_axis_total_neurons=1)
    for name in ("patch", "positional_embedding", "encoder_layer_norm", "output"):
        getattr(clustered, name).load_state_dict(getattr(original, name).state_dict())
    nucleus = clustered.transformer.cluster["neuron_1_1_1"].nucleus
    nucleus.model.load_state_dict(original.transformer.state_dict())
    images = torch.randn(2, 1, 28, 28)
    torch.manual_seed(123)
    original_logits, original_aux = split(original(images))
    torch.manual_seed(123)
    logits, aux = split(clustered(images))
    torch.testing.assert_close(logits, original_logits)
    torch.testing.assert_close(aux, original_aux)


def test_chain_matches_direct_composition_and_checkpoint():
    classifier = model(preset="three-neuron-chain")
    cluster = classifier.transformer
    neurons = list(cluster.cluster.values())
    assert all(neuron.sequence_residual is None for neuron in neurons)
    parameters = [next(neuron.nucleus.parameters()) for neuron in neurons]
    assert len({p.data_ptr() for p in parameters}) == 3
    tokens = torch.randn(2, 5, 32, requires_grad=True)
    torch.manual_seed(53)
    result, trace = cluster(
        TransformerEncoderLayerState(hidden=tokens), return_trace=True
    )
    assert counts(trace) == [[1, 1], [2, 2], [3, 3]]
    torch.manual_seed(53)
    expected = TransformerEncoderLayerState(hidden=tokens)
    losses = []
    for neuron in neurons:
        expected = neuron.nucleus(TransformerEncoderLayerState(hidden=expected.hidden))
        if expected.loss is not None:
            losses.append(expected.loss)
    torch.testing.assert_close(result.hidden, expected.hidden)
    torch.testing.assert_close(result.loss, sum(losses))
    torch.manual_seed(53)
    ordinary_chain = nn.Sequential(*neurons)(
        TransformerEncoderLayerState(hidden=tokens)
    )
    torch.testing.assert_close(result.hidden, ordinary_chain.hidden)
    torch.testing.assert_close(result.loss, ordinary_chain.loss)
    (result.hidden.square().sum() + result.loss).backward()
    assert all(parameter.grad is not None for parameter in parameters)
    restored = model(preset="three-neuron-chain")
    restored.load_state_dict(classifier.state_dict(), strict=True)
    torch.manual_seed(53)
    torch.testing.assert_close(
        restored.transformer(TransformerEncoderLayerState(hidden=tokens)).hidden,
        result.hidden,
    )


def test_internal_recurrence_and_history_start_fresh_at_each_visit():
    classifier = model(
        preset="three-neuron-chain",
        cluster_attention_residual_flag=True,
        recurrent_flag=True,
        recurrent_max_steps=2,
        recurrent_initial_iterations=2,
        recurrent_residual_connection_option="AttentionResidualConfig",
        recurrent_residual_block_size=1,
        recurrent_residual_rms_norm_epsilon=1e-6,
        recurrent_stack_halting_flag=True,
        recurrent_min_steps=2,
    )
    neurons = list(classifier.transformer.cluster.values())
    visits, passes, residual_visits = [], [], []

    def record_residual_visit(module, args, kwargs, output):
        assert set(kwargs) == {"residual_state"}
        residual_visits.append(module)

    for index, neuron in enumerate(neurons):
        neuron.sequence_residual.register_forward_hook(
            record_residual_visit, with_kwargs=True
        )
        neuron.nucleus.register_forward_pre_hook(
            lambda _, args, i=index: visits.append(
                (i, args[0].halting_state, args[0].residual_state)
            )
        )
        neuron.nucleus.model.block_model.register_forward_hook(
            lambda block, args, result, i=index: passes.append((i, id(block)))
        )
    hidden = torch.randn(2, 5, 32)
    output = classifier.transformer(TransformerEncoderLayerState(hidden=hidden))
    assert residual_visits == [neuron.sequence_residual for neuron in neurons]
    assert visits == [(0, None, None), (1, None, None), (2, None, None)]
    for index in range(3):
        ids = [block for i, block in passes if i == index]
        assert len(ids) == 2 and len(set(ids)) == 1
    output.hidden.square().sum().backward()
    assert all(neuron.sequence_residual.query.grad is not None for neuron in neurons)


@pytest.mark.parametrize(
    ("outer_enabled", "inner_slots"), [(True, None), (False, 2), (True, 2)]
)
def test_nucleus_and_recurrent_compression_have_independent_sequence_lengths(
    outer_enabled, inner_slots
):
    outer_slots = 3
    classifier = model(
        preset="low-rank-expert-weight",
        cluster_x_axis_total_neurons=2,
        cluster_nucleus_compression_flag=outer_enabled,
        cluster_nucleus_compression_slots=outer_slots,
        recurrent_flag=True,
        recurrent_max_steps=2,
        recurrent_initial_iterations=2,
        recurrent_stack_halting_flag=True,
        recurrent_min_steps=2,
        recurrent_compression_slots=inner_slots,
    )
    cluster = classifier.transformer
    tokens = torch.randn(2, 5, 32, requires_grad=True)
    padding = torch.tensor([[False] * 5, [False] * 4 + [True]])
    caller_loss = torch.tensor(0.75, requires_grad=True)
    nucleus_lengths, block_lengths, nucleus_losses = [], [], []

    def observe_nucleus(module, args, result):
        nucleus_lengths.append(args[0].hidden.size(1))
        nucleus_losses.append(result.loss)

    def observe_block(module, args):
        block_lengths.append(args[0].hidden.size(1))

    neurons = list(cluster.cluster.values())
    for neuron in neurons:
        neuron.nucleus.register_forward_hook(observe_nucleus)
        neuron.nucleus.model.step.block_model.register_forward_pre_hook(observe_block)
    result, trace = cluster(
        TransformerEncoderLayerState(
            hidden=tokens, key_padding_mask=padding, loss=caller_loss
        ),
        return_trace=True,
    )
    assert counts(trace) == [[1, 1], [2, 2]]
    expected_nucleus_length = outer_slots if outer_enabled else 5
    assert set(nucleus_lengths) == {expected_nucleus_length}
    assert set(block_lengths) == {inner_slots or expected_nucleus_length}
    assert result.hidden.shape == tokens.shape
    torch.testing.assert_close(result.key_padding_mask, padding)
    torch.testing.assert_close(result.loss, caller_loss + sum(nucleus_losses))
    (result.hidden[~padding].square().mean() + result.loss).backward()
    assert caller_loss.grad.item() == 1
    assert torch.isfinite(tokens.grad).all()
    if outer_enabled:
        assert not result.hidden[padding].any()
        assert not tokens.grad[padding].any()
    for neuron in neurons:
        for compressor, expected_slots in (
            (neuron.sequence_compressor, outer_slots if outer_enabled else None),
            (neuron.nucleus.model.step.compressor, inner_slots),
        ):
            if expected_slots is None:
                assert compressor is None
                continue
            assert compressor.max_slots == expected_slots
            assert isinstance(
                compressor.scorer.weight_config, LowRankDynamicWeightConfig
            )
            gradient = compressor.scorer.weight_params.grad
            assert gradient is not None and torch.isfinite(gradient).all()


class ImageSampler(nn.Module):
    """Use an image-dependent entry decision or force known neighboring targets."""

    def __init__(self, select):
        super().__init__()
        self.select = select

    def sample_probabilities_and_indices(self, summary):
        indices, weights = self.select(summary)
        return weights, indices, None, summary.new_zeros(())


def fixed_sampler(indices, weights):
    return ImageSampler(
        lambda summary: (
            torch.tensor(indices, device=summary.device).expand(summary.size(0), -1),
            summary.new_tensor(weights).expand(summary.size(0), -1),
        )
    )


def test_learned_routes_keep_each_image_together_and_can_halt_independently(
    monkeypatch,
):
    classifier = model(
        cluster_routing_mode="LEARNED",
        cluster_x_axis_total_neurons=3,
        cluster_halting_flag=True,
        cluster_halting_threshold=0.9,
    )
    cluster = classifier.transformer
    widths = []
    cluster.entry_sampler = ImageSampler(
        lambda summary: ((summary[:, :1] < 0).long(), torch.ones_like(summary[:, :1]))
    )
    for neuron in cluster.cluster.values():
        # Keep the route signal legible to the real stick-breaking controller.
        def identity(state):
            widths.append(state.hidden.shape[1])
            return state

        monkeypatch.setattr(neuron.nucleus.model, "forward", identity)
        own = neuron.terminal.neuron_connections
        next_index = torch.where((own == own.new_tensor([3, 1, 1])).all(dim=1))[0]
        if next_index.numel():
            neuron.terminal.sampler = fixed_sampler([int(next_index[0])], [1.0])

    def gates(summary):
        return torch.stack((-summary[:, 0] * 8, summary[:, 0] * 8), dim=1)

    monkeypatch.setattr(
        cluster.halting_model.halting_gate_model, "forward_hidden", gates
    )
    hidden = torch.stack((torch.ones(5, 32), -torch.ones(5, 32))).requires_grad_()
    result, trace = cluster(
        TransformerEncoderLayerState(hidden=hidden), return_trace=True
    )
    assert trace.entry_selected_coordinates[:, 0, 0].tolist() == [1, 2]
    assert trace.entry_halt_mask.tolist() == [True, False]
    assert trace.steps[0].valid_mask[:, 0].tolist() == [False, True]
    assert trace.steps[0].selected_coordinates[1, 0, 0].item() == 3
    assert widths == [5, 5, 5, 5]
    torch.testing.assert_close(result.hidden, hidden, atol=1e-5, rtol=1e-5)
    (result.hidden.sum() + result.loss).backward()
    assert torch.isfinite(hidden.grad).all()


def test_top_k_expansion_and_residual_merge_uses_only_valid_slots():
    classifier = model(
        cluster_routing_mode="LEARNED",
        cluster_x_axis_total_neurons=3,
        cluster_terminal_top_k=2,
        cluster_max_steps=1,
        cluster_attention_residual_flag=True,
        sequence_expansion_flag=True,
        sequence_expansion_max_new_tokens=2,
        sequence_expansion_model_option="LINEAR",
        sequence_expansion_model_bias_flag=True,
    )
    cluster = classifier.transformer
    first, second, third = cluster.cluster.values()
    cluster.entry_sampler = fixed_sampler([0, 1], [0.75, 0.25])
    branch_outputs = []
    for neuron, expand in ((first, False), (second, True), (third, False)):
        expansion = next(
            module
            for module in neuron.modules()
            if isinstance(module, SequenceExpansion)
        )
        with torch.no_grad():
            expansion.count_predictor.weight_params.zero_()
            expansion.count_predictor.bias_params.copy_(
                torch.tensor([0.0, 2.0]) if expand else torch.tensor([2.0, 0.0])
            )
        neuron.nucleus.register_forward_hook(
            lambda _, args, out: branch_outputs.append(out)
        )
    # Both entry branches execute. The winner's terminal routes to B on round two.
    destination = torch.where(
        (first.terminal.neuron_connections == torch.tensor([2, 1, 1])).all(dim=1)
    )[0].item()
    first.terminal.sampler = fixed_sampler([destination], [1.0])
    received = []
    second.nucleus.register_forward_pre_hook(
        lambda _, args: received.append(replace(args[0]))
    )
    hidden = torch.randn(2, 4, 32, requires_grad=True)
    padding = torch.tensor([[False, False, False, False], [False, False, False, True]])
    result, trace = cluster(
        TransformerEncoderLayerState(hidden=hidden, key_padding_mask=padding),
        return_trace=True,
    )
    assert len(branch_outputs) == 3 and len(received) == 2
    assert trace.entry_chosen_branch_indices.tolist() == [0, 0]
    assert trace.steps[0].selected_coordinates[:, 0, 0].tolist() == [2, 2]
    assert received[1].key_padding_mask.tolist() == [[False] * 6, [False] * 5 + [True]]
    # At zero-initialized depth queries, old positions average input and
    # current output. A new slot exists only on B, with one available source.
    torch.testing.assert_close(
        received[1].hidden[0, 5], 0.25 * branch_outputs[1].hidden[0, 5]
    )
    expected_existing = (
        hidden[:, 0]
        + 0.75 * branch_outputs[0].hidden[:, 0]
        + 0.25 * branch_outputs[1].hidden[:, 0]
    ) / 2
    torch.testing.assert_close(received[1].hidden[:, 0], expected_existing)
    assert result.key_padding_mask.tolist() == [[False] * 8, [False] * 7 + [True]]
    (result.hidden[:, 0].square().sum() + result.loss).backward()
    assert second.sequence_residual.query.grad is not None
    assert torch.isfinite(hidden.grad).all()


@pytest.mark.parametrize("dataset", [Mnist, JointImageClassificationWithSVHN])
@pytest.mark.parametrize("gated", [False, True])
def test_learned_growth_and_pruning_sync_the_optimizer_in_each_task(
    dataset, monkeypatch, gated
):
    joint = dataset is JointImageClassificationWithSVHN
    patch = 16 if joint else 14
    overrides = PACKAGE.runtime_defaults_spec.parse_overrides(
        {
            "cluster_flag": True,
            "image_patch_size": patch,
            **(
                {
                    "ff_stack_gate_flag": True,
                    "ff_gate_composition_option": "SwiGLUGateConfig",
                }
                if gated
                else {}
            ),
            "stack_num_layers": 1,
            "cluster_routing_mode": "LEARNED",
            "cluster_terminal_top_k": 2,
            "cluster_initial_x_axis_total_neurons": 1,
            "cluster_x_axis_total_neurons": 2,
            "cluster_growth_threshold": 1,
            "cluster_pruning_threshold": 1,
            "cluster_growth_warmup_steps": 2,
            "cluster_attention_residual_flag": True,
        }
    )
    config = PACKAGE.build_configuration(dataset=dataset, config_overrides=overrides)
    classifier = PACKAGE.build_model(config)
    cluster = (classifier.encoder if joint else classifier).transformer
    optimizer = classifier.configure_optimizers()
    old_names = set(cluster.cluster)
    inputs = (
        (torch.randn(2, 3, 32, 32), "cifar100")
        if joint
        else (torch.randn(2, 1, 28, 28),)
    )
    logits, aux = split(classifier(*inputs))
    assert logits.shape == (2, 100 if joint else 10)
    (logits.square().mean() + aux).backward()
    assert any(
        parameter.grad is not None
        for parameter in cluster.cluster[next(iter(old_names))].nucleus.parameters()
    )
    (grown,) = set(cluster.cluster) - old_names
    grown_parameters = {
        id(parameter) for parameter in cluster.cluster[grown].parameters()
    }
    if gated:
        from emperor.layers import SwiGLUGateConfig

        new_site = cluster.cluster[grown]
        assert any(
            isinstance(getattr(m, "cfg", None), SwiGLUGateConfig)
            for m in new_site.modules()
        )
        assert grown_parameters.isdisjoint(
            id(p) for p in cluster.cluster[next(iter(old_names))].parameters()
        )
    assert grown_parameters.isdisjoint(
        {id(p) for group in optimizer.param_groups for p in group["params"]}
    )
    callback = NeuronClusterOptimizerSyncCallback()
    callback.sync_optimizers(SimpleNamespace(optimizers=[optimizer]), classifier)
    assert grown_parameters <= {
        id(p) for group in optimizer.param_groups for p in group["params"]
    }
    restored = PACKAGE.build_model(config)
    restored.load_state_dict(classifier.state_dict(), strict=True)
    classifier.eval()
    restored.eval()
    torch.manual_seed(45)
    expected = classifier(*inputs)
    torch.manual_seed(45)
    torch.testing.assert_close(restored(*inputs), expected)

    # Only the original neuron is on the entry plane. Route off-grid on the
    # next batch so the newly grown neuron is eligible for actual pruning.
    terminal = cluster.cluster[next(iter(old_names))].terminal
    escape = torch.where(terminal.neuron_connections[:, 2] == 0)[0][0].item()
    monkeypatch.setattr(
        terminal.sampler,
        "sample_probabilities_and_indices",
        fixed_sampler([escape], [1.0]).sample_probabilities_and_indices,
    )
    classifier.train()
    classifier(*inputs)
    assert set(cluster.cluster) == old_names
    callback.sync_optimizers(SimpleNamespace(optimizers=[optimizer]), classifier)
    assert grown_parameters.isdisjoint(
        {id(p) for group in optimizer.param_groups for p in group["params"]}
    )


def test_cluster_monitor_preserves_encoder_output_and_optional_trace():
    classifier = model(preset="three-neuron-chain").train()
    monitor = NeuronClusterMonitorCallback(log_every_n_steps=1)
    monitor.on_fit_start(None, classifier)
    state = TransformerEncoderLayerState(hidden=torch.randn(2, 5, 32))
    result = classifier.transformer(state)
    assert result.hidden.shape == state.hidden.shape
    _, trace = classifier.transformer(state, return_trace=True)
    assert counts(trace) == [[1, 1], [2, 2], [3, 3]]
    monitor.on_fit_end(None, classifier)


def test_learned_branches_receive_their_images_attention_heads_and_padding():
    classifier = model(cluster_routing_mode="LEARNED", cluster_x_axis_total_neurons=2)
    cluster = classifier.transformer
    cluster.entry_sampler = ImageSampler(
        lambda pooled: ((pooled[:, :1] < 0).long(), torch.ones_like(pooled[:, :1]))
    )
    seen = []
    for neuron in cluster.cluster.values():
        neuron.nucleus.register_forward_pre_hook(
            lambda _, args: seen.append(replace(args[0]))
        )
        outside = torch.where(neuron.terminal.neuron_connections[:, 2] == 0)[0][
            0
        ].item()
        neuron.terminal.sampler = fixed_sampler([outside], [1.0])
    hidden = torch.stack([torch.ones(5, 32), -torch.ones(5, 32)])
    padding = torch.tensor(
        [[False, True, False, False, False], [False, False, False, True, False]]
    )
    masks = torch.zeros(2, 4, 5, 5, dtype=torch.bool)
    masks[0, :, :, 2] = True
    masks[1, :, :, 1] = True
    result = cluster(
        TransformerEncoderLayerState(
            hidden=hidden, key_padding_mask=padding, attention_mask=masks.flatten(0, 1)
        )
    )
    assert len(seen) == 2
    for index, incoming in enumerate(seen):
        torch.testing.assert_close(incoming.attention_mask, masks[index])
        torch.testing.assert_close(
            incoming.key_padding_mask, padding[index : index + 1]
        )
    torch.testing.assert_close(result.key_padding_mask, padding)
    torch.testing.assert_close(result.attention_mask, masks.flatten(0, 1))


@pytest.mark.training
@pytest.mark.parametrize("dataset", [Mnist, JointImageClassificationWithSVHN])
def test_documented_cli_runs_checkpoint_the_cluster(tmp_path, monkeypatch, dataset):
    joint = dataset is JointImageClassificationWithSVHN
    selection = (
        ["--preset", "baseline", "--experiment-task", "joint-image-classification"]
        if joint
        else ["--preset", "three-neuron-chain", "--datasets", "mnist"]
    )
    config = [
        "--trainer-enable-checkpointing",
        "true",
        "--callback-checkpoint-flag",
        "true",
        "--num-epochs",
        "1",
        "--batch-size",
        "16",
        "--image-patch-size",
        "16" if joint else "14",
        "--data-num-workers",
        "0",
        "--seed",
        "17",
    ]
    if joint:
        config.extend(
            [
                "--cluster-flag",
                "true",
                "--cluster-routing-mode",
                "LEARNED",
                "--cluster-x-axis-total-neurons",
                "3",
                "--cluster-terminal-top-k",
                "2",
                "--cluster-attention-residual-flag",
                "true",
                "--stack-num-layers",
                "1",
            ]
        )
    monkeypatch.chdir(tmp_path)
    with offline_dataset_metadata(dataset, tmp_path, seed=17):
        assert (
            run_experiment(
                [
                    "--model-type",
                    "vit",
                    "--model",
                    "expert_linear_adaptive",
                    *selection,
                    "--config",
                    *config,
                ]
            )
            == 0
        )
    (receipt,) = (tmp_path / "logs").rglob("result.json")
    result = json.loads(receipt.read_text())
    assert result["experimentTask"] == (
        "joint-image-classification" if joint else "image-classification"
    )
    checkpoint = torch.load(
        receipt.parent / "checkpoints" / "last.ckpt", weights_only=True
    )
    assert checkpoint["global_step"] > 0 and len(checkpoint["optimizer_states"]) == 1
    state = checkpoint["state_dict"]
    for x in range(1, 4):
        assert any(
            f"transformer.cluster.neuron_{x}_1_1.nucleus." in key for key in state
        )
    if joint:
        assert all(
            f"test/{name}/accuracy" in result["metrics"]
            for name in JointImageClassificationWithSVHN.sources
        )


def test_adaptive_cluster_swiglu_one_projection_per_encoder_layer():
    from emperor.layers import SwiGLUGateConfig

    options = cli_values(
        PACKAGE,
        """
        --cluster-flag true --image-patch-size 4 --stack-num-layers 2 --num-experts 4
        --attention-option SoftMixtureAttentionConfig --expert-option SoftMixtureOfExpertsConfig
        --soft-moe-num-experts 4 --soft-moe-slots-per-expert 4 --soft-moe-scoring-num-layers 2
        --attention-soft-moe-num-experts 4
        --attn-chunk-size 3 --attn-grouping-input-order SEQUENCE_FIRST
        --attn-grouping-method SumGroupingConfig --attn-grouping-scope SEQUENCE
        --attn-grouping-sequence-length 12 --ff-num-layers 1 --ff-stack-hidden-dim 32
        --ff-stack-apply-output-postprocessing-flag false
        --ff-stack-gate-flag true --ff-gate-composition-option SwiGLUGateConfig
        --ff-gate-stack-independent-flag true --ff-gate-stack-num-layers 1 --ff-gate-stack-bias-flag false
        --weight-option-flag true --weight-option MatrixWeightsMixtureConfig
        --weight-mixture-num-experts 8
        --cluster-nucleus-compression-flag true --cluster-nucleus-compression-slots 32
        --recurrent-flag true --recurrent-compression-slots 12
        --recurrent-composition-option TinyRecursiveModelRecurrentConfig
        --recurrent-answer-update-count 2 --recurrent-initial-iterations 2
        --recurrent-latent-updates-per-answer-update 2 --recurrent-no-gradient-transition-count 0
        """.split(),
    )
    cfg = PACKAGE.build_configuration(dataset=Mnist, config_overrides=options)
    model = PACKAGE.build_model(cfg).eval()
    gates = [
        mod
        for mod in model.modules()
        if isinstance(getattr(mod, "cfg", None), SwiGLUGateConfig)
    ]
    assert len(gates) == 2
    assert [sum(p.numel() for p in gate.parameters()) for gate in gates] == [1024, 1024]
    assert set(gates[0].parameters()).isdisjoint(gates[1].parameters())
    visits = []
    for gate in gates:
        gate.register_forward_hook(
            lambda m, args, result: visits.append(tuple(result.shape))
        )
    tokens = torch.randn(2, 101, 32, requires_grad=True)
    result = model.transformer(TransformerEncoderLayerState(hidden=tokens))
    assert result.hidden.shape == tokens.shape
    assert len(visits) == 12
    assert all(shape[-2:] == (12, 32) for shape in visits)
    result.hidden.square().mean().backward()
    assert torch.isfinite(tokens.grad).all()
    for gate in gates:
        assert all(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in gate.parameters()
        )
    restored = PACKAGE.build_model(cfg).eval()
    restored.load_state_dict(model.state_dict(), strict=True)
    restored_output = restored.transformer(
        TransformerEncoderLayerState(hidden=tokens.detach())
    )
    torch.testing.assert_close(result.hidden, restored_output.hidden)
