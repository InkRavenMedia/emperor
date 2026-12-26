"""Opt-in synthetic acceptance check. Pass a read-only VIT-023 JSON record."""

from __future__ import annotations

import argparse
import gc
import json
import shlex
from collections import Counter
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from lightning import Trainer

from emperor.augmentations.adaptive_parameters import MatrixWeightsMixtureConfig
from emperor.experts import SoftMixtureOfExpertsConfig
from emperor.layers import (
    AttentionResidualConfig,
    HierarchicalReasoningModelRecurrentConfig,
)
from emperor.nn import GradientNorm
from model_runtime.inspection import InspectionRequest
from model_runtime.inspection.materialization import materialize_configuration
from model_runtime.inspection.model_graph import inspect_model_graph
from model_runtime.inspection.overrides import parse_overrides, serialize_overrides
from model_runtime.runs.checkpoints import _strict_preload_model_state
from models.vit.expert_linear_adaptive import MODEL_PACKAGE
from tests.model_packages.test_attention_residual_options import walk
from tests.model_packages.test_recurrent_role_overrides import pointwise, stack
from tests.model_packages.test_soft_moe_cli import cli_values


def fresh_overrides(record: Path):
    conditions = json.loads(record.read_text(encoding="utf-8"))["conditions"]
    original = next(row for row in conditions if row["condition_id"] == "VIT-023-C01")
    protocol = next(
        item
        for item in original["protocol_history"]
        if item["protocol_id"] == "VIT-023-trm-cpu-v1"
    )
    overrides = protocol["run_plan"]["config_overrides"]
    assert len(overrides) == 246
    # Compare the argument strings with the structured record. Never invoke a job.
    tokens = shlex.split(protocol["planned_command"])
    typed = parse_overrides(MODEL_PACKAGE, overrides, preset="baseline").values
    assert cli_values(MODEL_PACKAGE, tokens[tokens.index("--config") + 1 :]) == typed
    return overrides


def configuration(overrides):
    request = InspectionRequest(
        preset="baseline",
        experiment_task="image-classification-reconstruction",
        dataset="mixed-image-pretraining-extended",
        overrides=serialize_overrides(MODEL_PACKAGE, overrides),
    )
    return materialize_configuration(MODEL_PACKAGE, request).configuration


def recurrence(cfg):
    return (
        cfg.experiment_config.encoder_config.neuron_config.nucleus_config.model_config
    )


def build(cfg):
    torch.manual_seed(41)
    return MODEL_PACKAGE.build_model(cfg)


def count(module):
    return sum(parameter.numel() for parameter in module.parameters())


def owners(model):
    return [
        m
        for m in model.modules()
        if isinstance(
            getattr(m, "cfg", None), HierarchicalReasoningModelRecurrentConfig
        )
        and hasattr(m, "recurrent_iteration_schedule")
    ]


def verify_templates(baseline, candidate):
    original = recurrence(baseline)
    updated = recurrence(candidate)
    assert (
        original.block_config == updated.high_block_config == updated.low_block_config
    )
    assert (updated.high_cycles, updated.low_cycles) == (10, 2)
    assert (updated.initial_iterations, updated.iteration_increment) == (2, 1)
    assert updated.forward_calls_before_iteration_increment == 20_000
    assert (
        updated.smooth_iteration_growth_flag
        and updated.no_gradient_transition_count == 0
    )
    assert updated.compression_config.max_slots == 12
    assert (
        updated.halting_config.min_steps == 2
        and updated.halting_config.threshold == 0.999
    )
    comparable = deepcopy(candidate)
    comparable.experiment_config.encoder_config.neuron_config.nucleus_config.model_config = original
    assert comparable == baseline


def verify_image_architecture(cfg):
    def banks(component):
        return {
            v.num_experts
            for v in walk(component)
            if isinstance(v, MatrixWeightsMixtureConfig)
        }

    assert (cfg.image_channels, cfg.image_height, cfg.image_width) == (3, 32, 32)
    assert (cfg.sequence_length, cfg.hidden_dim, cfg.output_dim) == (101, 32, 1140)
    patch = cfg.experiment_config.patch_config
    assert (patch.patch_size, patch.stride, patch.class_token_flag) == (5, 3, True)
    assert banks(cfg.classifier_head_config) == {12}
    assert banks(cfg.reconstruction_head_config) == {24}
    assert cfg.reconstruction_loss_weight == 4.0
    cluster = cfg.experiment_config.encoder_config
    neuron = cluster.neuron_config
    for prefix, size in (("initial_", (3, 3, 1)), ("", (11, 11, 1))):
        assert (
            tuple(
                getattr(cluster, f"{prefix}{axis}_axis_total_neurons") for axis in "xyz"
            )
            == size
        )
    assert cluster.sequence_routing_mode.name == "LEARNED"
    assert (
        cluster.entry_sampler_config.top_k
        == neuron.terminal_config.sampler_config.top_k
        == 2
    )
    assert cluster.max_steps == 9
    assert cluster.halting_owner.name == "WINNING_NEURON"
    hrm = recurrence(cfg)
    for compression, length, slots in (
        (neuron.sequence_compression_config, 101, 32),
        (hrm.compression_config, 32, 12),
    ):
        assert compression.option.name == "TOKEN_MIXER"
        assert compression.restoration_option.name == "DECOMPRESS"
        assert (compression.sequence_length, compression.max_slots) == (length, slots)
    for residual in (hrm.residual_config, neuron.sequence_residual_config):
        assert isinstance(residual, AttentionResidualConfig) and banks(residual) == {12}
    for halting in (hrm.halting_config, cluster.halting_config):
        assert (halting.min_steps, halting.threshold) == (2, 0.999)
        assert banks(halting) == {12}
    for encoder in hrm.transition_configs():
        assert encoder.num_layers == 2 and banks(encoder) == {24}
        layer = encoder.layer_config.layer_model_config
        attention = layer.attention_config
        assert attention.num_heads == 4 and attention.source_memory_flag
        assert not any(
            isinstance(v, SoftMixtureOfExpertsConfig) for v in walk(attention)
        )
        experts = [
            v
            for v in walk(layer.feed_forward_config)
            if isinstance(v, SoftMixtureOfExpertsConfig)
        ]
        assert [(v.num_experts, v.slots_per_expert) for v in experts] == [(14, 4)]


def verify_owners(model):
    assert len(owners(model)) == 9
    blocks = [
        b
        for module in owners(model)
        for b in (module.step.high_model, module.step.low_model)
    ]
    assert all(len(b.layers) == 2 and count(b) == 2_754_164 for b in blocks)
    addresses = [
        t.untyped_storage().data_ptr()
        for block in blocks
        for t in (*block.parameters(), *block.buffers())
        if t.numel()
    ]
    assert len(set(addresses)) == len(addresses)
    graph = inspect_model_graph(model)
    assert graph.nodes[0].parameter_count == count(model) == 54_722_262
    for node in graph.nodes:
        if node.type_name == "HierarchicalReasoningModelRecurrent":
            details = node.details["recurrent"]
            assert details["shared_parameter_count"] == 0
            for role in ("high", "low"):
                assert (
                    details["roles"][role]["layer_model"]
                    == "TransformerEncoderLayerConfig"
                )
                assert details["roles"][role]["parameter_count"] == 2_754_164
    assert (
        sum(
            node.type_name == "HierarchicalReasoningModelRecurrent"
            for node in graph.nodes
        )
        == 9
    )
    print("graph nodes", len(graph.nodes), "role tensors", len(addresses))
    optimizer = model.configure_optimizers()
    parameters = [id(p) for group in optimizer.param_groups for p in group["params"]]
    assert len(parameters) == len(set(parameters))
    assert set(parameters) == {id(p) for p in model.parameters()}
    return optimizer


def advance(model, progress):
    for owner in owners(model):
        schedule = owner.recurrent_iteration_schedule
        schedule.record_successful_forward(
            progress - schedule.snapshot().forward_call_progress
        )


def trace(model):
    calls = Counter()
    handles = []
    for name, module in model.named_modules():
        role = name.split(".")[-1]
        if role == "halting_gate_model":
            role = "outer" if "route_halting_model" in name else "inner"
        elif type(module).__name__ == "AttentionResidual":
            role = "inner_residual" if ".nucleus." in name else "outer_residual"
        elif type(module).__name__ == "Nucleus":
            role = "visits"
        elif role not in (
            "low_model",
            "high_model",
            "compression_model",
            "decompression_model",
        ):
            continue

        def observe(_module, inputs, output, role=role):
            calls[role] += 1
            if role in ("low_model", "high_model"):
                assert (
                    inputs[0].hidden.shape[-2:] == output.hidden.shape[-2:] == (12, 32)
                )
            if role == "visits":
                assert inputs[0].hidden.shape[-2:] == (32, 32)

        handles.append(module.register_forward_hook(observe))
    return calls, handles


def check_batch(model, optimizer, progress):
    advance(model, progress)
    model.train().zero_grad(set_to_none=True)
    calls, handles = trace(model)
    torch.manual_seed(123)
    x = torch.randn(1, 3, 32, 32, requires_grad=True)
    mask = model.network.spatial_mask(x, deterministic=True)
    try:
        logits, reconstruction, auxiliary = model(x, mask=mask)
    finally:
        for handle in handles:
            handle.remove()
    assert logits.shape == (1, 1140) and reconstruction.shape == x.shape
    assert calls["low_model"] == 2 * calls["high_model"]
    assert calls["high_model"] == calls["inner_residual"]
    assert calls["visits"] == calls["outer_residual"]
    assert (
        calls["compression_model"]
        == calls["decompression_model"]
        == (calls["visits"] + 3 * calls["high_model"])
    )
    assert calls["outer"] and (calls["inner"] > 0) == bool(progress)
    loss = (
        torch.nn.functional.cross_entropy(logits, torch.tensor([3]))
        + 4 * (reconstruction - x.detach()).masked_select(mask).abs().mean()
        + auxiliary.mean()
    )
    loss.backward()
    for part in (
        "step.high_model",
        "step.low_model",
        "network.classifier",
        "network.decoder",
    ):
        assert any(
            p.grad is not None and p.grad.count_nonzero()
            for name, p in model.named_parameters()
            if part in name
        )
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    norm = GradientNorm.measure(gradients)
    native = torch.nn.utils.get_total_norm(gradients)
    reference = torch.stack([g.double().square().sum() for g in gradients]).sum().sqrt()
    assert torch.isfinite(reference) and reference > 1
    torch.testing.assert_close(norm.double(), reference, rtol=2e-6, atol=0)
    # Only the synthetic check retains a reference. Production widens one tensor at a time.
    expected = [(g.double() / (reference + 1e-6)).to(g.dtype) for g in gradients]
    before = sum(int(g.count_nonzero()) for g in gradients)
    model.configure_gradient_clipping(optimizer, 1.0, "norm")
    error = (
        torch.stack(
            [
                (actual.double() - target.double()).square().sum()
                for actual, target in zip(gradients, expected, strict=True)
            ]
        )
        .sum()
        .sqrt()
    )
    after = sum(int(g.count_nonzero()) for g in gradients)
    assert error < 2e-6 and after > 0
    print(
        progress,
        dict(calls),
        "native",
        native.item(),
        "norm",
        norm.item(),
        "nonzero",
        before,
        after,
        "clipped",
        GradientNorm.measure(gradients).item(),
        "distance from rounded FP64",
        error.item(),
    )


def check_restore(model, cfg):
    advance(model, 24_999)
    model.eval().zero_grad(set_to_none=True)
    checkpoint = {"state_dict": model.state_dict()}
    model.on_save_checkpoint(checkpoint)
    restored = build(cfg).eval()
    restored.on_load_checkpoint(checkpoint)
    _strict_preload_model_state(checkpoint["state_dict"], restored)
    torch.manual_seed(123)
    images = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        for left, right in zip(model(images), restored(images), strict=True):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
    print("exact handoff reload", len(checkpoint["state_dict"]))


def mixed_forward(model):
    torch.manual_seed(123)
    x = torch.randn(1, 3, 32, 32, requires_grad=True)
    mask = model.network.spatial_mask(x, deterministic=True)
    logits, reconstruction, auxiliary = model(x, mask=mask)
    assert logits.shape == (1, 1140) and reconstruction.shape == x.shape
    loss = (
        torch.nn.functional.cross_entropy(logits, torch.tensor([3]))
        + 4 * (reconstruction - x.detach()).masked_select(mask).abs().mean()
        + auxiliary.mean()
    )
    loss.backward()
    for role in ("high", "low"):
        gradients = [
            p.grad
            for name, p in model.named_parameters()
            if f"step.{role}_model" in name and p.grad is not None
        ]
        assert any(g.count_nonzero() for g in gradients)
        assert all(g.isfinite().all() for g in gradients)
    return tuple(
        value.detach().clone() for value in (logits, reconstruction, auxiliary, x.grad)
    )


def verify_mixed(candidate, high, low):
    settings = dict(
        candidate, recurrent_high_block_config=high, recurrent_low_block_config=low
    )
    cfg = configuration(settings)
    model = build(cfg)
    assert len(owners(model)) == 9
    graph = inspect_model_graph(model)
    assert graph.nodes[0].parameter_count == count(model)
    roles = next(
        node.details["recurrent"]["roles"]
        for node in graph.nodes
        if node.type_name == "HierarchicalReasoningModelRecurrent"
    )
    for role in ("high", "low"):
        template = getattr(recurrence(cfg), f"{role}_block_config")
        assert type(template).__name__ == roles[role]["architecture"]
    restored = build(configuration(serialize_overrides(MODEL_PACKAGE, settings)))
    _strict_preload_model_state(model.state_dict(), restored)
    for left, right in zip(mixed_forward(model), mixed_forward(restored), strict=True):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    for p, q in zip(model.parameters(), restored.parameters(), strict=True):
        torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)
    print("mixed reload", count(model), roles)


def verify(record, *, mixed=False):
    overrides = fresh_overrides(record)
    baseline = configuration(overrides)
    candidate = dict(overrides)
    candidate.update(
        recurrent_composition_option="HierarchicalReasoningModelRecurrentConfig",
        recurrent_low_cycles=candidate.pop(
            "recurrent_latent_updates_per_answer_update"
        ),
        recurrent_high_cycles=candidate.pop("recurrent_answer_update_count"),
    )
    cfg = configuration(candidate)
    verify_templates(baseline, cfg)
    verify_image_architecture(cfg)
    if mixed:
        for high, low in (
            (None, pointwise()),
            (pointwise(), None),
            (pointwise(), stack()),
        ):
            verify_mixed(candidate, high, low)
            gc.collect()
        return
    assert count(build(baseline)) == 29_934_786
    gc.collect()
    model = build(cfg)
    optimizer = verify_owners(model)
    with TemporaryDirectory() as root:
        model.trainer = Trainer(
            accelerator="cpu",
            devices=1,
            logger=False,
            enable_checkpointing=False,
            enable_model_summary=False,
            enable_progress_bar=False,
            gradient_clip_algorithm="norm",
            gradient_clip_val=1.0,
            default_root_dir=root,
        )
        check_batch(model, optimizer, 0)
        check_restore(model, cfg)
        gc.collect()
        check_batch(model, optimizer, 170_000)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path)
    parser.add_argument(
        "--mixed",
        action="store_true",
        help="Check all three heterogeneous pairs instead",
    )
    args = parser.parse_args()
    verify(args.record, mixed=args.mixed)
