import json
from dataclasses import replace
from importlib.metadata import version
from types import SimpleNamespace

import pytest
import torch

import emperor.layers as layers
from model_runtime.inspection.model_graph import inspect_model_graph
from model_runtime.inspection.overrides import parse_overrides
from model_runtime.packages.configuration import serialize_config_value
from model_runtime.runs import (
    CheckpointContinuation,
    InvalidCheckpointContinuation,
    RunRequest,
    plan_runs,
)
from model_runtime.runs.checkpoints import CheckpointContinuationLifecycle
from models.catalog import model_package
from tests.model_packages.test_recurrent_reasoning import run_package, select_variant

CASES = (
    (layers.MultiRateRecurrentConfig(), dict(jitter_factor=1.0)),
    (
        layers.FixedPointRecurrentConfig(),
        dict(solver_config=layers.DampedFixedPointSolverConfig(damping=0.7)),
    ),
    (layers.GlobalWorkspaceRecurrentConfig(), dict(top_k=1)),
    (layers.EnergyDescentRecurrentConfig(), dict(step_size=0.345)),
    (layers.FlowReasoningRecurrentConfig(), dict(belief_updates_per_interval=3)),
    (layers.SegmentMemoryRecurrentConfig(), dict(detach_memory_flag=True)),
    (
        layers.EvolvingGraphRecurrentConfig(edge_dim=4, edge_slots=2),
        dict(address_epsilon=1.5e-5),
    ),
    (
        layers.GuidedParticlesRecurrentConfig(
            particle_count=2, latent_updates_per_answer=1
        ),
        dict(terminal_only_flag=True),
    ),
    (layers.SynchronyRecurrentConfig(), dict(max_synchrony_elements=1234567)),
    (layers.LatentProgramRecurrentConfig(), dict(step_size=0.49)),
    (layers.CallStackRecurrentConfig(), dict(teacher_forcing_probability=0.0)),
    (layers.AppendOnlyThoughtRecurrentConfig(), dict(constant_pause_flag=True)),
    (layers.LatentTreeRecurrentConfig(), dict(backup_mix=0.0)),
    (
        layers.DenoisedBlocksRecurrentConfig(block_slots=2, intervals_per_block=2),
        dict(intervals_per_block=3),
    ),
    (layers.PredictiveCorrectionRecurrentConfig(), dict(upper_step_size=0.345)),
)


def _predict(package, config, model, template):
    torch.manual_seed(31942)
    with torch.no_grad():
        if isinstance(template, layers.LatentProgramRecurrentConfig):
            return model.forward_episode(
                torch.randn(2, config.input_dim),
                torch.randn(2, 2, config.input_dim),
                torch.tensor([[1, 0], [0, 1]]),
            )
        return run_package(package, config, model)


def test_sparse_solver_template_round_trips_only_explicit_settings():
    policy = layers.DampedFixedPointSolverConfig(
        patience=5, tolerance=0.0, tokenwise_residual_flag=False
    )
    template = layers.FixedPointRecurrentConfig(solver_config=policy)
    encoded = serialize_config_value(template)
    assert json.loads(encoded) == {
        "type": "FixedPointRecurrentConfig",
        "solver_config": {
            "type": "DampedFixedPointSolverConfig",
            "patience": 5,
            "tolerance": 0.0,
            "tokenwise_residual_flag": False,
        },
    }
    package = model_package("linears/linear")
    config = select_variant(package, template, input_dim=8, hidden_dim=8, output_dim=4)
    owner = package.build_model(config).main_model
    assert owner.cfg.solver_config.damping == 1.0
    assert owner.cfg.solver_config.tolerance == 0.0
    assert owner.cfg.solver_config.tokenwise_residual_flag is False
    assert serialize_config_value(template) == encoded and policy.damping is None


@pytest.mark.parametrize(
    "template,change", CASES, ids=[type(t).__name__ for t, _ in CASES]
)
def test_planning_and_strict_continuation_use_the_typed_method(
    tmp_path, template, change
):
    assert replace(template, **change) != template
    name, dataset = "linears/linear", "Mnist"
    if isinstance(
        template,
        (
            layers.FlowReasoningRecurrentConfig,
            layers.SegmentMemoryRecurrentConfig,
            layers.EvolvingGraphRecurrentConfig,
        ),
    ):
        name, dataset = "bert/linear", "PennTreebankBertPretraining"
    if isinstance(template, layers.AppendOnlyThoughtRecurrentConfig):
        name, dataset = "gpt/linear", "PennTreebank"
    package = model_package(name)
    plan = plan_runs(
        package,
        RunRequest(
            presets=("baseline",),
            datasets=(dataset,),
            overrides=dict(
                recurrent_flag=True,
                recurrent_composition_option=type(template).__name__,
                recurrent_variant_config=template,
            ),
        ),
    )
    recovered = parse_overrides(package, plan.runs[0].overrides).values
    assert recovered["recurrent_variant_config"] == template
    assert recovered["recurrent_composition_option"] is type(template)
    sizes = (
        dict(input_dim=8, hidden_dim=8, output_dim=4, stack_num_layers=1)
        if name.startswith("linears/")
        else {}
    )
    config = select_variant(package, template, **sizes)
    source = package.build_model(config).eval()
    owner = next(m for m in source.modules() if type(m) is template.registry_owner())
    graph = inspect_model_graph(source)
    node = next(n for n in graph.nodes if n.type_name == type(owner).__name__)
    assert node.description and node.details["recurrent"]["active_steps"] == 2
    _predict(package, config, source, template)
    path = tmp_path / "recurrent.ckpt"
    torch.save(
        {
            "pytorch-lightning_version": version("lightning"),
            "epoch": 0,
            "global_step": 1,
            "optimizer_states": [{}],
            "state_dict": source.state_dict(),
        },
        path,
    )
    expected = _predict(package, config, source, template)
    for altered in (False, True):
        other = replace(template, **change) if altered else template.with_defaults()
        chosen = select_variant(package, other, **sizes)
        target = package.build_model(chosen).eval()
        assert {k: v.shape for k, v in target.state_dict().items()} == {
            k: v.shape for k, v in source.state_dict().items()
        }
        with CheckpointContinuationLifecycle.admit(
            CheckpointContinuation(path), SimpleNamespace(runs=(object(),))
        ) as lifecycle:
            preload = lifecycle.bind_training_runs(
                [SimpleNamespace(num_epochs=2)]
            ).strict_model_preloader
            assert preload is not None
            if altered:
                before = {k: v.clone() for k, v in target.state_dict().items()}
                with pytest.raises(InvalidCheckpointContinuation, match="recurrent"):
                    preload(target)
                assert all(
                    torch.equal(value, before[key])
                    for key, value in target.state_dict().items()
                )
            else:
                preload(target)
                torch.testing.assert_close(
                    _predict(package, config, target, template),
                    expected,
                    rtol=0,
                    atol=0,
                )


@pytest.mark.parametrize(
    "template", [t for t, _ in CASES], ids=[type(t).__name__ for t, _ in CASES]
)
def test_dynamic_bias_generator_actually_executes_in_the_processing_stack(template):
    from contextlib import ExitStack

    from emperor.augmentations.adaptive_parameters import AdditiveDynamicBiasConfig

    name = "linears/linear_adaptive"
    if isinstance(
        template,
        (
            layers.FlowReasoningRecurrentConfig,
            layers.SegmentMemoryRecurrentConfig,
            layers.EvolvingGraphRecurrentConfig,
        ),
    ):
        name = "bert/linear_adaptive"
    if isinstance(template, layers.AppendOnlyThoughtRecurrentConfig):
        name = "gpt/linear_adaptive"
    package = model_package(name)
    settings = dict(
        hidden_dim=32, bias_option_flag=True, bias_option=AdditiveDynamicBiasConfig
    )
    if name.startswith("linears/"):
        settings.update(input_dim=32, output_dim=4, stack_num_layers=2)
    torch.manual_seed(5781)
    cfg = select_variant(package, template, **settings)
    model = package.build_model(cfg).eval()
    owner = next(m for m in model.modules() if type(m) is template.registry_owner())
    generators = [
        m
        for m in owner.block_model.modules()
        if isinstance(getattr(m, "cfg", None), AdditiveDynamicBiasConfig)
    ]
    assert generators
    seen = set()
    with ExitStack() as stack:
        for module in generators:
            stack.enter_context(
                module.register_forward_hook(lambda m, *_: seen.add(id(m)))
            )
        if isinstance(template, layers.LatentProgramRecurrentConfig):
            y = model.forward_episode(
                torch.randn(2, 32),
                torch.randn(2, 2, 32),
                torch.tensor([[0, 1], [2, 3]]),
            )
        else:
            y = run_package(package, cfg, model)
    assert seen and torch.isfinite(y).all()
    y.square().sum().backward()
    assert any(
        p.grad is not None and p.grad.isfinite().all() and p.grad.count_nonzero()
        for m in generators
        if id(m) in seen
        for p in m.parameters()
    )
