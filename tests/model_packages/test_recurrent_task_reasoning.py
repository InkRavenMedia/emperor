"""Public task-specific reasoning paths with their actual prediction heads."""

from copy import deepcopy

import pytest
import torch

import emperor.layers as layers
from model_runtime.inspection import configuration_schema
from models.catalog import discover_model_packages, model_package
from tests.model_packages.test_recurrent_reasoning import select_variant


@pytest.mark.parametrize("name", [p.catalog_key for p in discover_model_packages()])
def test_support_search_requires_a_compatible_classification_episode(name):
    choices = {f.key: f for f in configuration_schema(model_package(name)).fields}
    names = choices["RECURRENT_COMPOSITION_OPTION"].choices
    assert ("LatentProgramRecurrentConfig" in names) == name.startswith("linears/")


@pytest.mark.parametrize("name", ["linears/linear", "linears/linear_adaptive"])
def test_query_predictions_depend_only_on_this_tasks_valid_support(name):
    from emperor.layers import LatentProgramRecurrentConfig

    torch.manual_seed(138)
    package = model_package(name)
    template = LatentProgramRecurrentConfig(step_size=0.25, max_support_pairs=5)
    config = select_variant(
        package, template, input_dim=32, hidden_dim=32, output_dim=4
    )
    model = package.build_model(config).eval()
    assert model.main_model.cfg.num_classes == 4 and template.num_classes is None
    x = torch.randn(2, 32)
    inputs = torch.randn(2, 3, 32)
    ids = torch.tensor([[2, 1, -1], [0, 2, 1]])
    mask = torch.tensor([[True, True, False], [True, True, True]])
    with pytest.raises(ValueError, match="forward_episode"):
        model(x)
    before = {key: p.detach().clone() for key, p in model.named_parameters()}
    scores = []
    with (
        torch.inference_mode(),
        model.output_model.register_forward_hook(
            lambda m, args, o: scores.append(o.hidden.shape)
        ),
    ):
        y = model.forward_episode(x, inputs, ids, support_mask=mask)
    assert y.shape == (2, 4) and torch.isfinite(y).all()
    assert (5, 4) in scores and scores[-1] == (2, 4)
    assert all(
        p.grad is None and torch.equal(p, before[key])
        for key, p in model.named_parameters()
    )
    other = inputs.clone()
    other[0, 2].fill_(float("nan"))
    other[1].mul_(10)
    mixed = ids.clone()
    mixed[1] = 0
    mixed[0, 2] = 999
    with torch.no_grad():
        repeat = model.forward_episode(x, other, mixed, support_mask=mask)
        torch.testing.assert_close(y[0], repeat[0])
        assert not torch.allclose(y[1], repeat[1])
        fresh = package.build_model(config).eval()
        fresh.load_state_dict(deepcopy(model.state_dict()), strict=True)
        torch.testing.assert_close(
            fresh.forward_episode(x, inputs, ids, support_mask=mask), y
        )
    bad = mask.clone()
    bad[1] = False
    with pytest.raises(ValueError, match="support"):
        model.forward_episode(x, inputs, ids, support_mask=bad)
    with pytest.raises(ValueError, match="eval"):
        model.train().forward_episode(x, inputs, ids, support_mask=mask)


@pytest.mark.parametrize("name", [p.catalog_key for p in discover_model_packages()])
def test_a_stack_executes_a_bounded_action_trace(name):
    from emperor.layers import CallStackRecurrentConfig
    from tests.model_packages.test_recurrent_reasoning import run_package

    torch.manual_seed(931)
    package = model_package(name)
    choices = {f.key: f for f in configuration_schema(package).fields}
    names = choices["RECURRENT_COMPOSITION_OPTION"].choices
    if name.startswith(("gpt/", "transformer/")):
        assert "CallStackRecurrentConfig" not in names
        return
    assert "CallStackRecurrentConfig" in names
    template = CallStackRecurrentConfig(max_stack_depth=3)
    config = select_variant(package, template)
    model = package.build_model(config).eval()
    owner = next(m for m in model.modules() if type(m) is template.registry_owner())
    calls = []
    with owner.block_model.register_forward_hook(lambda *_: calls.append(1)):
        y = run_package(package, config, model)
    assert 1 <= len(calls) <= 2 and torch.isfinite(y).all()
    y.square().sum().backward()
    assert any(
        p.grad is not None and p.grad.isfinite().all() and p.grad.count_nonzero()
        for p in owner.block_model.parameters()
    )
    package.build_model(config).load_state_dict(model.state_dict(), strict=True)


@pytest.mark.parametrize("name", [p.catalog_key for p in discover_model_packages()])
def test_append_only_feedback_requires_a_causal_language_model(name):
    choices = {f.key: f for f in configuration_schema(model_package(name)).fields}
    names = choices["RECURRENT_COMPOSITION_OPTION"].choices
    assert ("AppendOnlyThoughtRecurrentConfig" in names) == name.startswith("gpt/")


@pytest.mark.parametrize(
    "name",
    [
        p.catalog_key
        for p in discover_model_packages()
        if p.catalog_key.startswith("gpt/")
    ],
)
def test_gpt_uses_private_positioned_thoughts_for_each_shifted_prediction(name):
    from emperor.layers import AppendOnlyThoughtRecurrentConfig

    torch.manual_seed(394)
    package = model_package(name)
    template = AppendOnlyThoughtRecurrentConfig(
        max_prefix_tokens=8, max_prefix_calls=12
    )
    config = select_variant(package, template, sequence_length=4)
    model = package.build_model(config).eval()
    owner = model.transformer
    assert (
        owner.cfg.use_package_embedding_flag
        and template.use_package_embedding_flag is None
    )
    assert config.experiment_config.positional_embedding_config.num_embeddings == 8
    tokens = torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1]])
    mask = torch.tensor([[1, 1, 1, 1], [0, 1, 0, 1]])
    calls = []
    with owner.block_model.register_forward_hook(lambda *_: calls.append(1)):
        logits, aux = model(tokens, attention_mask=mask)
    assert len(calls) == 12 and logits.shape == (2, 4, 16)
    assert torch.isfinite(logits).all() and torch.isfinite(aux)
    logits[0, 1].square().sum().backward()
    assert any(
        p.grad is not None and p.grad.isfinite().all() and p.grad.count_nonzero()
        for p in owner.block_model.parameters()
    )
    assert model.token_embedding.weight.grad is not None
    with torch.no_grad():
        other = tokens.clone()
        other[0, 2:] = 7
        other[1, ::2] = 9
        compare = model(other, attention_mask=mask)[0]
        torch.testing.assert_close(compare[0, :2], logits[0, :2])
        torch.testing.assert_close(compare[1, 1::2], logits[1, 1::2])
        short = model(tokens[1:, 1::2])[0]
        torch.testing.assert_close(short[0], logits[1, 1::2], rtol=2e-4, atol=2e-5)
        fresh = package.build_model(config).eval()
        fresh.load_state_dict(model.state_dict(), strict=True)
        torch.testing.assert_close(fresh(tokens, attention_mask=mask)[0], logits)


@pytest.mark.parametrize("name", [p.catalog_key for p in discover_model_packages()])
@pytest.mark.parametrize(
    "choice",
    [
        "LatentTreeRecurrentConfig",
        "DenoisedBlocksRecurrentConfig",
        "PredictiveCorrectionRecurrentConfig",
    ],
)
def test_planning_and_correction_use_the_selected_package_stacks(name, choice):
    from tests.model_packages.test_recurrent_reasoning import (
        run_package,
        verify_package_variant,
    )

    package = model_package(name)
    names = {f.key: f for f in configuration_schema(package).fields}[
        "RECURRENT_COMPOSITION_OPTION"
    ].choices
    allowed = not name.startswith(("gpt/", "transformer/"))
    if choice == "DenoisedBlocksRecurrentConfig" and name.startswith("mlp_mixer/"):
        allowed = False
    assert (choice in names) == allowed
    if not allowed:
        return
    torch.manual_seed(931)
    method = getattr(layers, choice)
    if choice == "LatentTreeRecurrentConfig":
        verify_package_variant(
            package,
            method(tree_depth=2, action_count=2, max_tree_nodes=7),
            calls_per_step=3,
        )
    elif choice == "DenoisedBlocksRecurrentConfig":
        verify_package_variant(
            package,
            method(block_slots=2, intervals_per_block=2, latent_dim=4),
            calls_per_step=2,
        )
    else:
        config = select_variant(package, method(feedback_weight=0.25))
        model = package.build_model(config).eval()
        owner = next(m for m in model.modules() if type(m) is method().registry_owner())
        lower = owner.block_model
        upper = owner.step.upper_block_model
        assert type(upper) is type(lower)
        assert not {id(p) for p in lower.parameters()}.intersection(
            id(p) for p in upper.parameters()
        )
        calls = []
        with (
            lower.register_forward_hook(lambda *_: calls.append("lower")),
            upper.register_forward_hook(lambda *_: calls.append("upper")),
        ):
            y = run_package(package, config, model)
        assert calls == ["lower", "upper"] * 3 and torch.isfinite(y).all()
        y.square().sum().backward()
        for module in (
            lower,
            upper,
            owner.step.lower_predictor,
            owner.step.upper_predictor,
        ):
            assert any(
                p.grad is not None
                and p.grad.isfinite().all()
                and p.grad.count_nonzero()
                for p in module.parameters()
            )
        package.build_model(config).eval().load_state_dict(
            model.state_dict(), strict=True
        )


@pytest.mark.parametrize(
    "package_name,option",
    [
        ("linears/linear", "FlowReasoningRecurrentConfig"),
        ("linears/linear_adaptive", "AppendOnlyThoughtRecurrentConfig"),
        ("bert/linear", "LatentProgramRecurrentConfig"),
        ("gpt/linear", "FixedPointRecurrentConfig"),
        ("experts/linear", "SegmentMemoryRecurrentConfig"),
        ("mlp_mixer/linear", "DenoisedBlocksRecurrentConfig"),
        ("parametric/parametric_matrix", "EvolvingGraphRecurrentConfig"),
        ("transformer/linear", "GlobalWorkspaceRecurrentConfig"),
        ("transformer/expert_linear", "SynchronyRecurrentConfig"),
    ],
)
def test_programmatic_overrides_respect_the_same_caller_contract(package_name, option):
    from tests.model_packages.test_recurrent_role_overrides import pointwise
    from tests.model_packages.test_recurrent_variants import experiment_configuration

    package = model_package(package_name)
    method = getattr(layers, option)
    controls = dict(
        recurrent_flag=True,
        recurrent_composition_option=method,
        recurrent_variant_config=method(block_config=pointwise()),
    )
    with pytest.raises(ValueError, match=f"{option}|recurrent_composition_option"):
        experiment_configuration(package, package_name.split("/")[0], controls)


@pytest.mark.parametrize(
    "name,method,settings,field,exact",
    [
        (
            "linears/linear",
            "SynchronyRecurrentConfig",
            dict(action_neurons=1, output_neurons=1, history_length=1),
            "max_synchrony_elements",
            2048,
        ),
        (
            "linears/linear",
            "LatentProgramRecurrentConfig",
            {},
            "max_episode_elements",
            32 * 36,
        ),
        (
            "bert/linear",
            "CallStackRecurrentConfig",
            dict(max_stack_depth=7),
            "max_stack_elements",
            2 * 4 * 32 * 8,
        ),
        ("gpt/linear", "AppendOnlyThoughtRecurrentConfig", {}, "max_prefix_tokens", 8),
        ("gpt/linear", "AppendOnlyThoughtRecurrentConfig", {}, "max_prefix_calls", 12),
        (
            "gpt/linear",
            "AppendOnlyThoughtRecurrentConfig",
            {},
            "max_thought_elements",
            2 * 4 * 32 * 2,
        ),
        (
            "linears/linear",
            "LatentTreeRecurrentConfig",
            dict(tree_depth=2, action_count=2),
            "max_tree_nodes",
            7,
        ),
        (
            "linears/linear",
            "LatentTreeRecurrentConfig",
            dict(tree_depth=2, action_count=2),
            "max_tree_elements",
            2 * 32 * 32,
        ),
        (
            "bert/linear",
            "DenoisedBlocksRecurrentConfig",
            dict(intervals_per_block=3),
            "max_denoiser_calls",
            6,
        ),
        (
            "bert/linear",
            "DenoisedBlocksRecurrentConfig",
            dict(block_slots=10, latent_dim=32),
            "max_block_elements",
            2 * (4 + 10 * 2) * 32,
        ),
        (
            "linears/linear",
            "PredictiveCorrectionRecurrentConfig",
            {},
            "max_level_elements",
            32 * 32,
        ),
    ],
)
def test_inspection_accepts_exact_storage_and_compute_limits(
    name, method, settings, field, exact
):
    from model_runtime.inspection import InspectionError
    from model_runtime.inspection.preflight import preflight_inspection_configuration

    package = model_package(name)
    selector = getattr(layers, method)
    args = dict(
        batch_size=2,
        input_dim=32,
        hidden_dim=32,
        output_dim=4,
        recurrent_flag=True,
        recurrent_max_steps=2,
        recurrent_initial_iterations=2,
        recurrent_composition_option=selector,
    )
    if not name.startswith("linears/"):
        args.update(sequence_length=4, output_dim=32)

    def estimate(budget):
        return preflight_inspection_configuration(
            package,
            {
                **args,
                "recurrent_variant_config": selector(**settings, **{field: budget}),
            },
            package.default_preset,
        )

    assert estimate(exact) > 0
    with pytest.raises(InspectionError, match="Reasoning"):
        estimate(exact - 1)


@pytest.mark.parametrize(
    "name,method,settings,private",
    [
        ("bert/linear", "DenoisedBlocksRecurrentConfig", dict(block_slots=5), 5),
        (
            "bert/linear",
            "SegmentMemoryRecurrentConfig",
            dict(segment_length=2, memory_slots=2),
            6,
        ),
        (
            "gpt/linear",
            "SegmentMemoryRecurrentConfig",
            dict(segment_length=2, memory_slots=2),
            6,
        ),
    ],
)
def test_native_attention_has_room_for_private_slots(name, method, settings, private):
    from tests.model_packages.test_recurrent_reasoning import run_package

    package = model_package(name)
    template = getattr(layers, method)(**settings)
    config = select_variant(package, template, sequence_length=4)
    model = package.build_model(config).eval()
    owner = next(m for m in model.modules() if type(m) is template.registry_owner())
    assert config.sequence_length == 4
    observed = []
    with owner.block_model.register_forward_pre_hook(
        lambda module, args: observed.append(args[0].hidden.size(1))
    ):
        outputs = run_package(package, config, model)
    assert template.block_config is None
    assert observed and max(observed) == private
    assert torch.isfinite(outputs).all()


def test_latent_program_estimate_covers_one_pair_per_task():
    from emperor.layers import LatentProgramRecurrentConfig
    from model_runtime.inspection import InspectionError
    from model_runtime.inspection.preflight import preflight_inspection_configuration

    package = model_package("linears/linear")
    overrides = dict(
        input_dim=8,
        output_dim=4,
        batch_size=16,
        hidden_dim=8,
        recurrent_flag=True,
        recurrent_composition_option=LatentProgramRecurrentConfig,
    )

    def estimate(cap):
        return preflight_inspection_configuration(
            package,
            {
                **overrides,
                "recurrent_variant_config": LatentProgramRecurrentConfig(
                    max_episode_elements=cap
                ),
            },
            package.default_preset,
        )

    assert estimate(192) > 0
    with pytest.raises(InspectionError, match="episode"):
        estimate(191)


@pytest.mark.parametrize(
    "name,variant,settings",
    [
        ("bert/linear", "FlowReasoningRecurrentConfig", {}),
        (
            "bert/expert_linear_adaptive",
            "FlowReasoningRecurrentConfig",
            {"solution_classes": 16},
        ),
        ("gpt/linear", "AppendOnlyThoughtRecurrentConfig", {}),
        ("linears/linear", "LatentProgramRecurrentConfig", {}),
        ("linears/linear_adaptive", "LatentProgramRecurrentConfig", {"num_classes": 4}),
    ],
)
def test_cluster_cannot_replace_the_package_task_context(name, variant, settings):
    method = getattr(layers, variant)
    overrides = (
        dict(input_dim=32, hidden_dim=32, output_dim=4)
        if name.startswith("linears/")
        else {}
    )
    with pytest.raises(ValueError, match="(?i)cluster"):
        select_variant(
            model_package(name),
            method(**settings),
            cluster_flag=True,
            cluster_x_axis_total_neurons=2,
            **overrides,
        )


@pytest.mark.parametrize("name", ["bert/linear", "gpt/linear", "linears/linear"])
def test_cluster_retains_a_method_without_private_task_bindings(name):
    from emperor.layers import MultiRateRecurrentConfig
    from tests.model_packages.test_recurrent_reasoning import run_package

    torch.manual_seed(311)
    package = model_package(name)
    config = select_variant(
        package,
        MultiRateRecurrentConfig(minimum_rate=0.25),
        cluster_flag=True,
        cluster_x_axis_total_neurons=2,
    )
    model = package.build_model(config).eval()
    owner = MultiRateRecurrentConfig().registry_owner()
    owners = [m for m in model.modules() if type(m) is owner]
    assert len(owners) == 2
    assert all(m.cfg.minimum_rate == 0.25 for m in owners)
    with torch.inference_mode():
        logits = run_package(package, config, model)
    assert torch.isfinite(logits).all()


@pytest.mark.parametrize(
    "variant", ["AppendOnlyThoughtRecurrentConfig", "SegmentMemoryRecurrentConfig"]
)
def test_private_gpt_sequences_reject_token_convergence_at_configuration(variant):
    with pytest.raises(ValueError, match="(?i)token convergence"):
        select_variant(
            model_package("gpt/linear"),
            getattr(layers, variant)(),
            decoder_token_kl_threshold=0.05,
        )
