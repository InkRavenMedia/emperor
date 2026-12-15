import pytest
import torch

from emperor.experiments import ExperimentTask
from models.catalog import model_package

PACKAGE = model_package("vit/expert_linear_adaptive")
TASK = ExperimentTask.IMAGE_CLASSIFICATION_RECONSTRUCTION
CLUSTER = {
    "cluster_flag": True,
    "cluster_routing_mode": "LEARNED",
    "cluster_x_axis_total_neurons": 2,
    "cluster_terminal_top_k": 2,
    "hidden_dim": 8,
    "stack_num_layers": 1,
    "image_patch_size": 16,
}


def configuration(**settings):
    parsed = PACKAGE.runtime_defaults_spec.parse_overrides({**CLUSTER, **settings})
    return PACKAGE.build_configuration(experiment_task=TASK, config_overrides=parsed)


def test_local_configuration_is_explicit_and_defaults_to_shared_reconstruction():
    baseline = configuration()
    assert (
        getattr(baseline.experiment_config.encoder_config, "learning_config", None)
        is None
    )
    candidate = configuration(local_learning_flag=True)
    learning = candidate.experiment_config.encoder_config.learning_config
    assert learning.feedback.reconstruction.weight == 1.0
    assert learning.feedback.memory is None
    assert learning.feedback.synthetic is None
    assert learning.feedback.projections.trunk.input_dim == candidate.hidden_dim
    assert learning.exit.rounds == 2


@pytest.mark.parametrize("role", ["trunk", "reconstruction", "memory", "synthetic"])
def test_feedback_grouping_must_include_every_image_position_before_build(role):
    from dataclasses import replace

    from emperor.augmentations.adaptive_parameters import (
        AdaptiveParameterGroupingScopeOptions as Scope,
    )
    from emperor.augmentations.adaptive_parameters import (
        AdaptiveParameterInputOrderOptions as Order,
    )
    from emperor.augmentations.adaptive_parameters import MeanGroupingConfig

    settings = {
        "local_learning_flag": True,
        "local_learning_memory_flag": True,
        "local_learning_synthetic_flag": True,
        "local_learning_shared_flag": role in ("trunk", "reconstruction"),
        "cluster_nucleus_compression_flag": True,
        "cluster_nucleus_compression_slots": 4,
    }
    config = configuration(local_learning_flag=True)
    learning = config.experiment_config.encoder_config.learning_config
    trunk = learning.feedback.projections.trunk
    for length in (4, 5):
        grouping = MeanGroupingConfig(
            scope=Scope.SEQUENCE,
            sequence_length=length,
            input_order=Order.BATCH_FIRST,
            chunk_size=2,
        )
        augmentation = replace(
            trunk.adaptive_augmentation_config, grouping_config=grouping
        )
        settings[f"local_learning_{role}_config"] = replace(
            trunk, adaptive_augmentation_config=augmentation
        )
        if length == 4:
            with pytest.raises(ValueError, match=rf"{role}.*sequence_length.*5"):
                configuration(**settings)
        else:
            configuration(**settings)


def test_external_rgb_training_stays_on_decoder_and_ce_reaches_one_candidate():
    torch.manual_seed(127)
    config = configuration(local_learning_flag=True, local_learning_fixed_rounds=1)
    model = PACKAGE.build_model(config).train()
    encoder = model.network.encoder
    images = torch.randn(1, 3, 32, 32)
    logits, rgb, _ = model(images)
    rgb.square().mean().backward(retain_graph=True)
    assert any(p.grad is not None for p in model.network.decoder.parameters())
    assert all(p.grad is None for p in encoder.parameters())
    model.zero_grad(set_to_none=True)
    torch.nn.functional.cross_entropy(logits, torch.tensor([13])).backward()
    candidates = encoder.transformer.cluster.values()
    assert (
        sum(
            any(
                p.grad is not None and p.grad.abs().sum().item() > 0
                for p in site.nucleus.parameters()
            )
            for site in candidates
        )
        == 1
    )
    assert all(p.grad is None for p in encoder.patch.parameters())
    assert all(p.grad is None for p in encoder.transformer.entry_sampler.parameters())


def test_inspection_estimate_counts_each_materialized_role_and_trunk_once_per_site():
    from model_runtime.inspection.preflight import preflight_inspection_configuration

    spec = PACKAGE.runtime_defaults_spec
    settings = spec.parse_overrides(CLUSTER)
    estimates = []
    for options in (
        {},
        {"local_learning_flag": True},
        {"local_learning_flag": True, "local_learning_synthetic_flag": True},
        {
            "local_learning_flag": True,
            "local_learning_synthetic_flag": True,
            "local_learning_shared_flag": False,
        },
    ):
        estimates.append(
            preflight_inspection_configuration(
                PACKAGE,
                {**settings, **options},
                PACKAGE.default_preset,
                effective_configuration=configuration(**options),
            )
        )
    baseline, reconstruction, shared, independent = estimates
    assert reconstruction > baseline
    assert shared - reconstruction == 2 * (8 * 8 + 8)
    assert independent > shared


def test_joint_training_routes_one_masked_pass_through_each_feedback_role():
    torch.manual_seed(911)
    config = configuration(
        local_learning_flag=True,
        local_learning_memory_flag=True,
        local_learning_synthetic_flag=True,
        local_learning_readiness_flag=True,
        local_learning_readiness_min_rounds=2,
        cluster_max_steps=1,
        cluster_attention_residual_flag=True,
        cluster_nucleus_compression_flag=True,
        cluster_nucleus_compression_slots=4,
    )
    model = PACKAGE.build_model(config).train()
    encoder = model.network.encoder
    cluster = encoder.transformer
    with torch.no_grad():
        for site in cluster.cluster.values():
            router = site.terminal.sampler.router.model.layers[0].model
            router.weight_params.zero_()
            router.bias_params.fill_(-5)
            targets = site.terminal.neuron_connections
            for index, coordinate in enumerate(cluster.entry_coordinates):
                router.bias_params[(targets == coordinate).all(1)] = 2 - index

    images = torch.randn(2, 3, 32, 32)
    received = []
    with encoder.patch.register_forward_pre_hook(
        lambda _module, args: received.append(args[0])
    ):
        loss = model.training_step(
            (images, torch.tensor([0, 5]), torch.tensor([1, 999])), 0
        )
    (masked,) = received
    assert (masked == 0).any() and (masked != 0).any()
    assert loss.isfinite()
    loss.backward()
    owners = [
        encoder.patch,
        model.network.classifier,
        model.network.decoder,
        cluster.entry_sampler,
    ]
    for site in cluster.cluster.values():
        heads = site.feedback.projections
        owners.extend(
            [
                site.readiness,
                site.nucleus,
                heads.trunk,
                heads.reconstruction,
                heads.memory,
                heads.synthetic,
            ]
        )
    for owner in owners:
        assert any(
            p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum() > 0
            for p in owner.parameters()
        ), type(owner)
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for site in cluster.cluster.values()
        for p in site.terminal.parameters()
    )


def test_saved_overrides_rebuild_independent_typed_projection_families():
    from emperor.augmentations.adaptive_parameters import (
        AdaptiveLinearLayerConfig,
        AdaptiveParameterAugmentationConfig,
        OuterProductDynamicWeightConfig,
    )
    from emperor.linears import LinearLayerConfig
    from models._projection_model import projection_stack_config

    spec = PACKAGE.runtime_defaults_spec
    dense = LinearLayerConfig(bias_flag=False)
    outer = AdaptiveLinearLayerConfig(
        bias_flag=True,
        adaptive_augmentation_config=AdaptiveParameterAugmentationConfig(
            weight_config=OuterProductDynamicWeightConfig(
                generator_depth=1,
                share_generator_flag=True,
                model_config=projection_stack_config(dense, num_layers=1, hidden_dim=8),
            )
        ),
    )
    options = {
        **CLUSTER,
        "local_learning_flag": True,
        "local_learning_shared_flag": False,
        "local_learning_memory_flag": True,
        "local_learning_synthetic_flag": True,
        "local_learning_synthetic_injection_weight": 0.0,
        "local_learning_synthetic_return_weight": 0.2,
        "local_learning_synthetic_config": outer,
        "local_learning_memory_config": dense,
    }
    snapshot = spec.serialize_overrides(options)
    restored = spec.parse_overrides(snapshot)
    assert spec.serialize_overrides(restored) == snapshot
    config = PACKAGE.build_configuration(
        experiment_task=TASK, config_overrides=restored
    )
    feedback = config.experiment_config.encoder_config.learning_config.feedback
    assert feedback.projections.trunk is None
    assert feedback.projections.memory == dense
    assert feedback.projections.synthetic == outer
    assert feedback.synthetic.injection_weight == 0.0
    assert feedback.synthetic.return_weight == 0.2
    model = PACKAGE.build_model(config).train()
    _, _, local = model(torch.randn(1, 3, 32, 32))
    local.backward()
    for site in model.network.encoder.transformer.cluster.values():
        assert any(
            p.grad is not None for p in site.feedback.projections.synthetic.parameters()
        )


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        (
            {"local_learning_flag": False, "local_learning_memory_flag": False},
            "local_learning_flag",
        ),
        (
            {"local_learning_synthetic_return_weight": 0.0},
            "local_learning_synthetic_flag",
        ),
        ({"cluster_flag": False}, "cluster_flag"),
        ({"cluster_halting_flag": True}, "cluster_halting_flag"),
        ({"cluster_routing_mode": "SEQUENTIAL"}, "LEARNED"),
        ({"cluster_routing_balance_loss_weight": 0.01}, "routing_balance"),
        ({"cluster_terminal_sampler_switch_loss_weight": 0.01}, "Terminal"),
        ({"cluster_beam_width": 2}, "beam"),
        ({"cluster_terminal_top_k": 28}, "terminal_top_k"),
        ({"sequence_expansion_flag": True}, "expansion"),
        (
            {"local_learning_fixed_rounds": 2, "local_learning_readiness_flag": True},
            "fixed rounds",
        ),
    ],
)
def test_incompatible_local_controls_fail_at_configuration_time(overrides, reason):
    with pytest.raises(ValueError, match=reason):
        configuration(**{"local_learning_flag": True, **overrides})


def test_standard_classifier_can_select_local_learning():
    parsed = PACKAGE.runtime_defaults_spec.parse_overrides(
        {**CLUSTER, "image_patch_size": 14, "local_learning_flag": True}
    )
    config = PACKAGE.build_configuration(config_overrides=parsed)
    assert config.experiment_config.encoder_config.learning_config is not None


def test_runtime_backbone_carries_the_same_cluster_feedback_options():
    from models.vit.expert_linear_adaptive.config_builder import (
        VitExpertLinearAdaptiveConfigBuilder,
    )
    from models.vit.expert_linear_adaptive.runtime_defaults import runtime_from_flat

    parsed = PACKAGE.runtime_defaults_spec.parse_overrides(
        {**CLUSTER, "local_learning_flag": True}
    )
    runtime = runtime_from_flat(parsed)
    backbone = VitExpertLinearAdaptiveConfigBuilder(runtime=runtime).build()
    assert backbone.experiment_config.encoder_config.learning_config is not None


def test_cli_builds_three_way_independent_feedback_from_joint_task_controls():
    from tests.model_packages.test_soft_moe_cli import cli_values

    settings = cli_values(
        PACKAGE,
        """
        --cluster-flag true --cluster-routing-mode LEARNED
        --cluster-x-axis-total-neurons 3 --cluster-terminal-top-k 3
        --hidden-dim 8 --stack-num-layers 1 --image-patch-size 16
        --local-learning-flag true --local-learning-shared-flag false
        --local-learning-memory-flag true --local-learning-synthetic-flag true
        """.split(),
    )
    config = PACKAGE.build_configuration(
        experiment_task=TASK, config_overrides=settings
    )
    cluster = PACKAGE.build_model(config).network.encoder.transformer
    assert cluster.entry_sampler.sampler_config.top_k == 3
    for site in cluster.cluster.values():
        assert site.terminal.sampler.sampler_config.top_k == 3
        projections = site.feedback.projections
        assert projections.trunk is None
        assert (
            len(
                {
                    id(projections.reconstruction),
                    id(projections.synthetic),
                    id(projections.memory),
                }
            )
            == 3
        )


def test_local_vit016_composition_uses_recurrent_compression_and_soft_experts():
    config = configuration(
        hidden_dim=32,
        image_patch_size=5,
        image_patch_stride=3,
        stack_num_layers=2,
        cluster_x_axis_total_neurons=11,
        cluster_y_axis_total_neurons=11,
        cluster_initial_x_axis_total_neurons=3,
        cluster_initial_y_axis_total_neurons=3,
        cluster_max_steps=7,
        cluster_adaptive_router_flag=True,
        cluster_attention_residual_flag=True,
        cluster_nucleus_compression_flag=True,
        cluster_nucleus_compression_slots=32,
        cluster_growth_threshold=100_000,
        cluster_growth_local_maturity_flag=True,
        cluster_growth_warmup_steps=20_000,
        attention_option="SoftMixtureAttentionConfig",
        expert_option="SoftMixtureOfExpertsConfig",
        attention_soft_moe_num_experts=4,
        soft_moe_num_experts=4,
        soft_moe_slots_per_expert=4,
        weight_option_flag=True,
        weight_option="MatrixWeightsMixtureConfig",
        weight_mixture_num_experts=32,
        recurrent_flag=True,
        recurrent_composition_option="TinyRecursiveModelRecurrentConfig",
        recurrent_compression_slots=12,
        recurrent_answer_update_count=10,
        recurrent_initial_iterations=2,
        recurrent_iteration_increment=1,
        recurrent_forward_calls_before_iteration_increment=20_000,
        recurrent_latent_updates_per_answer_update=2,
        recurrent_stack_halting_flag=True,
        local_learning_flag=True,
        local_learning_memory_flag=True,
        local_learning_synthetic_flag=True,
        local_learning_readiness_flag=True,
    )
    cluster = config.experiment_config.encoder_config
    neuron = cluster.neuron_config
    assert cluster.max_steps == 7 and cluster.halting_config is None
    assert cluster.entry_sampler_config.top_k == 2
    assert neuron.sequence_compression_config.max_slots == 32
    assert neuron.nucleus_config.model_config.compression_config.max_slots == 12
    feedback = cluster.learning_config.feedback
    assert (
        feedback.projections.trunk.adaptive_augmentation_config.weight_config.num_experts
        == 32
    )
    assert feedback.memory is not None and feedback.synthetic is not None


def test_small_recurrent_soft_mixture_runs_both_compression_stages_with_feedback():
    torch.manual_seed(314)
    config = configuration(
        image_patch_size=8,
        cluster_adaptive_router_flag=True,
        cluster_nucleus_compression_flag=True,
        cluster_nucleus_compression_slots=8,
        cluster_attention_residual_flag=True,
        attention_option="SoftMixtureAttentionConfig",
        expert_option="SoftMixtureOfExpertsConfig",
        attention_soft_moe_num_experts=2,
        soft_moe_num_experts=2,
        soft_moe_slots_per_expert=1,
        weight_option_flag=True,
        weight_option="MatrixWeightsMixtureConfig",
        weight_mixture_num_experts=4,
        recurrent_flag=True,
        recurrent_composition_option="TinyRecursiveModelRecurrentConfig",
        recurrent_compression_slots=4,
        recurrent_answer_update_count=2,
        recurrent_latent_updates_per_answer_update=1,
        recurrent_stack_halting_flag=True,
        local_learning_flag=True,
        local_learning_memory_flag=True,
        local_learning_synthetic_flag=True,
        local_learning_readiness_flag=True,
        local_learning_readiness_shared_summary_flag=True,
    )
    model = PACKAGE.build_model(config).train()
    batch = (torch.randn(1, 3, 32, 32), torch.tensor([0]), torch.tensor([1]))
    loss = model.training_step(batch, 0)
    assert loss.isfinite()
    loss.backward()
    for site in model.network.encoder.transformer.cluster.values():
        gradients = [p.grad for p in site.feedback.parameters() if p.grad is not None]
        assert gradients and all(grad.isfinite().all() for grad in gradients)


@pytest.mark.parametrize("objective", ["classification", "reconstruction"])
def test_local_configuration_rejects_single_objective_before_model_build(objective):
    with pytest.raises(ValueError, match="joint"):
        configuration(local_learning_flag=True, objective=objective)


def test_inspection_exposes_role_controls_and_counts_each_shared_trunk_once():
    from model_runtime.inspection import (
        InspectionRequest,
        configuration_schema,
        inspect_model,
    )

    fields = {field.key: field for field in configuration_schema(PACKAGE).fields}
    control = fields["LOCAL_LEARNING_SYNTHETIC_RETURN_WEIGHT"]
    assert control.section_path == ("Neuron Cluster", "Local Learning")
    assert {rule.key for rule in control.applicable_when} == {
        "LOCAL_LEARNING_FLAG",
        "LOCAL_LEARNING_SYNTHETIC_FLAG",
    }
    options = dict(
        local_learning_flag=True,
        local_learning_memory_flag=True,
        local_learning_synthetic_flag=True,
        local_learning_readiness_flag=True,
    )
    result = inspect_model(
        PACKAGE,
        InspectionRequest(
            preset="BASELINE",
            experiment_task=TASK.command_name,
            overrides={**CLUSTER, **options},
        ),
    )
    model = PACKAGE.build_model(configuration(**options))
    assert result.parameter_count == sum(p.numel() for p in model.parameters())
