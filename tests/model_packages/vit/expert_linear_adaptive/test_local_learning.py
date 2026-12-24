from dataclasses import asdict

import pytest
import torch

from emperor.datasets.image.classification import MixedImagePretrainingExtended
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


def test_feedback_is_disabled_unless_selected_and_shares_projections_by_default():
    baseline = configuration()
    assert (
        getattr(baseline.experiment_config.encoder_config, "learning_config", None)
        is None
    )
    candidate = configuration(feedback_option="RECONSTRUCTION")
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
        "feedback_option": "ALL",
        "local_learning_shared_flag": role in ("trunk", "reconstruction"),
        "cluster_nucleus_compression_flag": True,
        "cluster_nucleus_compression_slots": 4,
    }
    config = configuration(feedback_option="RECONSTRUCTION")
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
    config = configuration(
        feedback_option="RECONSTRUCTION", local_learning_fixed_rounds=1
    )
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


def _inspection_estimate(**settings) -> int:
    from model_runtime.inspection.preflight import preflight_inspection_configuration

    return preflight_inspection_configuration(
        PACKAGE,
        PACKAGE.runtime_defaults_spec.parse_overrides({**CLUSTER, **settings}),
        PACKAGE.default_preset,
        effective_configuration=configuration(**settings),
    )


def test_inspection_estimate_counts_each_materialized_role_and_trunk_once_per_site():
    from emperor.linears import LinearLayerConfig

    baseline = _inspection_estimate()
    assert baseline == _inspection_estimate(feedback_option="DISABLED")
    memory = _inspection_estimate(feedback_option="MEMORY")
    assert memory > baseline
    assert memory == _inspection_estimate(feedback_option="RECONSTRUCTION")
    assert memory == _inspection_estimate(feedback_option="SYNTHETIC")

    shared = _inspection_estimate(feedback_option="ALL")
    assert shared - memory == 2 * 2 * (8 * 8 + 8)
    readiness = _inspection_estimate(
        feedback_option="ALL", local_learning_readiness_flag=True
    )
    assert readiness - shared == 2 * (8 + 1)
    independent = _inspection_estimate(
        feedback_option="ALL", local_learning_shared_flag=False
    )
    assert independent > shared

    plain_memory = _inspection_estimate(
        feedback_option="MEMORY",
        local_learning_shared_flag=False,
        local_learning_memory_config=LinearLayerConfig(bias_flag=False),
    )
    assert plain_memory - baseline == 2 * 8 * 8


def test_joint_training_routes_one_masked_pass_through_each_feedback_role():
    torch.manual_seed(911)
    config = configuration(
        feedback_option="ALL",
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
        "feedback_option": "ALL",
        "local_learning_shared_flag": False,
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
            {"feedback_option": "DISABLED", "local_learning_memory_weight": 0.0},
            "feedback_option",
        ),
        (
            {"local_learning_synthetic_return_weight": 0.0},
            "local_learning_synthetic_return_weight",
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
        configuration(**{"feedback_option": "RECONSTRUCTION", **overrides})


def test_standard_classifier_can_select_local_learning():
    parsed = PACKAGE.runtime_defaults_spec.parse_overrides(
        {**CLUSTER, "image_patch_size": 14, "feedback_option": "RECONSTRUCTION"}
    )
    config = PACKAGE.build_configuration(config_overrides=parsed)
    assert config.experiment_config.encoder_config.learning_config is not None


def test_runtime_backbone_carries_the_same_cluster_feedback_options():
    from models.vit.expert_linear_adaptive.config_builder import (
        VitExpertLinearAdaptiveConfigBuilder,
    )
    from models.vit.expert_linear_adaptive.runtime_defaults import runtime_from_flat

    parsed = PACKAGE.runtime_defaults_spec.parse_overrides(
        {**CLUSTER, "feedback_option": "RECONSTRUCTION"}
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
        --feedback-option ALL --local-learning-shared-flag false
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


def _vit016_configuration(**settings):
    options = dict(
        cluster_flag=True,
        cluster_routing_mode="LEARNED",
        cluster_terminal_top_k=2,
        hidden_dim=32,
        image_height=32,
        image_patch_size=5,
        image_patch_stride=3,
        mixed_image_sources="mnist,fashion-mnist,cifar10,cifar100,svhn,image-net32",
        mask_block_size=4,
        mask_ratio=0.5,
        objective="both",
        reconstruction_loss_weight=1.0,
        reconstruction_head_option="ADAPTIVE_LINEAR",
        reconstruction_head_bank_size=32,
        classifier_head_option="ADAPTIVE_LINEAR",
        classifier_head_bank_size=12,
        layer_norm_position="AFTER",
        submodule_stack_layer_norm_position="AFTER",
        stack_dropout_probability=0.1,
        stack_num_layers=2,
        cluster_x_axis_total_neurons=11,
        cluster_y_axis_total_neurons=11,
        cluster_initial_x_axis_total_neurons=3,
        cluster_initial_y_axis_total_neurons=3,
        cluster_initial_z_axis_total_neurons=1,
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
        attn_bias_flag=False,
        attn_chunk_size=3,
        attn_grouping_input_order="SEQUENCE_FIRST",
        attn_grouping_method="SumGroupingConfig",
        attn_grouping_scope="SEQUENCE",
        attn_grouping_sequence_length=30,
        attn_source_memory_chunk_size=5,
        attn_source_memory_flag=True,
        attn_source_memory_grouping_method="SumGroupingConfig",
        attn_source_memory_model_option="ADAPTIVE_LINEAR",
        attn_stack_activation="DISABLED",
        attn_stack_apply_output_postprocessing_flag=False,
        expert_stack_num_layers=1,
        ff_num_layers=1,
        ff_stack_apply_output_postprocessing_flag=False,
        ff_stack_layer_norm_position="DISABLED",
        num_experts=4,
        sampler_switch_loss_weight=0.0,
        soft_moe_num_experts=4,
        soft_moe_slots_per_expert=4,
        bias_option="GeneratorDynamicBiasConfig",
        bias_option_flag=True,
        generator_depth=5,
        adaptive_generator_stack_last_layer_bias_option="DISABLED",
        adaptive_generator_stack_num_layers=5,
        adaptive_generator_stack_residual_connection_option="WeightedResidualConfig",
        weight_option_flag=True,
        weight_option="MatrixWeightsMixtureConfig",
        weight_mixture_num_experts=32,
        weight_mixture_router_generator_stack_independent_flag=True,
        weight_mixture_router_generator_stack_num_layers=5,
        weight_mixture_router_generator_stack_residual_connection_option="WeightedResidualConfig",
        weight_normalization_position_option="DISABLED",
        weight_decay_option="ExponentialDecayConfig",
        weight_decay_rate=0.0001,
        weight_decay_warmup_batches=5_000,
        learning_rate=0.0001,
        recurrent_flag=True,
        recurrent_composition_option="TinyRecursiveModelRecurrentConfig",
        recurrent_compression_slots=12,
        recurrent_answer_update_count=10,
        recurrent_initial_iterations=2,
        recurrent_iteration_increment=1,
        recurrent_forward_calls_before_iteration_increment=20_000,
        recurrent_latent_updates_per_answer_update=2,
        recurrent_stack_halting_flag=True,
        recurrent_min_steps=2,
        recurrent_no_gradient_transition_count=0,
        recurrent_ponder_cost_weight=0.01,
        recurrent_residual_block_size=1,
        recurrent_residual_connection_option="AttentionResidualConfig",
        recurrent_residual_rms_norm_epsilon=1e-6,
        recurrent_smooth_iteration_growth_flag=True,
    )
    return PACKAGE.build_configuration(
        preset=PACKAGE.resolve_preset("baseline"),
        experiment_task=TASK,
        dataset=MixedImagePretrainingExtended,
        config_overrides=PACKAGE.runtime_defaults_spec.parse_overrides(
            options | settings
        ),
    )


def _ordinary_vit016(**settings):
    torch.manual_seed(741)
    config = _vit016_configuration(
        cluster_max_steps=2,
        cluster_halting_flag=True,
        cluster_halting_option="StickBreakingConfig",
        cluster_halting_hidden_state_mode="RAW",
        cluster_halting_min_steps=1,
        cluster_halting_ponder_cost_weight=1.0,
        cluster_halting_threshold=0.999,
        cluster_routing_balance_loss_weight=0.01,
        **settings,
    )
    task = PACKAGE.build_model(config).train()
    cluster = task.network.encoder.transformer
    assert sum(p.numel() for p in task.parameters() if p.requires_grad) == 20_691_105
    assert task.cfg.hidden_dim == 32 and task.cfg.reconstruction_loss_weight == 1.0
    assert len(cluster.cluster) == 9 and cluster.max_steps == 2
    assert cluster.cfg.entry_sampler_config.top_k == 2
    assert cluster.cfg.learning_config is None
    assert cluster.cfg.halting_config is not None
    assert cluster.cfg.routing_balance_loss_weight == 0.01
    assert all(
        site.feedback is site.readiness is None for site in cluster.cluster.values()
    )
    return task


def _vit016_step(task):
    cluster = task.network.encoder.transformer
    outputs = {}

    def capture_heads(_module, _args, result):
        logits, rgb, auxiliary = result
        outputs["logits"] = logits.detach()
        outputs["rgb"] = rgb.detach()
        outputs["auxiliary"] = auxiliary.detach()

    def request_trace(_module, args, kwargs):
        return args, {**kwargs, "return_trace": True}

    def capture_route(_module, _args, result):
        response, trace = result
        outputs["route"] = asdict(trace)
        return response

    torch.manual_seed(735)
    batch = (torch.rand(1, 3, 32, 32), torch.tensor([0]), torch.tensor([5]))
    with (
        task.network.register_forward_hook(capture_heads),
        cluster.register_forward_pre_hook(request_trace, with_kwargs=True),
        cluster.register_forward_hook(capture_route),
    ):
        loss = task.training_step(batch, 0)
    assert loss.isfinite()
    loss.backward()
    assert outputs["logits"].shape == (1, 1_140)
    assert outputs["rgb"].shape == batch[0].shape
    assert outputs["route"]["entry_selected_coordinates"].shape[1] == 2
    return outputs, loss.detach(), torch.get_rng_state()


def _assert_identical_tensors(expected, actual):
    assert tuple(expected) == tuple(actual)
    for name, tensor in expected.items():
        other = actual[name]
        if tensor is None:
            assert other is None, name
        else:
            assert other is not None and tensor.dtype == other.dtype, name
            assert torch.equal(tensor, other), name


@torch.random.fork_rng(devices=[])
def test_vit016_omitted_and_disabled_feedback_keep_identical_training_state():
    omitted = _ordinary_vit016()
    initial_rng = torch.get_rng_state()
    checkpoint = {"state_dict": omitted.state_dict()}
    omitted.on_save_checkpoint(checkpoint)
    disabled = _ordinary_vit016(feedback_option="DISABLED")
    assert torch.equal(torch.get_rng_state(), initial_rng)
    _assert_identical_tensors(checkpoint["state_dict"], disabled.state_dict())
    disabled.on_load_checkpoint(checkpoint)
    disabled.load_state_dict(checkpoint["state_dict"], strict=True)
    torch.testing.assert_close(
        _vit016_step(omitted), _vit016_step(disabled), rtol=0, atol=0
    )
    _assert_identical_tensors(omitted.state_dict(), disabled.state_dict())
    gradients = {name: p.grad for name, p in omitted.named_parameters()}
    assert any(gradient is None for gradient in gradients.values())
    assert any(gradient is not None for gradient in gradients.values())
    assert all(
        gradient.isfinite().all()
        for gradient in gradients.values()
        if gradient is not None
    )
    _assert_identical_tensors(
        gradients, {name: p.grad for name, p in disabled.named_parameters()}
    )


def test_local_vit016_composition_uses_recurrent_compression_and_soft_experts():
    config = _vit016_configuration(
        cluster_max_steps=7,
        feedback_option="ALL",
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


def _small_recurrent_model(*, recurrent_answer_update_count=2, **settings):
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
        recurrent_answer_update_count=recurrent_answer_update_count,
        recurrent_latent_updates_per_answer_update=1,
        recurrent_stack_halting_flag=True,
        feedback_option="ALL",
        local_learning_readiness_flag=True,
        local_learning_readiness_shared_summary_flag=True,
        **settings,
    )
    return PACKAGE.build_model(config).train()


def test_small_recurrent_soft_mixture_runs_both_compression_stages_with_feedback():
    model = _small_recurrent_model()
    batch = (torch.randn(1, 3, 32, 32), torch.tensor([0]), torch.tensor([1]))
    loss = model.training_step(batch, 0)
    assert loss.isfinite()
    loss.backward()
    for site in model.network.encoder.transformer.cluster.values():
        gradients = [p.grad for p in site.feedback.parameters() if p.grad is not None]
        assert gradients and all(grad.isfinite().all() for grad in gradients)


def _gate_templates():
    from emperor.augmentations.adaptive_parameters import (
        AdaptiveLinearLayerConfig,
        AdaptiveParameterAugmentationConfig,
        OuterProductDynamicWeightConfig,
    )
    from emperor.linears import LinearLayerConfig
    from models._projection_model import projection_stack_config

    plain = LinearLayerConfig(bias_flag=False)
    adaptive = AdaptiveLinearLayerConfig(
        bias_flag=False,
        adaptive_augmentation_config=AdaptiveParameterAugmentationConfig(
            weight_config=OuterProductDynamicWeightConfig(
                share_generator_flag=False,
                generator_depth=1,
                model_config=projection_stack_config(plain, num_layers=2, hidden_dim=6),
            )
        ),
    )
    return (
        projection_stack_config(plain, num_layers=1, hidden_dim=8),
        projection_stack_config(adaptive, num_layers=1, hidden_dim=8),
        projection_stack_config(plain, num_layers=5, hidden_dim=8),
    )


def test_serialized_act_gate_disables_only_the_scalar_projection_bias():
    from emperor.augmentations.adaptive_parameters import (
        AdaptiveLinearLayerConfig,
        AdaptiveParameterAugmentationConfig,
        GeneratorDynamicBiasConfig,
        MatrixWeightsMixtureConfig,
    )
    from emperor.halting import AdaptiveComputationTime
    from emperor.layers import (
        ActivationOptions,
        LastLayerBiasOptions,
        WeightedResidualConfig,
    )
    from emperor.linears import LinearLayerConfig
    from models._projection_model import projection_stack_config

    generator = projection_stack_config(
        LinearLayerConfig(bias_flag=True), num_layers=5, hidden_dim=32
    )
    generator.layer_config.activation = ActivationOptions.GELU
    generator.layer_config.residual_config = WeightedResidualConfig(
        coefficient_activation=ActivationOptions.SIGMOID
    )
    projection = AdaptiveLinearLayerConfig(
        bias_flag=True,
        adaptive_augmentation_config=AdaptiveParameterAugmentationConfig(
            weight_config=MatrixWeightsMixtureConfig(num_experts=12),
            bias_config=GeneratorDynamicBiasConfig(),
            model_config=generator,
        ),
    )
    template = projection_stack_config(projection, num_layers=2, hidden_dim=32)
    template.layer_config.activation = ActivationOptions.GELU
    template.last_layer_bias_option = LastLayerBiasOptions.DISABLED
    spec = PACKAGE.runtime_defaults_spec
    serialized = spec.serialize_overrides({"recurrent_halting_model_config": template})
    parsed = spec.parse_overrides(serialized)
    assert spec.serialize_overrides(parsed) == serialized
    settings = dict(
        hidden_dim=32,
        image_patch_size=8,
        stack_num_layers=1,
        recurrent_flag=True,
        recurrent_stack_halting_flag=True,
        recurrent_halting_option="AdaptiveComputationTimeConfig",
        recurrent_halting_threshold=0.999,
        recurrent_halting_hidden_state_mode="RAW",
        recurrent_min_steps=2,
        recurrent_ponder_cost_weight=0.0,
        recurrent_no_gradient_transition_count=0,
        recurrent_initial_iterations=2,
        recurrent_max_steps=4,
        recurrent_iteration_increment=1,
        recurrent_forward_calls_before_iteration_increment=20_000,
        recurrent_smooth_iteration_growth_flag=True,
    )
    torch.manual_seed(211)
    config = PACKAGE.build_configuration(
        experiment_task=TASK, config_overrides=spec.parse_overrides(settings) | parsed
    )
    task = PACKAGE.build_model(config).eval()
    (act,) = (m for m in task.modules() if isinstance(m, AdaptiveComputationTime))
    assert act.ponder_cost_weight == 0.0
    first, final = act.halting_gate_model.layers
    assert first.cfg.activation is ActivationOptions.GELU
    assert final.cfg.activation is ActivationOptions.DISABLED
    bias = first.model.adaptive_behaviour.bias_model
    assert bias is not None and first.model.bias_params is not None
    assert final.model.bias_params is None and final.model.bias_config is None
    assert final.model.adaptive_behaviour.bias_model is None
    assert spec.serialize_overrides(parsed) == serialized

    schedule = task.network.encoder.transformer.recurrent_iteration_schedule
    images = torch.randn(2, 3, 32, 32)
    calls = []
    with final.model.register_forward_hook(
        lambda _, args, out: calls.append(out.size(-1))
    ):
        for progress, expected in [(19_999, 0), (24_999, 1), (44_999, 2)]:
            schedule.forward_call_progress.fill_(progress)
            calls.clear()
            logits, _, _ = task(images)
            assert calls == [1] * expected
            assert schedule.forward_call_progress.item() == progress + 1
    torch.nn.functional.cross_entropy(logits, torch.tensor([1, 2])).backward()
    for layer, width in ((first, 32), (final, 1)):
        bank = layer.model.adaptive_behaviour.weight_model
        assert bank.parameter_bank.shape == (12, 32, width)
        assert len(bank.model) == 5
        assert all(block.model.bias_params is not None for block in bank.model)
        assert bank.model[-1].cfg.residual_config is None
        weights = [
            block.pipeline.residual.connection.raw_weight for block in bank.model[:4]
        ]
        for parameter in [bank.parameter_bank, *weights]:
            assert parameter.grad.isfinite().all() and parameter.grad.abs().sum() > 0
    gradients = [p.grad for p in bias.parameters() if p.grad is not None]
    assert all(grad.isfinite().all() for grad in gradients)
    assert any(grad.abs().sum() > 0 for grad in gradients)


@pytest.mark.parametrize("inner_index,outer_index", [(0, 1), (1, 2), (2, 0), (2, 2)])
def test_act_and_readiness_select_independent_models(inner_index, outer_index):
    from dataclasses import replace

    from emperor.halting import AdaptiveComputationTime
    from tests.model_packages.test_soft_moe_cli import cli_values

    templates = _gate_templates()
    inner, outer = templates[inner_index], templates[outer_index]
    spec = PACKAGE.runtime_defaults_spec
    snapshot = spec.serialize_overrides(
        {
            "recurrent_halting_model_config": inner,
            "local_learning_readiness_model_config": outer,
        }
    )
    parsed = cli_values(
        PACKAGE,
        [
            "--recurrent-halting-model-config",
            snapshot["RECURRENT_HALTING_MODEL_CONFIG"],
            "--local-learning-readiness-model-config",
            snapshot["LOCAL_LEARNING_READINESS_MODEL_CONFIG"],
        ],
    )
    assert spec.serialize_overrides(parsed) == snapshot
    settings = dict(
        recurrent_halting_option="AdaptiveComputationTimeConfig",
        recurrent_halting_threshold=0.999,
        cluster_entry_top_k=2,
        recurrent_min_steps=2,
        recurrent_initial_iterations=3,
        recurrent_answer_update_count=3,
        recurrent_no_gradient_transition_count=0,
        **parsed,
    )
    task = _small_recurrent_model(**settings)
    gates = []
    seen = set()
    for site in task.network.encoder.transformer.cluster.values():
        (act,) = (
            m for m in site.nucleus.modules() if isinstance(m, AdaptiveComputationTime)
        )
        for gate, template in (
            (act.halting_gate_model, inner),
            (site.readiness, outer),
        ):
            assert gate.cfg == replace(template, input_dim=8, output_dim=1)
            assert template.input_dim is None and template.output_dim is None
            ids = {id(p) for p in gate.parameters()}
            assert ids and ids.isdisjoint(seen)
            seen.update(ids)
            gates.append(gate)
    # Keep the synthetic inputs away from saturated ACT and readiness decisions.
    with torch.no_grad():
        for gate in gates:
            for parameter in gate.parameters():
                parameter.mul_(0.1)
    batch = (torch.randn(2, 3, 32, 32), torch.tensor([0, 0]), torch.tensor([1, 2]))
    loss = task.training_step(batch, 0)
    assert loss.isfinite()
    loss.backward()
    for gate in gates:
        assert any(
            p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum() > 0
            for p in gate.parameters()
        )
    restored = _small_recurrent_model(**settings)
    restored.load_state_dict(task.state_dict(), strict=True)
    for parameter, loaded in zip(task.parameters(), restored.parameters(), strict=True):
        torch.testing.assert_close(parameter, loaded)


@pytest.mark.training
def test_custom_gate_ownership_with_immediate_updates():
    from emperor.halting import AdaptiveComputationTime

    _, adaptive, stack = _gate_templates()
    task = _small_recurrent_model(
        update_option="PER_VISIT",
        cluster_initial_x_axis_total_neurons=1,
        recurrent_halting_option="AdaptiveComputationTimeConfig",
        recurrent_halting_threshold=0.999,
        recurrent_halting_model_config=adaptive,
        local_learning_readiness_model_config=stack,
        recurrent_min_steps=2,
        recurrent_initial_iterations=3,
        recurrent_answer_update_count=3,
        recurrent_no_gradient_transition_count=0,
    )
    (site,) = task.network.encoder.transformer.cluster.values()
    (act,) = (
        m for m in site.nucleus.modules() if isinstance(m, AdaptiveComputationTime)
    )
    inner = list(act.halting_gate_model.parameters())
    outer = list(site.readiness.parameters())
    optimizer = task.configure_optimizers()
    global_ids = {id(p) for group in optimizer.param_groups for p in group["params"]}
    assert all(id(p) not in global_ids for p in inner)
    assert all(id(p) in global_ids for p in outer)
    initial = {id(p): p.detach().clone() for p in inner + outer}
    batch = (torch.randn(2, 3, 32, 32), torch.tensor([0, 0]), torch.tensor([1, 2]))
    loss = task.training_step(batch, 0)
    assert any(not torch.equal(p, initial[id(p)]) for p in inner)
    assert all(torch.equal(p, initial[id(p)]) for p in outer)
    loss.backward()
    task.on_after_backward()
    optimizer.step()
    assert any(not torch.equal(p, initial[id(p)]) for p in outer)


def test_custom_gates_reject_inactive_and_conflicting_settings():
    from dataclasses import replace

    from model_runtime.packages import RuntimeDefaultsError

    plain, adaptive, stack = _gate_templates()
    with pytest.raises(ValueError, match="requires recurrent ACT"):
        configuration(recurrent_halting_model_config=plain)
    with pytest.raises(ValueError, match="readiness_flag"):
        configuration(
            feedback_option="ALL", local_learning_readiness_model_config=plain
        )
    settings = dict(
        recurrent_flag=True,
        recurrent_stack_halting_flag=True,
        recurrent_halting_option="AdaptiveComputationTimeConfig",
        recurrent_halting_threshold=0.999,
        feedback_option="ALL",
        local_learning_readiness_flag=True,
    )
    with pytest.raises(ValueError, match="independent halting stack"):
        configuration(
            **settings,
            recurrent_halting_stack_independent_flag=True,
            recurrent_halting_model_config=plain,
        )
    for key in (
        "recurrent_halting_model_config",
        "local_learning_readiness_model_config",
    ):
        with pytest.raises(ValueError, match="output_dim"):
            configuration(**settings, **{key: replace(stack, output_dim=2)})
        with pytest.raises(ValueError, match="input_dim"):
            configuration(**settings, **{key: replace(plain, input_dim=11)})
        for template in (plain, adaptive):
            with pytest.raises(RuntimeDefaultsError, match="LayerStackConfig"):
                configuration(
                    **settings, **{key: template.layer_config.layer_model_config}
                )


def test_readiness_checkpoint_identity_includes_custom_model():
    plain, _, stack = _gate_templates()
    settings = dict(feedback_option="ALL", local_learning_readiness_flag=True)

    def identity(template):
        return configuration(
            **settings, local_learning_readiness_model_config=template
        ).experiment_config.encoder_config.learning_identity()

    assert len({identity(None), identity(plain), identity(stack)}) == 3
    assert (
        identity(None)
        == configuration(
            **settings
        ).experiment_config.encoder_config.learning_identity()
    )


@pytest.mark.parametrize(
    "key", ["recurrent_halting_model_config", "local_learning_readiness_model_config"]
)
def test_inspection_bounds_custom_gates_before_allocating_parameters(key):
    from dataclasses import replace

    from model_runtime.inspection.errors import InspectionError

    plain, adaptive, stack = _gate_templates()
    settings = dict(
        recurrent_flag=True,
        recurrent_stack_halting_flag=True,
        recurrent_halting_option="AdaptiveComputationTimeConfig",
        recurrent_halting_threshold=0.999,
        feedback_option="ALL",
        local_learning_readiness_flag=True,
    )
    minimum = _inspection_estimate(**settings, **{key: plain})
    for template in (adaptive, stack):
        assert _inspection_estimate(**settings, **{key: template}) > minimum
    with pytest.raises(InspectionError, match="num_layers"):
        _inspection_estimate(**settings, **{key: replace(stack, num_layers=10**8)})


@pytest.mark.parametrize("objective", ["classification", "reconstruction"])
def test_local_configuration_rejects_single_objective_before_model_build(objective):
    with pytest.raises(ValueError, match="joint"):
        configuration(feedback_option="RECONSTRUCTION", objective=objective)


def test_inspection_exposes_role_controls_and_counts_each_shared_trunk_once():
    from model_runtime.inspection import (
        InspectionRequest,
        configuration_schema,
        inspect_model,
    )

    fields = {field.key: field for field in configuration_schema(PACKAGE).fields}
    control = fields["LOCAL_LEARNING_SYNTHETIC_RETURN_WEIGHT"]
    assert control.section_path == ("Neuron Cluster", "Local Learning")
    (condition,) = control.applicable_when
    assert condition.key == "FEEDBACK_OPTION"
    assert condition.values == ("SYNTHETIC", "ALL")
    options = dict(
        feedback_option="ALL",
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


@pytest.mark.training
def test_per_visit_compressed_recurrence_steps_private_ponder_and_exits(monkeypatch):
    from integration.test_neuron_local_learning import force_terminal

    task = _small_recurrent_model(
        update_option="PER_VISIT",
        local_learning_readiness_min_rounds=2,
        cluster_initial_x_axis_total_neurons=1,
        cluster_max_steps=1,
        recurrent_ponder_cost_weight=0.1,
        recurrent_min_steps=1,
    )
    (site,) = task.network.encoder.transformer.cluster.values()
    force_terminal(monkeypatch, site, (1, 1, 1))
    optimizer = task.configure_optimizers()
    before = {name: p.detach().clone() for name, p in site.named_parameters()}
    inputs = (torch.randn(2, 3, 32, 32), torch.tensor([0, 0]), torch.tensor([1, 2]))
    loss = task.training_step(inputs, 0)
    assert loss.isfinite()
    assert site.updates.local_steps == site.updates.visits == 2
    assert task.local_feedback_metrics["private_loss"] > 0
    assert all(
        not value.requires_grad for value in task.local_feedback_metrics.values()
    )
    changed = {
        name for name, p in site.named_parameters() if not torch.equal(before[name], p)
    }
    for role in ("sequence_compressor.", "nucleus.", "feedback."):
        assert any(name.startswith(role) for name in changed)
    assert any("halt" in name for name in changed)
    assert all(
        name.startswith(("sequence_compressor.", "nucleus.", "feedback."))
        for name in changed
    )
    loss.backward()
    assert all(p.grad is None for p in site.feedback.parameters())
    assert any(p.grad is not None for p in site.sequence_compressor.parameters())
    task.on_after_backward()
    assert site.updates.supervised_steps == 1
    optimizer.step()
