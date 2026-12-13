"""Batch isolation for adaptive projections over spatial patch rows."""

from dataclasses import replace

import pytest
import torch

from emperor._validation import RecurrentSlotLayout
from emperor.augmentations.adaptive_parameters import (
    AdaptiveLinearLayerConfig,
    AdaptiveParameterAugmentationConfig,
    AdditiveDynamicBiasConfig,
    GroupingConfig,
    SumGroupingConfig,
)
from emperor.augmentations.adaptive_parameters import (
    AdaptiveParameterGroupingScopeOptions as Scope,
)
from emperor.augmentations.adaptive_parameters import (
    AdaptiveParameterInputOrderOptions as Order,
)
from emperor.datasets.image.classification import Mnist
from emperor.experts import MixtureOfExpertsLayerState, SparseTopKMixtureOfExpertsConfig
from emperor.layers import ActivationOptions, LayerStackConfig, LayerState
from emperor.patch import LinearPatchEmbeddingConfig, PatchEmbeddingLinear
from models.catalog import model_package
from models.mlp_mixer.linear.experiment_config import ExperimentConfig as MixerConfig
from models.vit.linear.experiment_config import ExperimentConfig as ViTConfig
from tests.support.adaptive_grouping import linear_stack_config
from tests.support.attention import make_mixture_of_experts_model_config

ADAPTIVE_PATH = "embedding_stack_config.layer_config.layer_model_config.adaptive_augmentation_config"


def _sequence_group(
    length: int = 4, order: Order = Order.BATCH_FIRST
) -> SumGroupingConfig:
    return SumGroupingConfig(
        scope=Scope.SEQUENCE, group_count=1, sequence_length=length, input_order=order
    )


def _projection(
    grouping: GroupingConfig, input_dim: int = 2, output_dim: int = 2
) -> LayerStackConfig:
    stack = linear_stack_config(input_dim, output_dim)
    adaptive = AdaptiveLinearLayerConfig(
        input_dim=input_dim,
        output_dim=output_dim,
        bias_flag=True,
        adaptive_augmentation_config=AdaptiveParameterAugmentationConfig(
            grouping_config=grouping,
            bias_config=AdditiveDynamicBiasConfig(
                gate_activation=ActivationOptions.DISABLED,
                decay_config=None,
                model_config=linear_stack_config(input_dim, output_dim),
            ),
        ),
    )
    assert stack.layer_config is not None
    return replace(
        stack, layer_config=replace(stack.layer_config, layer_model_config=adaptive)
    )


def _patch(grouping: GroupingConfig, prefix: bool = True) -> LinearPatchEmbeddingConfig:
    return LinearPatchEmbeddingConfig(
        embedding_dim=2,
        num_input_channels=2,
        patch_size=1,
        stride=1,
        padding=0,
        dropout_probability=0.0,
        class_token_flag=prefix,
        embedding_stack_config=_projection(grouping),
    )


def _assert_isolated(model: torch.nn.Module, images: torch.Tensor) -> None:
    altered = images.detach().clone()
    altered[1] += 10
    before = model(images)[0]
    after = model(altered)[0]
    torch.testing.assert_close(after, before, rtol=0, atol=0)
    gradient = torch.autograd.grad(before.square().sum(), images)[0]
    assert gradient.isfinite().all() and gradient[0].abs().sum() > 0
    assert torch.count_nonzero(gradient[1]) == 0


@pytest.mark.parametrize("prefix", [True, False])
@pytest.mark.parametrize("chunked", [True, False])
def test_grouping_is_per_image_before_adding_the_class_token(
    prefix: bool, chunked: bool
) -> None:
    torch.default_generator.manual_seed(55)
    grouping = _sequence_group()
    if chunked:
        grouping = replace(grouping, group_count=None, chunk_size=3)
    model = _patch(grouping, prefix).build().eval()
    images = torch.arange(16.0).reshape(2, 2, 2, 2).requires_grad_()
    _assert_isolated(model, images)
    if chunked:
        assert model(images[:0]).shape == (0, 4 + int(prefix), 2)
    else:
        with pytest.raises(ValueError, match="nonempty input rows"):
            model(images[:0])


@pytest.mark.parametrize(
    "grouping, message",
    [
        (
            _sequence_group(order=Order.SEQUENCE_FIRST),
            "BATCH_FIRST",
        ),
        (SumGroupingConfig(scope=Scope.ROWS, group_count=1), "SEQUENCE"),
    ],
)
def test_incompatible_grouping_is_rejected_before_parameter_initialization(
    grouping: GroupingConfig, message: str
) -> None:
    config = _patch(grouping)
    state = torch.get_rng_state()
    with pytest.raises(ValueError, match=message) as error:
        config.build()
    assert str(error.value).startswith(f"{ADAPTIVE_PATH} ")
    assert torch.equal(torch.get_rng_state(), state)


@pytest.mark.parametrize("length", [8, 2, 5])
@pytest.mark.parametrize("prefix", [True, False])
def test_wrong_sequence_length_never_reaches_the_projection(
    length: int, prefix: bool
) -> None:
    config = _patch(_sequence_group(length), prefix)
    patch = config.build().eval()
    assert isinstance(patch, PatchEmbeddingLinear)
    calls: list[torch.Size] = []

    def record_rows(_module: torch.nn.Module, args: tuple[LayerState, ...]) -> None:
        calls.append(args[0].hidden.shape)

    with patch.embedding_model.register_forward_pre_hook(record_rows):
        for batch in (2, 0):
            with pytest.raises(
                ValueError, match=f"sequence_length={length}.*4"
            ) as error:
                patch(torch.ones(batch, 2, 2, 2))
            assert str(error.value).startswith(f"{ADAPTIVE_PATH} ")
        assert not calls
        patch(torch.ones(2, 2, 1, length))
    assert calls == [(2 * length, 2)]


def test_grouping_matches_built_projection_after_template_and_image_changes() -> None:
    grouping = _sequence_group()
    config = _patch(grouping)
    patch = config.build().eval()
    grouping.sequence_length = 2
    images = torch.ones(2, 2, 2, 2)
    reference = patch(images)
    with pytest.raises(ValueError, match="sequence_length=4.*2"):
        patch(images[:, :, :1])
    torch.testing.assert_close(patch(images), reference)


def test_bound_grouping_checks_the_active_recurrent_length_each_call() -> None:
    grouping = _sequence_group().for_recurrent_slots()
    patch = _patch(grouping).build().eval()
    images = torch.ones(2, 2, 2, 2)
    with RecurrentSlotLayout.bind(8):
        with pytest.raises(ValueError, match="sequence_length=8.*4"):
            patch(images)
    assert patch(images).shape == (2, 5, 2)


def test_expert_local_rows_keep_their_own_grouping_contract() -> None:
    config = _patch(_sequence_group())
    experts = make_mixture_of_experts_model_config(
        2, 2, num_experts=2, top_k=1, num_layers=1
    )
    assert experts.stack_config is not None
    assert experts.stack_config.layer_config is not None
    expert = experts.stack_config.layer_config.layer_model_config
    assert isinstance(expert, SparseTopKMixtureOfExpertsConfig)
    expert.expert_model_config = _projection(
        SumGroupingConfig(scope=Scope.ROWS, chunk_size=2)
    )
    config.embedding_stack_config = experts.stack_config
    patch = config.build().eval()

    assert isinstance(patch, PatchEmbeddingLinear)

    def route_rows(
        _stack: torch.nn.Module, args: tuple[LayerState, ...]
    ) -> MixtureOfExpertsLayerState:
        return MixtureOfExpertsLayerState(hidden=args[0].hidden)

    with patch.embedding_model.register_forward_pre_hook(route_rows):
        assert patch(torch.ones(2, 2, 2, 2)).shape == (2, 5, 2)


def _classifier(name: str, sequence_length: int) -> torch.nn.Module:
    torch.default_generator.manual_seed(8391)
    package = model_package(name)
    assert package is not None
    config = package.build_configuration(
        dataset=Mnist,
        config_overrides={
            "hidden_dim": 8,
            "stack_num_layers": 1,
            "image_patch_size": 7,
        },
    )
    stages = config.experiment_config
    assert isinstance(stages, (ViTConfig, MixerConfig))
    assert isinstance(stages.patch_config, LinearPatchEmbeddingConfig)
    grouping = _sequence_group(sequence_length)
    patch = replace(
        stages.patch_config, embedding_stack_config=_projection(grouping, 49, 8)
    )
    updated = replace(config, experiment_config=replace(stages, patch_config=patch))
    return package.build_model(updated).cpu().eval()


@pytest.mark.parametrize("name", ["vit/linear", "mlp_mixer/linear"])
def test_classifier_rejects_projection_grouped_across_two_images(name: str) -> None:
    with pytest.raises(ValueError, match="sequence_length=32.*16"):
        model = _classifier(name, sequence_length=32)
        model(torch.ones(2, 1, 28, 28))


@pytest.mark.parametrize("name", ["vit/linear", "mlp_mixer/linear"])
def test_classifier_logits_are_independent_with_grouped_patch_bias(name: str) -> None:
    model = _classifier(name, sequence_length=16)
    images = torch.linspace(-1, 1, 2 * 28 * 28).reshape(2, 1, 28, 28).requires_grad_()
    _assert_isolated(model, images)
