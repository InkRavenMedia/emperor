"""Spatial geometry is independent of projection type and class-token layout."""

from collections.abc import Callable
from dataclasses import fields, replace

import pytest
import torch
import torch.nn.functional as F

from emperor.layers import LayerStackConfig, MirroredLayerStackConfig
from emperor.patch import PatchConfig, PatchEmbeddingConv, PatchEmbeddingLinear
from emperor.patch._geometry import PatchGeometry
from tests.unit.test_patch_behavior import conv_config, conv_stack_config, linear_config


@pytest.mark.parametrize(
    ("height", "width", "kernel", "stride", "padding", "uncovered"),
    [
        (28, 28, 7, 7, 0, 0),
        (28, 28, 4, 3, 0, 0),
        (28, 28, 5, 3, 0, 108),
        (28, 28, 4, 6, 0, 384),
        (32, 32, 5, 3, 0, 0),
        (32, 32, 4, 3, 0, 63),
        (28, 32, 4, 3, 0, 28),
        (32, 28, 4, 3, 0, 28),
        (9, 7, 3, 2, 1, 0),
        (2, 3, 4, 6, 1, 0),
        (3, 5, 2, 3, 3, 7),
    ],
)
def test_coverage_matches_independent_pixel_counts(
    height: int, width: int, kernel: int, stride: int, padding: int, uncovered: int
) -> None:
    geometry = linear_config(
        patch_size=kernel, stride=stride, padding=padding
    ).geometry()
    image = torch.ones(1, 1, height, width)
    columns = F.unfold(image, kernel, stride=stride, padding=padding)
    coverage = F.fold(columns, (height, width), kernel, stride=stride, padding=padding)
    assert (coverage == 0).sum().item() == uncovered
    assert geometry.patch_count(height, width) == columns.shape[-1]
    assert geometry.sequence_length(height, width) == columns.shape[-1] + 1
    if uncovered:
        with pytest.raises(ValueError, match=rf"{uncovered} pixels uncovered"):
            geometry.validate_coverage(height, width)
    else:
        geometry.validate_coverage(height, width)


@pytest.mark.parametrize("mirrored", [False, True])
@pytest.mark.parametrize("padding", [0, 1])
def test_effective_geometry_matches_real_multilayer_feature_maps(
    mirrored: bool, padding: int
) -> None:
    kernel = 2 if not padding else 3
    field = 4 if not padding else 7
    stack = conv_stack_config(
        kernel_size=kernel, stride=2, padding=padding, num_layers=1 if mirrored else 2
    )
    if mirrored:
        stack = MirroredLayerStackConfig(
            **{
                field.name: getattr(stack, field.name)
                for field in fields(stack)
                if field.init
            }
        )
    config = conv_config(
        patch_size=field, conv_stack_config=stack, class_token_flag=False
    )
    geometry = config.geometry()
    assert (geometry.patch_size, geometry.stride, geometry.padding) == (
        field,
        4,
        3 * padding,
    )
    assert geometry.grid(28, 32) == (7, 8)
    geometry.validate_coverage(28, 32)
    assert geometry.sequence_length(28, 32) == 56
    assert config.build()(torch.ones(2, 1, 28, 32)).shape == (2, 56, 2)


@pytest.mark.parametrize("make_config", [linear_config, conv_config])
@pytest.mark.parametrize(
    "shape", [(2, 1, 0, 4), (0, 1, 4, 0), (1, 1, 1, 4), (2, 1, 4, 1)]
)
def test_invalid_spatial_extents_fail_before_dispatch(
    make_config: Callable[[], PatchConfig], shape: tuple[int, int, int, int]
) -> None:
    model = make_config().build()
    assert isinstance(model, (PatchEmbeddingLinear, PatchEmbeddingConv))

    def reject_dispatch(*_args: object) -> None:
        pytest.fail("invalid image reached the child")

    with (
        model.patch_model.register_forward_pre_hook(reject_dispatch),
        pytest.raises(ValueError, match="height|width|spatial"),
    ):
        model(torch.empty(shape))


def test_unprojected_template_has_no_image_grid() -> None:
    with pytest.raises(NotImplementedError):
        PatchConfig().geometry()


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("patch_size", 0, ValueError),
        ("patch_size", None, ValueError),
        ("stride", False, ValueError),
        ("stride", -1, ValueError),
        ("padding", -1, ValueError),
        ("padding", True, ValueError),
        ("class_token_flag", 1, TypeError),
    ],
)
def test_geometry_rejects_invalid_values_before_model_construction(
    field: str, value: object, error: type[Exception]
) -> None:
    with pytest.raises(error, match=field):
        linear_config(**{field: value}).geometry()


@pytest.mark.parametrize(
    "stack", [None, LayerStackConfig(), conv_stack_config(num_layers=0)]
)
def test_geometry_requires_complete_convolution_settings(
    stack: LayerStackConfig | None,
) -> None:
    with pytest.raises(ValueError, match="conv_stack_config"):
        conv_config(conv_stack_config=stack).geometry()


def test_geometry_rejects_malformed_convolution_layer_with_its_field_path() -> None:
    stack = replace(conv_stack_config(), layer_config={})
    with pytest.raises(
        TypeError, match=r"conv_stack_config\.layer_config.*LayerConfig"
    ):
        conv_config(conv_stack_config=stack).geometry()


@pytest.mark.parametrize("prefix", [True, False])
def test_single_layer_sizing_agrees_with_both_projection_configs(prefix: bool) -> None:
    geometry = PatchConfig.window_geometry(2, 2, class_token_flag=prefix)
    assert geometry == linear_config(class_token_flag=prefix).geometry()
    assert (
        geometry
        == conv_config(
            class_token_flag=prefix, conv_stack_config=conv_stack_config(stride=2)
        ).geometry()
    )
    assert geometry.patch_count(8, 6) == 12
    assert geometry.sequence_length(8, 6) == 12 + int(prefix)


def test_geometry_dispatches_before_computing_grid_or_coverage() -> None:
    class RejectingValidator(PatchGeometry.VALIDATOR):
        @staticmethod
        def validate_spatial_extent(minimum_extent, height, width):
            raise RuntimeError("rejected grid")

    class RejectingGeometry(PatchGeometry):
        VALIDATOR = RejectingValidator

    geometry = RejectingGeometry.from_windows(3, 2, 0, False)
    with pytest.raises(RuntimeError, match="rejected grid"):
        geometry.validate_coverage(9, 11)
    assert PatchGeometry.from_windows(3, 2, 0, False).validate_coverage(9, 11) is None
