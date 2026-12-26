from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field

TensorShape = tuple[int, ...]

_STACK = r"main_model\.(?:(?:step\.)?(?P<role>block|high|low)_model\.)?"
_LAYER_WEIGHT = re.compile(_STACK + r"layers\.(?P<index>\d+)\.model\.weight_params")
_COMPRESSOR = re.compile(_STACK + r"(?:layers\.\d+\.)?compressor\.")


def checkpoint_config_overrides(
    tensor_shapes: Mapping[str, TensorShape],
) -> dict[str, int]:
    overrides, projection_widths = _read_projection_dimensions(tensor_shapes)
    stack = _read_stack_weights(tensor_shapes)
    _add_hidden_dimension(overrides, projection_widths, stack.matrix_dimensions)
    _add_stack_layer_count(overrides, stack.index_labels)
    return overrides


def _read_projection_dimensions(
    tensor_shapes: Mapping[str, TensorShape],
) -> tuple[dict[str, int], set[int]]:
    overrides: dict[str, int] = {}
    hidden_widths: set[int] = set()
    input_weight = _matrix_shape(tensor_shapes.get("input_model.model.weight_params"))
    if input_weight is not None:
        input_dim, hidden_dim = input_weight
        overrides["input_dim"] = input_dim
        hidden_widths.add(hidden_dim)

    output_weight = _matrix_shape(tensor_shapes.get("output_model.model.weight_params"))
    if output_weight is not None:
        hidden_dim, output_dim = output_weight
        overrides["output_dim"] = output_dim
        hidden_widths.add(hidden_dim)
    return overrides, hidden_widths


@dataclass
class _StackWeights:
    index_labels: set[str] = field(default_factory=set[str])
    matrix_dimensions: set[int] = field(default_factory=set[int])


def _read_stack_weights(tensor_shapes: Mapping[str, TensorShape]) -> _StackWeights:
    stacks = {key: _StackWeights() for key in (None, "block", "high", "low")}
    role_inputs: set[int] = set()
    compressed = any(_COMPRESSOR.match(name) for name in tensor_shapes)
    for name, shape in tensor_shapes.items():
        match = _LAYER_WEIGHT.fullmatch(name)
        if match is None:
            continue
        stack = stacks[match["role"]]
        stack.index_labels.add(match["index"])
        if compressed:
            continue
        matrix = _matrix_shape(shape)
        if matrix is not None:
            stack.matrix_dimensions.update(matrix)
            # H and L can independently choose their internal hidden widths.
            if match["role"] in ("high", "low") and match["index"] == "0":
                role_inputs.add(matrix[0])
    direct, recurrent = stacks[None], stacks["block"]
    high, low = stacks["high"], stacks["low"]
    # A single package-level depth cannot express different H and L stacks.
    # Never union the index sets: a short or gapped role could then look complete.
    common = high.index_labels if high.index_labels == low.index_labels else set()
    return _StackWeights(
        index_labels=direct.index_labels or recurrent.index_labels or common,
        matrix_dimensions=direct.matrix_dimensions
        or recurrent.matrix_dimensions
        or role_inputs,
    )


def _add_hidden_dimension(
    overrides: dict[str, int], projection_widths: set[int], stack_widths: set[int]
) -> None:
    widths = projection_widths | stack_widths
    if len(widths) == 1:
        overrides["hidden_dim"] = widths.pop()


def _add_stack_layer_count(overrides: dict[str, int], index_labels: set[str]) -> None:
    indices = {int(label) for label in index_labels}
    layer_count = len(indices)
    if layer_count and indices == set(range(layer_count)):
        overrides["stack_num_layers"] = layer_count


def _matrix_shape(shape: TensorShape | None) -> tuple[int, int] | None:
    if shape is None or len(shape) != 2:
        return None
    return shape[0], shape[1]


__all__ = ["checkpoint_config_overrides"]
