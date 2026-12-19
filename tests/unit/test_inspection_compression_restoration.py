"""Inspection distinguishes compression from the selected restoration behavior."""

import pytest

from model_runtime.inspection import InspectionRequest, inspect_model
from models.catalog import model_package


@pytest.mark.parametrize("method", ["SOFT_SLOT", "TOKEN_MIXER"])
def test_compression_graph_reports_the_default_restoration(method):
    result = inspect_model(
        model_package("vit/linear"),
        InspectionRequest(
            preset="baseline",
            overrides={
                "stack_compression_slots": 2,
                "stack_compression_option": method,
            },
        ),
    )
    nodes = {node.path: node for node in result.nodes}
    details = nodes["transformer.compressor"].details
    assert details["compression_method"] == method
    assert details["restoration_option"] == "DECOMPRESS"
    assert "generated_positions" not in details
    assert "transformer.compressor.generator_model" not in nodes


@pytest.mark.parametrize("method", ["SOFT_SLOT", "TOKEN_MIXER"])
@pytest.mark.parametrize("slots", [2, 5])
def test_append_graph_reports_the_effective_generator_and_gate(method, slots):
    result = inspect_model(
        model_package("vit/linear"),
        InspectionRequest(
            preset="baseline",
            overrides={
                "image_patch_size": 14,
                "stack_compression_slots": slots,
                "stack_compression_option": method,
                "stack_compression_restoration_option": "PRESERVE_AND_APPEND",
                "stack_compression_generator_gate_flag": True,
            },
        ),
    )
    nodes = {node.path: node for node in result.nodes}
    owner = nodes["transformer.compressor"]
    assert owner.details["compression_method"] == method
    assert owner.details["restoration_option"] == "PRESERVE_AND_APPEND"
    assert owner.details["preserved_positions"] == slots
    assert owner.details["generated_positions"] == 5 - slots
    assert owner.details["generator_gate"] is (slots < 5)
    assert "transformer.compressor.decompression_model" not in nodes
    if slots == 5:
        assert "transformer.compressor.generator_model" not in nodes
    else:
        generator = nodes["transformer.compressor.generator_model"]
        assert generator.details["input_dim"] == slots
        assert generator.details["output_dim"] == 5 - slots
