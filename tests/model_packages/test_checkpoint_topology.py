"""Compare current checkpoint names, dimensions and dtypes with their declared layout."""

import json
from pathlib import Path

import pytest

from models.catalog import discover_model_packages

_LAYOUT = json.loads(
    (Path(__file__).parent / "fixtures" / "checkpoint_layout.json").read_text()
)


def _expected_tensors(package):
    pending = [("", _LAYOUT["packages"][package])]
    tensors = {}
    while pending:
        prefix, module = pending.pop()
        for name, value in _LAYOUT["modules"][module].items():
            path = prefix + name
            if isinstance(value, str):
                pending.append((path + ".", value))
            else:
                tensors[path] = value
    return tensors


def test_checkpoint_layout_covers_the_catalog():
    assert set(_LAYOUT["packages"]) == {
        package.catalog_key for package in discover_model_packages()
    }


@pytest.mark.parametrize(
    "package", discover_model_packages(), ids=lambda p: p.catalog_key
)
def test_current_default_checkpoint_names_shapes_and_dtypes(package):
    model = package.build_model(package.build_configuration())
    actual = {
        name: [str(tensor.dtype).removeprefix("torch."), *tensor.shape]
        for name, tensor in model.state_dict().items()
    }
    # Mapping equality shows the exact added, missing or reshaped tensor on failure.
    assert actual == _expected_tensors(package.catalog_key)
    tensor_owners = {name.rpartition(".")[0] for name in actual}
    registered_modules = dict(model.named_modules(remove_duplicate=False))
    assert tensor_owners <= registered_modules.keys()


def test_recurrent_self_switch_preserves_legacy_identity_and_strict_loading():
    from hashlib import sha256

    import torch

    from model_runtime.packages.configuration import serialize_config_value
    from models.catalog import model_package
    from tests.model_packages.test_attention_source_memory import configuration

    name = "gpt/linear"
    package = model_package(name)

    def build(**options):
        config = configuration(
            name,
            attn_source_memory_flag=False,
            recurrent_flag=True,
            recurrent_max_steps=2,
            **options,
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1973)
            return config.experiment_config.decoder_config, package.build_model(config)

    def fingerprint(model):
        (identity,) = (
            m["emperor_recurrent_v1"]
            for m in model.state_dict()._metadata.values()
            if "emperor_recurrent_v1" in m
        )
        return identity

    legacy, original = build()
    explicit, enabled = build(attn_enabled_flag=True)
    assert legacy == explicit
    # Captured with this same small fixture at 1ce74239 before introducing the flag.
    encoded = serialize_config_value(legacy)
    assert (
        sha256(encoded.encode()).hexdigest()
        == "fa45ead52e980ff4b86ecda7477b2ceb6b569136a7689e17b7e9606e5d4ddec8"
    )
    assert (
        fingerprint(original)
        == fingerprint(enabled)
        == "064e10d4d0978d4ea1028eee0caf5ebe70e666aa635e8acc42d8750e7c9e4f0e"
    )
    torch.testing.assert_close(
        original.state_dict(), enabled.state_dict(), rtol=0, atol=0
    )
    enabled.load_state_dict(original.state_dict(), strict=True)
    disabled, off = build(attn_enabled_flag=False)
    assert fingerprint(off) != fingerprint(original)
    template = disabled.block_config
    raw = serialize_config_value(template)
    assert (
        package.runtime_defaults_spec.parse_value("RECURRENT_HIGH_BLOCK_CONFIG", raw)
        == template
    )
    _, restored = build(attn_enabled_flag=False)
    restored.load_state_dict(off.state_dict(), strict=True)
    with pytest.raises(RuntimeError, match="self_attention_layer"):
        restored.load_state_dict(enabled.state_dict(), strict=True)
