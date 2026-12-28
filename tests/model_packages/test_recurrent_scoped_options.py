"""CLI templates must survive projection sizing in a translation package."""

import pytest
import torch

from emperor.layers import MultiRateRecurrentConfig
from model_runtime.packages.configuration import serialize_config_value
from models.catalog import model_package
from tests.model_packages.test_recurrent_role_overrides import stack
from tests.model_packages.test_recurrent_variants import (
    cli_values,
    experiment_configuration,
    inputs_for,
)


@pytest.mark.parametrize(
    ("scope", "expected_owners"),
    [
        ("attn", 12),
        ("encoder-attn", 4),
        ("decoder-self-attn", 4),
        ("decoder-cross-attn", 4),
        ("ff", 2),
        ("encoder-ff", 1),
        ("decoder-ff", 1),
    ],
)
def test_scoped_multirate_settings_reach_the_running_processor(scope, expected_owners):
    torch.manual_seed(389)
    package = model_package("transformer/linear")
    template = MultiRateRecurrentConfig(
        minimum_rate=0.25,
        slow_readout_threshold=0.6,
        jitter_factor=1.23,
        rms_epsilon=0.002,
        initialization_standard_deviation=0.0,
        block_config=stack(),
    )
    prefix = f"--{scope}-recurrent-"
    options = cli_values(
        package,
        [
            prefix + "flag",
            "true",
            prefix + "composition-option",
            type(template).__name__,
            prefix + "max-steps",
            "2",
            prefix + "variant-config",
            serialize_config_value(template),
        ],
        preset=package.preset_name(package.default_preset),
    )
    key = scope.replace("-", "_") + "_recurrent_variant_config"
    assert options[key] == template
    config = experiment_configuration(package, "transformer", options)
    model = package.build_model(config).eval()
    owners = [m for m in model.modules() if type(m) is template.registry_owner()]
    assert len(owners) == expected_owners
    for owner in owners:
        assert owner.cfg.minimum_rate == 0.25
        assert owner.cfg.slow_readout_threshold == 0.6
        assert owner.cfg.jitter_factor == 1.23
        assert owner.cfg.rms_epsilon == 0.002
        assert owner.cfg.initialization_standard_deviation == 0.0
        assert owner.cfg.block_config.apply_output_postprocessing_flag is False
        assert owner.cfg.block_config.layer_config.dropout_probability == 0.0
        assert owner.cfg.max_steps == 2
        assert torch.count_nonzero(owner.step.initial_state) == 0
    tokens = inputs_for(package.catalog_key)
    logits, auxiliary = model(tokens, tokens)
    assert torch.isfinite(logits).all()
    (logits.square().mean() + auxiliary).backward()
    for owner in owners:
        assert any(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in owner.block_model.parameters()
        )
