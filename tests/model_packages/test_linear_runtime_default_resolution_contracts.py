from importlib import import_module
from unittest.mock import patch

import pytest

_RUNTIME_CASES = (
    (
        "models.linears.linear.runtime_defaults",
        "models.linears.linear.config",
    ),
    (
        "models.linears.linear_adaptive.runtime_defaults",
        "models.linears.linear_adaptive.config",
    ),
)


@pytest.mark.parametrize(("runtime_module_name", "config_module_name"), _RUNTIME_CASES)
def test_runtime_defaults_remain_frozen_after_config_mutation(
    runtime_module_name: str,
    config_module_name: str,
) -> None:
    runtime_module = import_module(runtime_module_name)
    config_module = import_module(config_module_name)
    frozen_batch_size = runtime_module.DEFAULT_RUNTIME.batch_size

    with patch.object(config_module, "BATCH_SIZE", frozen_batch_size + 100):
        resolved = runtime_module.runtime_from_flat({})

    assert resolved.batch_size == frozen_batch_size


@pytest.mark.parametrize(
    ("runtime_module_name", "error_type", "message"),
    (
        (
            "models.linears.linear.runtime_defaults",
            ValueError,
            "models.linears.linear: 'batch_size' must be positive; got 0",
        ),
        (
            "models.linears.linear_adaptive.runtime_defaults",
            TypeError,
            "models.linears.linear_adaptive: runtime key 'stack_bias_flag' "
            "has type int; expected bool",
        ),
    ),
)
def test_runtime_default_validation_keeps_first_error_precedence(
    runtime_module_name: str,
    error_type: type[Exception],
    message: str,
) -> None:
    runtime_from_flat = import_module(runtime_module_name).runtime_from_flat

    with pytest.raises(error_type) as raised:
        runtime_from_flat({"batch_size": 0, "stack_bias_flag": 1})

    assert str(raised.value) == message


@pytest.mark.parametrize(
    "module_name",
    ("models.experts.linear_adaptive",),
)
def test_adaptive_expert_runtime_checks_structured_and_flat_fields(module_name):
    defaults = import_module(f"{module_name}.runtime_defaults")
    stack_options = defaults.DEFAULT_RUNTIME.stack_options
    provided = {"stack_options": stack_options, "batch_size": 3}
    runtime = defaults.runtime_from_flat(provided)
    assert runtime.stack_options == stack_options
    assert runtime.batch_size == 3
    assert provided == {"stack_options": stack_options, "batch_size": 3}

    with pytest.raises(
        TypeError, match="runtime key 'stack_options'.*ExpertsStackOptions"
    ):
        defaults.runtime_from_flat({"stack_options": object()})
    with pytest.raises(TypeError, match="runtime key 'batch_size'.*int"):
        defaults.runtime_from_flat({"stack_options": stack_options, "batch_size": "3"})
    with pytest.raises(TypeError, match="unknown runtime option.*'unrecognized_stack'"):
        defaults.runtime_from_flat({"unrecognized_stack": object()})
