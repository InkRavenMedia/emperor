import pytest
import torch

from emperor.augmentations.adaptive_parameters import (
    MatrixBiasMixture,
    MatrixBiasMixtureConfig,
)
from models.catalog import model_package


@pytest.mark.parametrize(
    "name",
    (
        "linears/linear_adaptive",
        "experts/linear_adaptive",
    ),
)
@pytest.mark.parametrize("boundary", ("input", "output"))
@pytest.mark.parametrize("clustered", (False, True))
def test_dense_adaptive_boundary_contributes_gradients_without_auxiliary_loss(
    name, boundary, clustered
):
    torch.manual_seed(45)
    package = model_package(name)
    values = {
        "input_dim": 4,
        "hidden_dim": 4,
        "output_dim": 2,
        "stack_num_layers": 1,
        f"{boundary}_layer_bias_option": MatrixBiasMixtureConfig,
        f"{boundary}_layer_bias_mixture_num_experts": 3,
    }
    if clustered:
        for axis in ("x", "y", "z"):
            values[f"cluster_{axis}_axis_total_neurons"] = 1
            values[f"cluster_initial_{axis}_axis_total_neurons"] = 1
        values.update(
            cluster_flag=True,
            cluster_beam_width=1,
            cluster_max_steps=2,
            cluster_growth_threshold=None,
            cluster_pruning_threshold=None,
            cluster_terminal_sampler_num_topk_samples=0,
            cluster_terminal_sampler_noisy_topk_flag=False,
        )
    configuration = package.build_configuration(config_overrides=values)
    model = package.build_model(configuration).eval()
    boundary_model = getattr(model, boundary + "_model")
    calls = []

    def capture(_module, _args, output):
        calls.append(output[1] if isinstance(output, tuple) else output.loss)

    handle = boundary_model.register_forward_hook(capture)
    try:
        output = model(torch.tensor([[0.5, -0.5, 1.0, 0.0], [-0.3, 0.7, 0.1, 1.0]]))
    finally:
        handle.remove()
    assert calls == [None]
    logits = output[0] if isinstance(output, tuple) else output
    assert logits.shape == (2, 2)
    logits.square().sum().backward()
    (bank,) = (
        module
        for module in boundary_model.modules()
        if isinstance(module, MatrixBiasMixture)
    )
    assert bank.num_experts == 3
    assert (bank.parameter_bank.grad.abs().sum(-1) > 0).all()
    if name == "linears/linear_adaptive" and not clustered:
        assert isinstance(output, torch.Tensor)
