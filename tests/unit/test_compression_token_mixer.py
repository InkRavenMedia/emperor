"""Rectangular processing shared by compression and Mixer attention."""

import torch

from emperor.layers import ActivationOptions
from emperor.nn import TokenAxisModel
from support.layers import linear_stack_config


def test_rectangular_axis_model_preserves_stack_settings_and_caller_config():
    stack = linear_stack_config(11)
    stack.num_layers = 2
    stack.layer_config.activation = ActivationOptions.GELU
    prepared = TokenAxisModel(input_dim=7, output_dim=3).prepare(stack)
    model = prepared.build()
    assert model[0].input_dim == 7
    assert model[0].output_dim == 11
    assert model[0].cfg.activation == ActivationOptions.GELU
    assert model[1].output_dim == 3
    assert stack.input_dim == stack.output_dim == 11
    outputs = model.forward_sequence(torch.randn(2, 5, 7))
    assert outputs.hidden.shape == (2, 5, 3)
