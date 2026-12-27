from typing import TYPE_CHECKING

from torch import Tensor

from emperor._validation import ValidatorBase
from emperor.layers import LayerState
from emperor.neuron._validation.common import NeuronValidationMixin

if TYPE_CHECKING:
    from emperor.neuron._config import NucleusConfig
    from emperor.neuron._nucleus.core import Nucleus


class NucleusValidator(ValidatorBase, NeuronValidationMixin):
    @classmethod
    def validate(cls, model: "Nucleus") -> None:
        cls.validate_config(model.cfg)

    @classmethod
    def validate_config(cls, cfg: "NucleusConfig") -> None:
        cls.validate_required_fields(cfg)
        cls.validate_field_types(cfg)

    @classmethod
    def validate_forward_input(cls, input: Tensor) -> None:
        cls.validate_tensor_rank("Nucleus input", input, 2)

    @staticmethod
    def validate_sequence_input(hidden: Tensor) -> None:
        if hidden.ndim != 3:
            raise ValueError("A sequence nucleus requires [batch, tokens, features].")

    @staticmethod
    def validate_forward_state_result(state: object) -> None:
        if not isinstance(state, LayerState):
            raise TypeError("The nucleus model's forward_state must return LayerState")
