from typing import cast

from torch import Tensor

from emperor.experiments._validation import ExperimentLossValidator


class AuxiliaryLoss:
    VALIDATOR = ExperimentLossValidator

    def __init__(self, owner: str) -> None:
        self.__owner = owner

    def resolve(self, value: object | None, *, reference: Tensor) -> Tensor:
        if value is None:
            return reference.new_zeros(())
        self.VALIDATOR.validate_auxiliary_loss(value, self.__owner)
        return cast(Tensor, value).reshape(())
