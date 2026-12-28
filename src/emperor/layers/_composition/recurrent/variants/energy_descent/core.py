from typing import cast

from emperor.layers._composition.recurrent.validation.energy_descent import (
    EnergyDescentValidator,
)
from emperor.layers._composition.recurrent.variants.energy_descent.config import (
    EnergyDescentRecurrentConfig,
)
from emperor.layers._composition.recurrent.variants.energy_descent.step import (
    EnergyDescentStep,
)
from emperor.layers._composition.recurrent.variants.standard import RecurrentLayer


class EnergyDescentRecurrent(RecurrentLayer):
    VALIDATOR = EnergyDescentValidator

    def _build_step(self) -> EnergyDescentStep:
        return EnergyDescentStep(cast(EnergyDescentRecurrentConfig, self.cfg))
