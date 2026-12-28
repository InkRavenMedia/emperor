from typing import cast

from emperor.layers._composition.recurrent.validation.global_workspace import (
    GlobalWorkspaceValidator,
)
from emperor.layers._composition.recurrent.variants.global_workspace.config import (
    GlobalWorkspaceRecurrentConfig,
)
from emperor.layers._composition.recurrent.variants.global_workspace.step import (
    GlobalWorkspaceStep,
)
from emperor.layers._composition.recurrent.variants.standard import RecurrentLayer


class GlobalWorkspaceRecurrent(RecurrentLayer):
    VALIDATOR = GlobalWorkspaceValidator

    def _build_step(self) -> GlobalWorkspaceStep:
        return GlobalWorkspaceStep(cast(GlobalWorkspaceRecurrentConfig, self.cfg))
