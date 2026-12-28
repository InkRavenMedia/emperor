from torch import Tensor

from emperor.layers import Layer, LayerState
from emperor.linears import LinearAbstract
from emperor.nn import Module
from emperor.sampler._config import RouterConfig
from emperor.sampler._validation import RouterModelValidator


class RouterModel(Module):
    supervision_site = "ROUTER"
    VALIDATOR = RouterModelValidator

    def __init__(
        self,
        cfg: "RouterConfig",
        overrides: "RouterConfig | None" = None,
    ) -> None:
        super().__init__()
        config = getattr(cfg, "router_model_config", cfg)
        self.cfg: RouterConfig = self._override_config(config, overrides)

        self.input_dim = (
            self.cfg.input_dim
            if self.cfg.input_dim is not None
            else getattr(cfg, "input_dim", None)
        )
        self.num_experts = self.cfg.num_experts
        self.noisy_topk_flag = self.cfg.noisy_topk_flag
        self.model_config = self.cfg.model_config

        self.VALIDATOR.validate(self)
        self.router_output_dim = self.__resolve_router_output_dim()
        self.model = self._init_model()

    def _init_model(self):
        overrides = self.cfg.model_dimension_overrides(self.input_dim)
        return self.model_config.build(overrides)

    def __resolve_router_output_dim(self) -> int:
        return self.cfg.model_dimension_overrides(self.input_dim).output_dim

    def compute_logit_scores(self, input_batch: Tensor) -> Tensor:
        router_state = self(input_batch)
        return router_state.hidden

    def forward(
        self, input_batch: Tensor, *, input_mask: Tensor | None = None
    ) -> LayerState:
        self.VALIDATOR.validate_forward_inputs(self, input_batch)
        if isinstance(self.model, LinearAbstract):
            return LayerState.run_tensor_module(self.model, input_batch)
        router_state = Layer.run_model_from_hidden(
            self.model, input_batch, input_mask=input_mask
        )
        return router_state
