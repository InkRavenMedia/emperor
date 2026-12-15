from typing import TYPE_CHECKING

from torch import Tensor

from emperor.nn import Module
from emperor.sampler._balancing.base import RoutingBatch
from emperor.sampler._config import RouterConfig, SamplerConfig
from emperor.sampler._router import RouterModel
from emperor.sampler._routers.centroid import CentroidRouter
from emperor.sampler._selection.base import SamplerBase
from emperor.sampler._selection.full import SamplerFull
from emperor.sampler._selection.sparse import SamplerSparse
from emperor.sampler._selection.top_k import SamplerTopk
from emperor.sampler._usage import SamplerUsageTrackerManager
from emperor.sampler._validation import SamplerModelValidator

if TYPE_CHECKING:
    from emperor.config import ModelConfig
    from emperor.sampler._usage import SamplerUsageTracker


class SamplerModel(Module):
    VALIDATOR = SamplerModelValidator

    def __init__(
        self,
        cfg: "SamplerConfig | ModelConfig",
        overrides: "SamplerConfig | None" = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.overrides = overrides

        config = getattr(cfg, "sampler_model_config", cfg)
        self.sampler_config: SamplerConfig = self._override_config(config, overrides)

        self.num_experts: int = self.sampler_config.num_experts
        self.router_config: RouterConfig = self.sampler_config.router_config
        self.VALIDATOR.validate(self)
        self.sampler_model = self.__init_sampler_model()
        self.router = self.__maybe_init_router()

    @property
    def usage_tracker(self) -> "SamplerUsageTracker | None":
        return self._modules.get(SamplerUsageTrackerManager.TRACKER_MODULE_NAME)

    def __init_sampler_model(self) -> SamplerBase:
        if self.sampler_config.top_k == 1:
            return SamplerSparse(self.cfg, self.overrides)
        elif self.sampler_config.top_k == self.num_experts:
            return SamplerFull(self.cfg, self.overrides)
        else:
            return SamplerTopk(self.cfg, self.overrides)

    def __maybe_init_router(self) -> RouterModel | CentroidRouter | None:
        if self.router_config is None:
            return None
        return self.router_config.build()

    def sample_probabilities_and_indices(
        self,
        input_matrix: Tensor,
        skip_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None, Tensor | None, Tensor]:
        self.VALIDATOR.validate_forward_inputs(input_matrix)
        if self.sampler_config.has_routing_policy:
            output, _ = self.__route(input_matrix, skip_mask)
            return output
        logits = self.__maybe_compute_routing(input_matrix)
        output = self.sampler_model.get_probabilities_and_indices(logits, skip_mask)
        SamplerUsageTrackerManager.maybe_record_sampler_output(self, output)
        return output

    def sample_with_routing_logits(
        self, input_matrix: Tensor
    ) -> tuple[tuple[Tensor, Tensor | None, Tensor | None, Tensor], Tensor]:
        """Return the sampled routes and their full, noise-adjusted logits."""
        self.VALIDATOR.validate_forward_inputs(input_matrix)
        if self.sampler_config.has_routing_policy:
            return self.__route(input_matrix, None)
        logits = self.__maybe_compute_routing(input_matrix)
        output, routing_logits = self.sampler_model.select_with_logits(logits)
        SamplerUsageTrackerManager.maybe_record_sampler_output(self, output)
        return output, routing_logits

    def __route(
        self, rows: Tensor, mask: Tensor | None
    ) -> tuple[tuple[Tensor, Tensor | None, Tensor | None, Tensor], Tensor]:
        if mask is not None:
            if not isinstance(mask, Tensor) or mask.shape != (rows.shape[0], 1):
                raise ValueError("Routing skip_mask must be [rows, 1].")
            rows = rows.masked_fill((mask == 0) & ~rows.isfinite(), 0)
        sampler = self.sampler_model
        with RoutingBatch.collect(self.training):
            if isinstance(self.router, CentroidRouter):
                gates, indices, logits = self.router.select(rows, sampler.top_k, mask)
                output = sampler.policy_output(gates, indices, mask)
            else:
                logits = rows
                if self.router is not None:
                    state = self.router(
                        rows, input_mask=None if mask is None else mask.bool()
                    )
                    if state.loss is not None and (
                        state.loss.requires_grad
                        or bool(state.loss.detach().ne(0).any())
                    ):
                        raise ValueError(
                            "Routing projections must not add an auxiliary loss."
                        )
                    logits = state.hidden
                output, logits = sampler.select_with_logits(logits, mask)
            SamplerUsageTrackerManager.maybe_record_sampler_output(self, output)
        return output, logits

    def __maybe_compute_routing(self, input_matrix: Tensor) -> Tensor:
        if self.router is not None:
            assert not isinstance(self.router, CentroidRouter)
            return self.router.compute_logit_scores(input_matrix)
        return input_matrix

    def get_updated_skip_mask(self) -> Tensor | None:
        return self.sampler_model.updated_skip_mask

    def get_auxiliary_loss(self) -> Tensor:
        return self.sampler_model.auxiliary_loss

    def reset_runtime_observation(self) -> None:
        """Mark this sampler as unvisited without clearing cumulative usage."""

        self.sampler_model.set_updated_skip_mask(None)
        self.sampler_model.set_auxiliary_loss(self.sampler_model.default_loss)
        usage_tracker = self.usage_tracker
        if usage_tracker is not None:
            usage_tracker.reset_last()
