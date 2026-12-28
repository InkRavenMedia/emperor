from __future__ import annotations

from contextlib import ExitStack
from dataclasses import replace
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor, nn
from torch.nn.functional import one_hot

from emperor.layers._composition.recurrent.runtime.projection import RecurrentProjection
from emperor.layers._composition.recurrent.runtime.runtime_state import (
    RecurrentRuntimeStateGuard,
)
from emperor.layers._composition.recurrent.validation.latent_program import (
    LatentProgramValidator,
)
from emperor.layers._composition.recurrent.variants.latent_program.config import (
    LatentProgramRecurrentConfig,
)
from emperor.layers._composition.recurrent.variants.latent_program.state import (
    LatentProgramLayerState,
    LatentProgramState,
    ProgramCandidate,
    SupportPairs,
)
from emperor.layers._composition.recurrent.variants.reasoning import ReasoningStep
from emperor.layers._state import LayerState
from emperor.nn import TaskReadoutContext

if TYPE_CHECKING:
    from emperor.layers._composition.recurrent.variants.standard import (
        StandardRecurrentState,
    )


class LatentProgramStep(ReasoningStep):
    """Refine the per-task code without changing decoder parameters."""

    VALIDATOR = LatentProgramValidator

    def __init__(self, cfg: LatentProgramRecurrentConfig) -> None:
        super().__init__(cfg)
        self._validator.validate_row_model(self.block_model)
        width = cast(int, cfg.output_dim)
        self.classes = cfg.num_classes
        self.step_size = cfg.step_size
        self.stop_update_gradient = cfg.stop_update_gradient_flag
        pair_width = width + (self.classes or width)
        self.pair_encoder = (
            nn.Sequential(
                nn.Linear(pair_width, width), nn.SiLU(), nn.Linear(width, width)
            )
            if cfg.pair_encoder_config is None
            else RecurrentProjection(cfg.pair_encoder_config, pair_width, width)
        )

    @property
    def _validator(self) -> type[LatentProgramValidator]:
        return cast(type[LatentProgramValidator], self.VALIDATOR)

    def _demonstrations(self, state: LatentProgramLayerState) -> SupportPairs:
        mask = state.support_mask
        if mask is None:
            mask = torch.ones(
                state.support_inputs.shape[:2],
                dtype=torch.bool,
                device=state.hidden.device,
            )
        tasks, indices = mask.nonzero(as_tuple=True)
        pairs = SupportPairs(
            tasks,
            state.support_inputs[tasks, indices],
            state.support_outputs[tasks, indices],
        )
        self._validator.validate_pairs(pairs, self.classes)
        return pairs

    def _encode(self, pairs: SupportPairs, batch: int) -> Tensor:
        targets = pairs.outputs
        if self.classes is not None:
            targets = one_hot(targets, num_classes=self.classes).to(pairs.inputs.dtype)
        pair_features = torch.cat((pairs.inputs, targets), dim=-1)
        with RecurrentRuntimeStateGuard.repeatable_map(self.pair_encoder):
            encodings = self.pair_encoder(pair_features)
        codes = encodings.to(torch.promote_types(encodings.dtype, torch.float32))
        counts = pairs.sum_by_task(torch.ones_like(codes[:, :1]), batch)
        code = pairs.sum_by_task(codes, batch) / counts
        self._validator.validate_finite_tensor(code, "initial task code")
        return code

    def initialize_recurrent_state(
        self, state: LayerState, include_caller_loss: bool = True
    ) -> LatentProgramState:
        episode = cast(LatentProgramLayerState, state)
        self._validator.validate_episode(
            self, episode, cast(LatentProgramRecurrentConfig, self.cfg)
        )
        pairs = self._demonstrations(episode)
        if self.classes is not None:
            TaskReadoutContext.require()
            self._validator.validate_readout_mode(TaskReadoutContext.bound_modules())
        code = self._encode(pairs, state.hidden.size(0))
        return LatentProgramState(
            fixed_input=state.hidden,
            hidden=state.hidden,
            context_state=replace(
                episode, task_code=None, support_score=None, best_iteration=None
            ),
            transition_index=0,
            loss=state.loss if include_caller_loss else None,
            code=code,
            pairs=pairs,
            incumbent=None,
        )

    def _decode(self, state: LatentProgramState, conditioned: Tensor) -> LayerState:
        # Use the same pointwise processor and stateless outer pipeline on
        # valid support rows and held-out queries. Never pass labels to F.
        return self.pipeline.process_recurrent_transition(
            LayerState(hidden=conditioned),
            run_model=self._run_block,
            recurrent_state=state,
            previous_hidden=conditioned,
        )

    @staticmethod
    def _readout(features: Tensor) -> Tensor:
        # A classifier head is borrowed for this call and lives outside the
        # recurrent module's own snapshot. Roll back its buffers on rejection.
        readout = TaskReadoutContext.require()
        guard = RecurrentRuntimeStateGuard()
        with ExitStack() as checks:
            for module in TaskReadoutContext.bound_modules():
                checks.enter_context(guard.rollback_handoff_on_failure(module))
                checks.enter_context(guard.repeatable_map(module))
            return readout(features, None)

    def _score(
        self, state: LatentProgramState, pairs: SupportPairs, code: Tensor
    ) -> Tensor:
        conditioned = pairs.inputs + code.index_select(0, pairs.tasks).to(
            pairs.inputs.dtype
        )
        features = self._decode(state, conditioned).hidden
        if self.classes is None:
            errors = features.to(code.dtype) - pairs.outputs.to(code.dtype)
            likelihood = -0.5 * errors.square().sum(-1)
        else:
            logits = self._readout(features)
            self._validator.validate_logits(logits, features, self.classes)
            log_prob = logits.to(code.dtype).log_softmax(-1)
            likelihood = log_prob.gather(1, pairs.outputs[:, None]).squeeze(1)
        score = pairs.sum_by_task(likelihood, code.size(0))
        self._validator.validate_finite_tensor(score, "support score")
        return score

    def _support_gradient(self, state: LatentProgramState) -> tuple[Tensor, Tensor]:
        differentiate = (
            not self.stop_update_gradient
            and torch.is_grad_enabled()
            and not torch.is_inference_mode_enabled()
        )
        with torch.inference_mode(False), torch.enable_grad():
            # The derivative is local to the support task. A detached working
            # copy also keeps requires_grad flags on frozen inputs untouched.
            point = (
                state.code
                if differentiate and state.code.requires_grad
                else state.code.detach().clone().requires_grad_()
            )
            score = self._score(state, state.pairs.ordinary(), point)
            self._validator.validate_derivative_path(score)
            (gradient,) = torch.autograd.grad(
                score.sum(), point, create_graph=differentiate, allow_unused=True
            )
        self._validator.validate_gradient(gradient)
        return score.detach(), gradient

    def _query(self, state: LatentProgramState, best: ProgramCandidate) -> LayerState:
        x = state.fixed_input
        code = best.code.to(x.dtype)
        conditioned = x + (code if x.ndim == 2 else code[:, None, :])
        prediction = self._decode(state, conditioned.reshape(-1, x.size(-1)))
        self._validator.validate_finite_tensor(prediction.hidden, "query prediction")
        return replace(
            cast(LatentProgramLayerState, state.context_state),
            hidden=prediction.hidden.reshape_as(x),
            loss=LayerState.sum_losses(state.loss, prediction.loss),
            task_code=code,
            support_score=best.score,
            best_iteration=best.iteration,
        )

    def forward(
        self,
        recurrent_state: StandardRecurrentState,
        tracks_gradients: bool,
        observe_transition: bool = True,
    ) -> LatentProgramState:
        state = cast(LatentProgramState, recurrent_state)
        index = state.transition_index
        with (
            self._observe_model(observe_transition),
            RecurrentRuntimeStateGuard.repeatable_map(self),
        ):
            score, gradient = self._support_gradient(state)
            best = ProgramCandidate.select(state.incumbent, state.code, score, index)
            code = state.code + self.step_size * gradient
            self._validator.validate_finite_tensor(code, "refined task code")
            if index + 1 != state.transition_limit:
                return replace(
                    state, code=code, incumbent=best, transition_index=index + 1
                )
            # Terminal scoring compares K+1 candidates for K gradient updates.
            with torch.no_grad():
                final_score = self._score(state, state.pairs, code)
            best = ProgramCandidate.select(best, code, final_score, index + 1)
            query = self._query(state, best)
        updated = super().update_state(
            state, query, tracks_gradients, observe_transition
        )
        return replace(cast(LatentProgramState, updated), code=code, incumbent=best)
