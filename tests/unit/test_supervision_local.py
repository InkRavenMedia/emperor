"""Local replays preserve task trajectories, token identities and gradient windows."""

import gc
from dataclasses import replace
from typing import NamedTuple
from weakref import ref

import pytest
import torch
from torch import Tensor, nn

from emperor.compression import SoftSlotCompressionConfig
from emperor.halting import AdaptiveComputationTimeConfig, HaltingHiddenStateModeOptions
from emperor.layers import (
    LayerNormPositionOptions,
    LayerState,
    NormalizationOptions,
    RecurrentLayerConfig,
)
from emperor.sampler import RouterConfig, RouterModel
from emperor.supervision import (
    EmbeddingReconstructionSupervisionConfig as Embedding,
)
from emperor.supervision import (
    MaskingConfig,
    MaskingScopeOptions,
    SimilarityPreservingRoutingSupervisionConfig,
    SupervisedPass,
    SupervisionBatch,
    SupervisionConfig,
    SupervisionContext,
    SupervisionLossOptions,
    SupervisionPlan,
)
from emperor.supervision import SupervisionSite as Site
from tests.unit.test_supervision_engine import Chain
from tests.unit.test_transformer import linear_stack


def local(path: str = "*") -> Embedding:
    return Embedding(
        path=path,
        weight=1.0,
        loss=SupervisionLossOptions.MSE,
        mask_config=MaskingConfig(scope=MaskingScopeOptions.LOCAL, ratio=1.0),
    )


def guidance(model: nn.Module, site: Site, term: SupervisionConfig) -> SupervisionPlan:
    plan = SupervisionPlan.for_model(model, hidden_dim=2, settings={site: [term]})
    assert plan is not None
    return plan


def batch(tokens: Tensor) -> SupervisionBatch:
    support = torch.ones_like(tokens[..., 0])
    return SupervisionBatch(support=support, valid=support.bool())


class SharedProjection(nn.Module):
    """The same projection also serves an unobserved, pooled readout."""

    def __init__(self) -> None:
        super().__init__()
        self.project = nn.Linear(2, 2, bias=False)
        nn.init.eye_(self.project.weight)
        self.failed_context: ref[SupervisionContext] | None = None

    def forward(self, tokens: Tensor, *, crop: bool = False) -> tuple[Tensor, Tensor]:
        with SupervisionContext.bind(None):
            pooled = self.project(input=tokens.mean(dim=1))
        scope = SupervisionContext.current()
        if scope is None:
            return self.project(input=tokens), pooled
        with scope.projection(tokens.size(1), batch_first=True):
            if crop:
                self.failed_context = ref(scope)
                tokens = tokens[:, 1:].flatten(0, 1)
            return self.project(input=tokens), pooled


def test_keyword_projection_ignores_nested_readout_and_recovers_after_row_loss():
    model = SharedProjection()
    tokens = torch.ones(2, 3, 2)
    plan = guidance(model, Site.LINEAR, local("project"))
    outer = SupervisionContext(torch.arange(2))
    with SupervisionContext.bind(outer):
        with pytest.raises(ValueError, match="changed row identities"):
            plan(model, tokens, batch=batch(tokens), encoder_kwargs={"crop": True})
        assert SupervisionContext.current() is outer
        # A stale observer hook would retain the failed context on the live model.
        gc.collect()
        assert model.failed_context is not None and model.failed_context() is None
        assert plan.mask_step == 0
        result: SupervisedPass = plan(model, tokens, batch=batch(tokens))
        assert SupervisionContext.current() is outer
    assert not outer.events
    assert result.context.layout is None
    assert result.context.run_slots is None
    assert result.context.recurrence.before is result.context.recurrence.after is None
    torch.testing.assert_close(result.output, (tokens, tokens.mean(dim=1)))
    torch.testing.assert_close(result.loss(), torch.tensor(1.0))
    assert plan.mask_step == 1


def test_flattening_without_a_token_layout_rejects_named_local_projection():
    model = nn.Sequential(nn.Flatten(0, 1), nn.Linear(2, 2))
    tokens = torch.ones(2, 3, 2)
    plan = guidance(model, Site.LINEAR, local("1"))
    with pytest.raises(ValueError, match="1 requires batch-first hidden states"):
        plan(model, tokens, batch=batch(tokens))


def recurrent(
    *,
    frozen: int = 0,
    halting: AdaptiveComputationTimeConfig | None = None,
    compression: SoftSlotCompressionConfig | None = None,
) -> nn.Module:
    config = RecurrentLayerConfig(
        input_dim=2,
        output_dim=2,
        recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
        recurrent_normalization=NormalizationOptions.LAYER_NORM,
        block_config=linear_stack(2, 2),
        max_steps=3,
        initial_iterations=3,
        iteration_increment=1,
        forward_calls_before_iteration_increment=1,
        no_gradient_transition_count=frozen,
        halting_config=halting,
        compression_config=compression,
    )
    model = Chain(config)
    weight, bias = model.get_submodule("encoder.step.block_model").parameters()
    nn.init.eye_(weight)
    nn.init.ones_(bias)
    if halting is not None:
        gate = model.get_submodule("encoder.step.pipeline.halting.model")
        weight, bias = gate.parameters()
        nn.init.constant_(weight, 4)
        nn.init.zeros_(bias)
    return model


def test_truncated_recurrence_counts_only_the_tracked_suffix_for_local_loss():
    model = recurrent(frozen=1)
    tokens = torch.ones(2, 4, 2, requires_grad=True)
    plan = guidance(model, Site.RECURRENT, local())
    result: SupervisedPass = plan(model, tokens, batch=batch(tokens))
    torch.testing.assert_close(result.output.hidden, tokens + 3)
    # The first live step is frozen. The two remaining targets are 3 and 4,
    # while the full local mask restarts each prediction at 0 + 1.
    loss = result.loss()
    assert loss is not None
    torch.testing.assert_close(loss, torch.tensor((4.0 + 9.0) / 2))
    _, bias = model.get_submodule("encoder.step.block_model").parameters()
    (gradient,) = torch.autograd.grad(loss, bias)
    torch.testing.assert_close(gradient, torch.full_like(bias, -2.5))


class MemoryState(NamedTuple):
    output_hidden: Tensor
    memory: Tensor


class MemoryStep(nn.Module):
    supervision_site = "RECURRENT"

    def forward(self, state: MemoryState) -> MemoryState:
        return MemoryState(state.output_hidden + state.memory, state.memory)


class CustomRecurrence(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.step = MemoryStep()

    def forward(self, tokens: Tensor) -> Tensor:
        state = MemoryState(tokens, tokens.mean(dim=1, keepdim=True))
        return self.step(self.step(state)).output_hidden


def test_custom_step_cannot_silently_leave_undeclared_memory_unmasked():
    model = CustomRecurrence()
    tokens = torch.ones(2, 3, 2)
    plan = guidance(model, Site.RECURRENT, local())
    with pytest.raises(
        ValueError, match="step does not expose a maskable recurrent input"
    ):
        plan(model, tokens, batch=batch(tokens))
    torch.testing.assert_close(model(tokens), tokens * 3)


def adaptive_halting() -> AdaptiveComputationTimeConfig:
    return AdaptiveComputationTimeConfig(
        input_dim=2,
        halting_gate_config=linear_stack(2, 1),
        threshold=0.99,
        min_steps=1,
        ponder_cost_weight=0.0,
        hidden_state_mode=HaltingHiddenStateModeOptions.RAW,
    )


def halting_stack() -> nn.Module:
    config = replace(
        linear_stack(2, 2, num_layers=3),
        shared_halting_config=adaptive_halting(),
        apply_output_postprocessing_flag=True,
    )
    model = Chain(config)
    for index in range(3):
        weight, bias = model.get_submodule(f"encoder.layers.{index}.model").parameters()
        nn.init.eye_(weight)
        nn.init.zeros_(bias)
    gate = model.get_submodule("encoder.layers.0.pipeline.halting.model")
    weight, bias = gate.parameters()
    nn.init.constant_(weight, 4)
    nn.init.zeros_(bias)
    return model


@pytest.mark.parametrize("scope", list(MaskingScopeOptions))
@pytest.mark.parametrize(
    "site,path,all_halted",
    [
        (Site.LAYER, "encoder.layers.1", True),
        (Site.LAYER, "encoder.layers.1", False),
        (Site.LAYER, "encoder.layers.2", False),
        (Site.LINEAR, "encoder.layers.1.model", False),
        (Site.LINEAR, "encoder.layers.1.model", True),
    ],
)
def test_shared_act_layer_and_descendants_score_only_positions_active_on_entry(
    scope: MaskingScopeOptions, site: Site, path: str, all_halted: bool
):
    model = halting_stack()
    tokens = torch.ones(2, 3, 2)
    teacher = tokens + 1
    expected = 0.0
    if not all_halted:
        # A single position remains active on row 1. Its local prediction is
        # zero, or -4 against a clean -2 with the input mask. Row 0 counts as
        # zero in the full-batch mean and contributes nothing to coverage.
        tokens[1, 0] = -4
        teacher[1, 0] = -2
        expected = 16 / 2 if scope is MaskingScopeOptions.LOCAL else 4 / 2
    # The terminal layer halts every remaining position on exit, after its
    # final contribution. Only positions already halted on entry are excluded.
    term = local(path)
    if scope is MaskingScopeOptions.INPUT:
        term = replace(term, mask_config=None)
    plan = guidance(model, site, term)
    result: SupervisedPass = plan(model, tokens, teacher, batch=batch(tokens))
    torch.testing.assert_close(result.output.hidden, tokens)
    torch.testing.assert_close(result.loss(), torch.tensor(expected))
    (coverage,) = plan.coverage.values()
    assert coverage == (0.0 if all_halted else 0.5)


def test_shared_act_input_requires_both_views_to_reach_the_layer():
    model = halting_stack()
    tokens = torch.tensor([[[1.0, 1.0], [-4.0, -4.0], [-1.0, -1.0]]])
    teacher = torch.tensor([[[-1.0, -1.0], [1.0, 1.0], [-2.0, -2.0]]])
    term = replace(local("encoder.layers.1"), mask_config=None)
    plan = guidance(model, Site.LAYER, term)
    result: SupervisedPass = plan(model, tokens, teacher, batch=batch(tokens))
    # Positive entries stop before layer 1. Only the last token reaches it
    # in both views, with error (-1 - (-2))².
    torch.testing.assert_close(result.loss(), torch.tensor(1.0))


def test_layer_after_completed_act_stack_is_still_trainable():
    model = nn.Sequential(halting_stack(), linear_stack(2, 2).build())
    weight, bias = model[1].parameters()
    nn.init.eye_(weight)
    nn.init.zeros_(bias)
    tokens = torch.ones(2, 3, 2)
    plan = guidance(model, Site.LAYER, local("1.layers.0"))
    result: SupervisedPass = plan(model, tokens, batch=batch(tokens))
    state = result.output.halting_state
    assert state.halt_mask.all()
    torch.testing.assert_close(state.raw_ponder_loss, torch.tensor(0.0))
    loss = result.loss()
    assert loss is not None
    torch.testing.assert_close(loss, torch.tensor(1.0))
    (gradient,) = torch.autograd.grad(loss, bias)
    torch.testing.assert_close(gradient, -torch.ones_like(bias))


def test_slot_replay_respects_halted_rows_and_restores_token_activity():
    model = recurrent(
        halting=adaptive_halting(),
        compression=SoftSlotCompressionConfig(max_slots=2),
    )
    tokens = torch.tensor([1.0, -4.0]).view(2, 1, 1).expand(2, 4, 2)
    plan = guidance(model, Site.SLOT, local())
    result: SupervisedPass = plan(model, tokens, batch=batch(tokens))
    expected = torch.tensor([[False], [True]])
    active = {
        stream.path: events[2].active
        for stream, events in result.context.events.items()
        if 2 in events
    }
    torch.testing.assert_close(active["encoder.step.compressor#slots"], expected)
    torch.testing.assert_close(active["encoder.step.compressor"], expected.expand(2, 4))
    # The first row contributes once, the second averages all three updates.
    torch.testing.assert_close(result.loss(), torch.tensor((1 + (16 + 9 + 4) / 3) / 2))


class CompressedBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.compressor = SoftSlotCompressionConfig(input_dim=2, max_slots=2).build()
        self.block = nn.Identity()

    def forward(self, tokens: Tensor, *, unbatched: bool) -> LayerState:
        if unbatched:
            return self.compressor(self.block, LayerState(hidden=tokens.squeeze(0)))

        def identity(state: LayerState) -> LayerState:
            return state

        return self.compressor(identity, LayerState(hidden=tokens))


@pytest.mark.parametrize(
    "site,reason",
    [
        (Site.SLOT, "batched compressed tokens"),
        (Site.COMPRESSION, "module-owned block"),
    ],
)
def test_local_compression_requires_a_replayable_block_and_slot_layout(
    site: Site, reason: str
):
    model = CompressedBlock()
    plan = guidance(model, site, local())
    tokens = torch.ones(1, 4, 2)
    with pytest.raises(ValueError, match=reason):
        plan(
            model,
            tokens,
            batch=batch(tokens),
            encoder_kwargs={"unbatched": site is Site.SLOT},
        )
    assert SupervisionContext.current() is None
    assert plan.mask_step == 0


class NoisyRouter(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.router = RouterModel(
            RouterConfig(
                input_dim=2,
                num_experts=3,
                noisy_topk_flag=True,
                model_config=linear_stack(2, 3),
            )
        )

    def forward(self, tokens: Tensor) -> Tensor:
        scope = SupervisionContext.current()
        assert scope is not None
        with scope.projection(tokens.size(1), batch_first=True):
            scores = self.router(input_batch=tokens.flatten(0, 1)).hidden
        return scores.reshape(*tokens.shape[:2], -1)


def test_router_similarity_uses_only_pre_noise_scores_at_their_input_positions():
    model = NoisyRouter()
    weight, bias = model.router.parameters()
    with torch.no_grad():
        weight.copy_(
            torch.tensor(
                [[2.0, 0.0, 1.0, 0.0, 3.0, 1.0], [1.0, 1.0, 1.0, 3.0, 0.0, 1.0]]
            )
        )
        nn.init.zeros_(bias)
    plan = guidance(model, Site.ROUTER, SimilarityPreservingRoutingSupervisionConfig())
    tokens = torch.tensor([[[1.0, 0.0], [1.0, 2.0], [0.0, -1.0]]], requires_grad=True)
    result: SupervisedPass = plan(model, tokens, batch=batch(tokens))
    (event,) = [
        entries[1]
        for key, entries in result.context.events.items()
        if key.path == "router"
    ]
    torch.testing.assert_close(event.hidden, result.output[..., :3])
    assert event.router_inputs is not None and not event.router_inputs.requires_grad
    torch.testing.assert_close(event.router_inputs, tokens)
    loss = result.loss()
    assert loss is not None
    (gradient,) = torch.autograd.grad(loss, weight)
    assert gradient[:, :3].count_nonzero()
    assert not gradient[:, 3:].count_nonzero()


def test_tracing_shared_halting_ignores_outside_calls_and_does_not_skip_the_first_update():
    model = halting_stack()
    inputs = torch.ones(2, 3, 2, requires_grad=True)
    first = model.get_submodule("encoder.layers.0")

    def unrelated_call(module: nn.Module, args: tuple[object, ...]) -> None:
        with SupervisionContext.bind(None):
            first(LayerState(hidden=torch.full_like(inputs, 7)))

    plan = guidance(model, Site.LAYER, local("encoder.layers.0"))
    with model.register_forward_pre_hook(unrelated_call):
        result = plan(model, inputs, batch=batch(inputs))
    assert next(iter(result.context.events.values())).keys() == {1}
    torch.testing.assert_close(result.loss(), torch.tensor(1.0))


def test_directional_matching_on_a_partially_halted_layer_uses_only_active_rows():
    from emperor.supervision import JacobianMatchingSupervisionConfig

    model = halting_stack()
    inputs = torch.ones(2, 3, 2)
    inputs[1, 0] = -4
    reference = inputs.clone()
    reference[1, 0, 0] = -3
    mask = inputs != reference
    plan = guidance(
        model,
        Site.LAYER,
        JacobianMatchingSupervisionConfig(path="encoder.layers.1", epsilon=0.125),
    )
    result = plan(
        model, inputs, reference, batch=replace(batch(inputs), input_mask=mask)
    )
    # The first row has halted. The second row's only active token sees a
    # linear map with the same directional response in both views.
    loss = result.loss()
    torch.testing.assert_close(loss, torch.tensor(0.0))
    assert next(iter(plan.coverage.values())) == 0.5
