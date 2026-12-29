"""Short-lived observation of named module outputs, removed even on exceptions."""

from __future__ import annotations

from contextlib import ExitStack
from typing import TYPE_CHECKING, Any, cast

import torch
from torch import Tensor, nn

from emperor.supervision._context import SupervisionContext, SupervisionSite
from emperor.supervision._local import LocalViews
from emperor.supervision._options import SupervisionOptions
from emperor.supervision._validation.batch import BatchValidator

if TYPE_CHECKING:
    from emperor.compression import Compression
    from emperor.supervision._binding import Binding
    from emperor.supervision._context import SupervisionBatch
    from emperor.supervision._operations import ViewOperations


class Trace:
    VALIDATOR = BatchValidator

    def __init__(
        self,
        batch: SupervisionBatch,
        bindings: tuple[Binding, ...],
        *,
        generator: torch.Generator | None = None,
    ) -> None:
        self.batch = batch
        self.observed_prefix = False
        self.bindings = bindings
        self.token_mask: Tensor | None = None
        self.context = SupervisionContext(
            torch.arange(batch.support.shape[0], device=batch.support.device)
        )
        self.context.collect_cooperation = any(
            b.cfg.option is SupervisionOptions.NEURON_COOPERATION for b in bindings
        )
        self.names: dict[nn.Module, str] = {}
        self.halting_layers: dict[nn.Module, str] = {}
        self.directional = any(
            b.cfg.option is SupervisionOptions.JACOBIAN_MATCHING for b in bindings
        )
        self.directional_steps: dict[nn.Module, str] = {}
        self.active_stack: list[Tensor | None] = []
        self.local = LocalViews(self, generator)
        self.slot_paths = {
            path
            for binding in bindings
            if binding.site is SupervisionSite.SLOT
            for path in binding.paths
        }

    @staticmethod
    def hidden(result: Any) -> Tensor:
        if isinstance(result, Tensor):
            return result
        if isinstance(result, tuple):
            return cast(tuple[Tensor, ...], result)[0]
        if hasattr(result, "output_hidden"):
            return result.output_hidden
        return result.hidden

    def __mask_tokens(
        self, module: nn.Module, args: tuple[Any, ...], result: Tensor
    ) -> Tensor:
        mask = self.token_mask
        self.VALIDATOR.validate_mask_shape(mask, result)
        assert mask is not None
        return result.masked_fill(mask, 0)

    @staticmethod
    def __thinking(
        module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> bool:
        updates = getattr(module, "updates_answer", None)
        if updates is None:
            return False
        state = args[0] if args else kwargs["recurrent_state"]
        return not updates(state.transition_index)

    def __before(
        self, module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> Any:
        if self.context is not SupervisionContext.current():
            return
        if module in self.halting_layers:
            # A layer mutates its input state. Snapshot which positions were
            # still active before it commits its own halting decision.
            self.active_stack.append(self.context.recurrence.active)
            state = args[0] if args else kwargs["state"]
            if state.halting_state is not None:
                halted = state.halting_state.halt_mask
                self.context.recurrence.exclude_halted(halted, self.context.layout)
                if self.directional and halted is not None and halted.all().item():
                    self.context.record_halt(
                        self.halting_layers[module], skipped_layer=True
                    )
        if self.__thinking(module, args, kwargs):
            self.context.suspended += 1
        if not self.context.suspended and module in self.names:
            return self.local.begin(self.names[module], module, args, kwargs)
        return None

    def __leave_layer(
        self, module: nn.Module, args: tuple[Any, ...], result: Any
    ) -> None:
        if self.context is SupervisionContext.current():
            self.context.recurrence.active = self.active_stack.pop()

    def __observe(
        self,
        module: nn.Module,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        result: Any,
    ) -> Any:
        if self.context is not SupervisionContext.current():
            return
        if self.__thinking(module, args, kwargs):
            self.context.suspended -= 1
            return
        if self.context.suspended:
            return
        if module in self.directional_steps and result.all_items_halted:
            self.context.record_halt(self.directional_steps[module])
        if module not in self.names:
            return
        path = self.names[module]
        result = self.local.finish(path, result)
        hidden = self.__observed_hidden(result)
        router_inputs = None
        if getattr(module, "supervision_site", None) == "ROUTER":
            router_inputs = (args[0] if args else kwargs["input_batch"]).detach()
            if getattr(module, "noisy_topk_flag", False):
                hidden = hidden.chunk(2, dim=-1)[0]
        if self.context.layout is not None:
            hidden = self.context.layout.aligned(hidden)
            if router_inputs is not None:
                router_inputs = self.context.layout.aligned(router_inputs)
        elif (
            self.sequence_first
            and hidden.ndim == 3
            and hidden.size(1) == self.context.rows.numel()
        ):
            hidden = hidden.transpose(0, 1)
            if router_inputs is not None:
                router_inputs = router_inputs.transpose(0, 1)
        self.context.observe(
            path,
            hidden,
            neuron=getattr(module, "supervision_site", None) == "NEURON",
            router_inputs=router_inputs,
        )
        return result

    def __observed_hidden(self, result: Any) -> Tensor:
        hidden = self.hidden(result)
        if not self.observed_prefix:
            return hidden
        state = getattr(result, "context_state", result)
        gather = getattr(state, "gather_input_tokens", None)
        if callable(gather):
            hidden = cast(Tensor, gather(hidden))
        # Routed subsets may have compacted trailing padding. Only original
        # input coordinates receive support, even if a future fills that gap.
        width = self.batch.valid.size(1)
        return torch.nn.functional.pad(
            hidden[:, :width], (0, 0, 0, max(0, width - hidden.size(1)))
        )

    def __slots_call(
        self,
        compressor: Compression,
        block: Any,
        state: Any,
        batch: Tensor,
        sequence_first: bool,
    ) -> Any:
        path = self.names.get(compressor)
        with self.context.select_rows(batch, self.context.visit):
            # Slot coordinates no longer identify individual input tokens.
            if self.context.recurrence.active is not None:
                self.context.recurrence.active = self.context.recurrence.active.any(
                    1, keepdim=True
                )
            if self.context.suspended or not self.local.by_path:
                return block(state)
            valid = self.local.slot_support(
                state.hidden, sequence_first, compressor.cfg.prefix_tokens
            )
            padding = getattr(state, "key_padding_mask", None)
            if padding is not None:
                valid = valid & ~padding
            previous = self.local.slot_valid
            self.local.slot_valid = valid
            try:
                if path is None or path not in self.slot_paths:
                    return block(state)
                changed = self.local.begin(path, block, (state,), {}, slot_valid=valid)
                result = self.local.finish(
                    path, block(changed[0][0] if changed else state), slot=True
                )
                self.context.observe(path + "#slots", result.hidden, valid=valid)
                return result
            finally:
                self.local.slot_valid = previous

    def run(
        self,
        encoder: nn.Module,
        inputs: Tensor,
        kwargs: dict[str, Any],
        operations: ViewOperations | None = None,
    ) -> Any:
        sequence_first = kwargs.get("batch_first") is False
        self.sequence_first = sequence_first
        with ExitStack() as stack:
            stack.enter_context(SupervisionContext.bind(self.context))
            self.context.run_slots = self.__slots_call
            stack.callback(setattr, self.context, "run_slots", None)
            self.context.recurrence.before = self.__before
            self.context.recurrence.after = self.__observe
            stack.callback(self.context.recurrence.release)
            if self.token_mask is not None and self.batch.token_module is not None:
                patch = encoder.get_submodule(self.batch.token_module)
                stack.enter_context(patch.register_forward_hook(self.__mask_tokens))
            elif self.token_mask is not None:
                mask = (
                    self.token_mask.transpose(0, 1)
                    if sequence_first
                    else self.token_mask
                )
                self.VALIDATOR.validate_mask_shape(mask, inputs)
                inputs = inputs.masked_fill(mask, 0)
            paths = {
                path
                for binding in self.bindings
                if binding.cfg.option is not SupervisionOptions.NEURON_COOPERATION
                for path in (*binding.paths, binding.target_path)
                if path
            }
            parents = {
                path[:index]
                for path in paths
                for index, char in enumerate(path)
                if char == "."
            }
            for path in paths | parents:
                module = encoder.get_submodule(path)
                if path in paths:
                    self.names[module] = path
                if getattr(module, "supervision_site", None) in ("LAYER", "BLOCK"):
                    halting = getattr(
                        getattr(module, "pipeline", None), "halting", None
                    )
                    if getattr(halting, "model", None) is not None:
                        self.halting_layers[module] = path
                if (
                    self.directional
                    and getattr(module, "supervision_site", None) == "RECURRENT"
                ):
                    self.directional_steps[module] = path
                thinking = getattr(module, "updates_answer", None) is not None
                if (
                    path not in paths
                    and not thinking
                    and module not in self.halting_layers
                    and module not in self.directional_steps
                ):
                    continue
                stack.enter_context(
                    module.register_forward_pre_hook(
                        self.__before, with_kwargs=True, prepend=True
                    )
                )
                if path in paths or thinking or module in self.directional_steps:
                    stack.enter_context(
                        module.register_forward_hook(self.__observe, with_kwargs=True)
                    )
                if module in self.halting_layers:
                    stack.enter_context(
                        module.register_forward_hook(
                            self.__leave_layer, always_call=True
                        )
                    )
            # A standalone block is its encoder's root. Its ordinary output
            # is already observed below, so only the local fork needs a hook.
            changed = self.local.begin("", encoder, (inputs,), kwargs)
            if operations is not None:
                operations.inputs = changed[0][0] if changed else inputs
            result = encoder(
                *(changed[0] if changed else (inputs,)),
                **(changed[1] if changed else kwargs),
            )
            result = self.local.finish("", result)
            # Events use batch-first coordinates even for a sequence-first
            # feed-forward entry point. Leave the actual task output alone.
            hidden = self.__observed_hidden(result)
            if sequence_first:
                hidden = hidden.transpose(0, 1)
            self.context.observe("", hidden)
            return result
