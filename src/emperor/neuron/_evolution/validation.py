from __future__ import annotations

from dataclasses import fields, replace
from itertools import chain
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn
from torch.optim import SGD, Adam, AdamW, Optimizer

from emperor.neuron._nucleus import Nucleus
from emperor.neuron._validation.optimizer_sync import OptimizerMembershipValidator
from emperor.neuron._validation.scheduler import OptimizerSchedulerValidator

if TYPE_CHECKING:
    from emperor.neuron._neuron.core import Neuron, SequenceState


class NucleusPromotionValidator:
    MEMBERSHIP_VALIDATOR = OptimizerMembershipValidator
    SCHEDULER_VALIDATOR = OptimizerSchedulerValidator

    @staticmethod
    def validate_registration(actual: object, expected: object, role: str) -> None:
        if actual is not expected:
            raise RuntimeError(f"A registration hook changed the requested {role}.")

    @classmethod
    def validate_replacement(
        cls, neuron: Neuron, candidate: object, promoting: bool
    ) -> None:
        if not isinstance(candidate, Nucleus):
            raise TypeError("Replacement requires an already built Nucleus.")
        if promoting and neuron.student is not candidate:
            raise ValueError("Only this neuron's student can be promoted.")
        if not promoting and neuron.student is not None:
            raise RuntimeError(
                "Promote or discard the current student before replacement."
            )
        if candidate is neuron.nucleus:
            raise ValueError("The replacement is already active.")
        if any(
            value.is_inference()
            for value in chain(candidate.parameters(), candidate.buffers())
        ):
            raise ValueError("Build a replacement outside inference mode.")
        if neuron.updates is not None:
            raise RuntimeError("A per-visit optimizer cannot change its nucleus.")
        neuron.VALIDATOR.validate_nucleus_model_dimensions(
            replace(neuron.cfg, nucleus_config=candidate.cfg)
        )
        if getattr(candidate.model_config, "embedding_dim", None) not in (
            None,
            neuron.terminal.input_dim,
        ):
            raise ValueError(
                "Replacement embedding_dim must match the neuron feature dimension."
            )
        cls.validate_ownership(neuron, candidate)
        cls.validate_no_gradients(neuron)
        cls.validate_no_gradients(candidate)

    @staticmethod
    def validate_no_gradients(module: nn.Module) -> None:
        if any(parameter.grad is not None for parameter in module.parameters()):
            raise RuntimeError(
                "Clear outstanding gradients with zero_grad(set_to_none=True) before replacement."
            )

    @staticmethod
    def validate_ownership(neuron: Neuron, candidate: Nucleus) -> None:
        # A detached Parameter can be a distinct object sharing the same storage.
        storage: dict[tuple[torch.device, int], str] = {}
        for name, value in chain(
            neuron.named_parameters(remove_duplicate=False),
            neuron.named_buffers(remove_duplicate=False),
            candidate.named_parameters(prefix="student"),
            candidate.named_buffers(prefix="student"),
        ):
            if not value.numel():
                continue
            owner = name.partition(".")[0]
            if owner not in ("student", "nucleus", "sequence_compressor"):
                owner = "retained"
            key = value.device, value.untyped_storage().data_ptr()
            if storage.setdefault(key, owner) != owner:
                raise ValueError(
                    "A student, nucleus and retained site must not share parameters or buffers."
                )
        # A local update or replacement must also respect every other site.
        # Inspect the live registrations, since views can be tied after birth.
        cluster = neuron.boundary.owner
        if cluster is None:
            return
        prefix = next(
            (
                f"cluster.{name}."
                for name, site in cluster.cluster.items()
                if site is neuron
            ),
            None,
        )
        for path, value in chain(
            cluster.named_parameters(remove_duplicate=False),
            cluster.named_buffers(remove_duplicate=False),
        ):
            if not value.numel() or (prefix and path.startswith(prefix)):
                continue
            key = value.device, value.untyped_storage().data_ptr()
            if storage.get(key) in ("student", "nucleus", "sequence_compressor"):
                raise ValueError(
                    "A processor cannot share parameters or buffers with other sites."
                )

    @staticmethod
    def validate_probe(neuron: Neuron, probe: Tensor | SequenceState) -> None:
        if isinstance(probe, Tensor):
            neuron.VALIDATOR.validate_forward_input(probe)
            neuron.VALIDATOR.validate_feature_dimension(neuron, probe)
            neuron.VALIDATOR.validate_tensor_compression(neuron)
            if not probe.numel():
                raise ValueError("Replacement requires a nonempty probe.")
        else:
            neuron.VALIDATOR.validate_sequence_state("Replacement probe", probe)
            neuron.VALIDATOR.validate_sequence_input(neuron, probe.hidden)
            neuron.VALIDATOR.validate_imitation_context(probe)
            if not (~probe.resolve_expansion_padding_mask()).any():
                raise ValueError(
                    "Replacement requires a probe with at least one valid token."
                )

    @classmethod
    def validate_outputs(
        cls,
        neuron: Neuron,
        probe: Tensor | SequenceState,
        active: Tensor | SequenceState,
        proposed: Tensor | SequenceState,
    ) -> None:
        if isinstance(probe, Tensor):
            neuron.VALIDATOR.validate_imitation_outputs(probe, active, proposed)
            assert isinstance(active, Tensor) and isinstance(proposed, Tensor)
            target, result = active, proposed
        else:
            if not isinstance(active, type(probe)) or not isinstance(
                proposed, type(probe)
            ):
                raise TypeError("A replacement must preserve the sequence state type.")
            neuron.VALIDATOR.validate_imitation_sequence(probe, active, proposed)
            for field in fields(probe):
                if field.name.endswith("_mask"):
                    cls.validate_mask(
                        getattr(active, field.name), getattr(proposed, field.name)
                    )
            valid = ~active.resolve_expansion_padding_mask()
            target, result = active.hidden[valid], proposed.hidden[valid]
        if target.dtype != result.dtype or target.device != result.device:
            raise ValueError("A replacement must preserve output dtype and device.")
        if not torch.isfinite(result).all():
            raise ValueError("The replacement returned non-finite probe outputs.")

    @staticmethod
    def validate_mask(active: Tensor | None, proposed: Tensor | None) -> None:
        if active is proposed:
            return
        if (
            active is None
            or proposed is None
            or active.dtype != proposed.dtype
            or active.device != proposed.device
            or not torch.equal(active, proposed)
        ):
            raise ValueError("The replacement must preserve sequence masks.")

    @classmethod
    def validate_optimizers(
        cls, optimizers: list[Optimizer], schedulers: list[object]
    ) -> None:
        if len({id(opt) for opt in optimizers}) != len(optimizers):
            raise ValueError("Supply each optimizer only once.")
        for optimizer in optimizers:
            if type(optimizer) not in (SGD, Adam, AdamW):
                raise TypeError(
                    "Replacement supports ordinary SGD, Adam and AdamW optimizers."
                )
            for group in optimizer.param_groups:
                cls.MEMBERSHIP_VALIDATOR.validate_pruning_labels(
                    group.get("param_names"), group["params"]
                )
        for scheduler in schedulers:
            owner = getattr(scheduler, "optimizer", None)
            if not isinstance(owner, Optimizer) or not any(
                owner is opt for opt in optimizers
            ):
                raise ValueError("Each scheduler must own a supplied optimizer.")
            cls.SCHEDULER_VALIDATOR.validate_group_lengths(
                vars(scheduler),
                {len(owner.param_groups)},
                operation="replace a nucleus",
            )

    @staticmethod
    def validate_student_optimizer(
        student: Nucleus | None, optimizer: Optimizer
    ) -> None:
        if student is None:
            raise ValueError("No student owns this optimizer.")
        members = [p for group in optimizer.param_groups for p in group["params"]]
        owned = set(student.parameters())
        if (
            not members
            or len(set(members)) != len(members)
            or not owned.issuperset(members)
            or not owned.issuperset(optimizer.state)
        ):
            raise ValueError(
                "The dedicated optimizer must own only student parameters."
            )

    @staticmethod
    def validate_task_ownership(
        optimizer_members: list[nn.Parameter],
        retired: set[nn.Parameter],
        candidate: Nucleus,
        owners: int,
    ) -> None:
        members = set(optimizer_members)
        if owners != 1 or len(optimizer_members) != len(members):
            raise ValueError(
                "A replacement requires one unambiguous optimizer group for the retiring processor."
            )
        if any(p.requires_grad and p not in members for p in retired):
            raise ValueError("A retiring trainable parameter has no optimizer owner.")
        if members.intersection(candidate.parameters()):
            raise ValueError(
                "The task optimizer already contains replacement or student parameters."
            )

    @staticmethod
    def validate_label(label: str, suffix: str, prefix: str | None) -> None:
        if not (label == suffix or label.endswith("." + suffix)) or (
            prefix is not None and label != prefix + suffix
        ):
            raise ValueError(
                "Cannot derive canonical replacement param_names from this optimizer."
            )
