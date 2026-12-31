from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING

from lightning.pytorch.strategies import DDPStrategy, SingleDeviceStrategy
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.optim import SGD, Adam, AdamW, Optimizer

from emperor.neuron._optimizer_state import OptimizerStateSchema

if TYPE_CHECKING:
    from lightning import LightningModule, Trainer

    from emperor.neuron._cluster.model import NeuronCluster


class OptimizerSyncValidator:
    @classmethod
    def validate_dynamic_fit(
        cls,
        find_clusters: Callable[[nn.Module], list[NeuronCluster]],
        trainer: Trainer,
        pl_module: LightningModule,
        optimizers: list[Optimizer] | None = None,
        clusters: list[NeuronCluster] | None = None,
    ) -> None:
        if not hasattr(pl_module, "automatic_optimization"):
            return
        if clusters is None:
            clusters = find_clusters(pl_module)
        if getattr(trainer, "accumulate_grad_batches", 1) != 1 and any(
            getattr(cluster, "freezes_neurons", False) for cluster in clusters
        ):
            raise RuntimeError(
                "Regional freezing requires one optimizer step per batch. "
                "Set accumulate_grad_batches=1."
            )
        if not any(
            getattr(cluster, "growth_threshold", None) is not None
            or getattr(cluster, "pruning_threshold", None) is not None
            for cluster in clusters
        ):
            return
        if not getattr(pl_module, "automatic_optimization", True):
            raise RuntimeError(
                "Dynamic Neuron training requires Lightning automatic optimization."
            )
        strategy = getattr(trainer, "strategy", None)
        if strategy is not None and not isinstance(
            strategy, (SingleDeviceStrategy, DDPStrategy)
        ):
            raise RuntimeError(
                "Dynamic Neuron training supports only single-device and standard DDP."
            )
        cls.validate_ddp_communication(strategy)
        if optimizers is None:
            return
        if len(optimizers) != 1 or type(optimizers[0]) not in (SGD, Adam, AdamW):
            raise RuntimeError(
                "Dynamic Neuron training requires one ordinary SGD, Adam, or AdamW "
                "optimizer; custom, multiple, and closure-replaying optimizers "
                "require separate qualification."
            )
        optimizer = optimizers[0]
        for options in (optimizer.defaults, *optimizer.param_groups):
            for option in ("fused", "capturable", "differentiable"):
                if options.get(option, False):
                    raise RuntimeError(
                        f"Dynamic Neuron training does not support {option} optimizers."
                    )

    @staticmethod
    def validate_ddp_communication(strategy: object) -> None:
        if isinstance(strategy, DDPStrategy) and any(
            getattr(strategy, field, None) is not None
            for field in ("_ddp_comm_hook", "_ddp_comm_state", "_ddp_comm_wrapper")
        ):
            raise RuntimeError(
                "Dynamic Neuron training does not support custom DDP communication."
            )
        distributed_model = getattr(strategy, "model", None)
        if (
            isinstance(distributed_model, DistributedDataParallel)
            and getattr(distributed_model, "_comm_hooks", None) != []
        ):
            raise RuntimeError(
                "Dynamic Neuron training requires a DDP wrapper with no custom "
                "communication hooks and an inspectable hook registry."
            )

    @staticmethod
    def validate_fit_optimizers(optimizers: list[Optimizer], trainer: Trainer) -> None:
        if optimizers != list(trainer.optimizers):
            raise RuntimeError(
                "Trainer optimizers changed after Neuron fit binding; "
                "begin a new fit before restoring a checkpoint."
            )

    @staticmethod
    def validate_checkpoint_preparation(pending: object, prepared: bool) -> None:
        if pending is not None and not prepared:
            raise RuntimeError(
                "Cannot commit a Neuron checkpoint before fit optimizers are ready."
            )

    @staticmethod
    def validate_loaded_optimizers(loaded: Iterable[bool]) -> None:
        if not all(loaded):
            raise RuntimeError(
                "Cannot commit a partial Neuron optimizer checkpoint load."
            )


class OptimizerMembershipValidator:
    @staticmethod
    def validate_private_parameter_exclusion(
        private_ids: set[int], student_ids: set[int], locations: Mapping[int, object]
    ) -> None:
        if private_ids.intersection(locations):
            raise RuntimeError(
                "The outer optimizer contains private Neuron parameters."
            )
        if student_ids.intersection(locations):
            raise RuntimeError(
                "The task optimizer contains student parameters. Build it with "
                "LocalLearningBatch.outer_parameters(module) and optimize the student separately."
            )

    @staticmethod
    def validate_replacement_owners(owners: set[tuple[int, int]]) -> None:
        if len(owners) > 1:
            raise RuntimeError(
                "Cannot synchronize a Neuron parameter replacement with ambiguous "
                "optimizer group ownership across its previous aliases."
            )

    @staticmethod
    def validate_pruning_labels(
        labels: object, parameters: Sequence[nn.Parameter]
    ) -> None:
        if labels is not None and (
            not OptimizerStateSchema.is_name_list(labels)
            or len(labels) != len(parameters)
        ):
            raise RuntimeError(
                "Cannot safely prune Neuron optimizer parameters because "
                "param_names are not aligned with params."
            )

    @staticmethod
    def validate_replacement_labels(
        replacements: Sequence[nn.Parameter], canonical: bool
    ) -> None:
        if len(replacements) > 1 and not canonical:
            raise RuntimeError(
                "Cannot derive names for split Neuron optimizer parameters "
                "because the owning group does not use fully-qualified module names."
            )

    @staticmethod
    def validate_insertion_labels(
        labels: object,
        parameters: Sequence[nn.Parameter],
        names_by_id: Mapping[int, str],
    ) -> None:
        if not OptimizerStateSchema.is_name_list(labels) or len(labels) != len(
            parameters
        ):
            raise RuntimeError(
                "Cannot safely synchronize Neuron optimizer param_names because "
                "they are not aligned with params."
            )
        if any(
            names_by_id.get(id(existing)) != label
            for existing, label in zip(parameters, labels, strict=True)
        ):
            raise RuntimeError(
                "Cannot derive names for new Neuron optimizer parameters because "
                "the owning group does not use fully-qualified module names."
            )
