from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

from lightning.pytorch.callbacks import Callback
from lightning.pytorch.strategies import DDPStrategy, SingleDeviceStrategy
from lightning.pytorch.trainer.states import TrainerFn
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.optim import SGD, Adam, AdamW, Optimizer
from torch.utils.hooks import RemovableHandle

from emperor.neuron._distributed_gradients import (
    ConditionalDDPStrategyAdapter,
    PostWrapGradientReducer,
)
from emperor.neuron._optimizer_layout import (
    OPTIMIZER_LAYOUT_CHECKPOINT_KEY,
    NeuronOptimizerNamedLayout,
    OptimizerCheckpoint,
)
from emperor.neuron._optimizer_membership import (
    MembershipSnapshot,
    OptimizerGroupChange,
    OptimizerMembership,
    OptimizerMembershipChange,
)
from emperor.neuron._optimizer_scheduler import (
    NeuronSchedulerCheckpointReconciler,
    NeuronSchedulerMutationTransaction,
    SchedulerGroupRemoval,
)
from emperor.neuron._optimizer_state import OptimizerStateSchema, StateRecord
from emperor.neuron._optimizer_transaction import NeuronOptimizerLoadTransaction

if TYPE_CHECKING:
    from lightning import LightningModule, Trainer

    from emperor.neuron._cluster.model import NeuronCluster


class NeuronClusterOptimizerSyncCallback(Callback):
    def __init__(self) -> None:
        super().__init__()
        self._clusters: list[NeuronCluster] = []
        self.membership = OptimizerMembership.empty()
        self._ddp_registered_param_ids: set[int] = set()
        self._fit_started = False
        self._fit_optimizers: list[Optimizer] | None = None
        self._optimizer_load_transaction = NeuronOptimizerLoadTransaction()
        self._named_layout = NeuronOptimizerNamedLayout()
        self._scheduler_reconciler = NeuronSchedulerCheckpointReconciler()
        self._checkpoint_scheduler_transaction = NeuronSchedulerMutationTransaction()
        self._checkpoint_sync_snapshot: MembershipSnapshot | None = None
        self._checkpoint_load_prepared = False
        self._pending_checkpoint: OptimizerCheckpoint | None = None
        self._optimizer_load_hook_handles: dict[int, RemovableHandle] = {}

    def setup(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        stage: str,
    ) -> None:
        if stage != "fit":
            return
        self.__clear_fit_state()
        self.__validate_dynamic_fit(trainer, pl_module)
        ConditionalDDPStrategyAdapter.configure(trainer.strategy)

    def __validate_dynamic_fit(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        optimizers: list[Optimizer] | None = None,
        clusters: list[NeuronCluster] | None = None,
    ) -> None:
        if not hasattr(pl_module, "automatic_optimization"):
            return
        if clusters is None:
            clusters = self.__find_neuron_clusters(pl_module)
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
        self.__validate_ddp_communication(strategy)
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
    def __validate_ddp_communication(strategy: object) -> None:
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

    def on_load_checkpoint(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        checkpoint: StateRecord,
    ) -> None:
        if not self.__is_fitting(trainer):
            return
        saved = OptimizerCheckpoint.read(checkpoint)
        if saved is None:
            return
        if (
            self._checkpoint_load_prepared
            and self._pending_checkpoint is not None
            and self._pending_checkpoint.optimizer_states is saved.optimizer_states
        ):
            return
        self.__rollback_optimizer_checkpoint_load()
        self._pending_checkpoint = saved
        optimizers = self._fit_optimizers
        if optimizers is None:
            return
        if optimizers != list(trainer.optimizers):
            raise RuntimeError(
                "Trainer optimizers changed after Neuron fit binding; "
                "begin a new fit before restoring a checkpoint."
            )
        self.__prepare_optimizer_checkpoint_load(
            trainer,
            pl_module,
            optimizers,
            saved,
            self.__find_neuron_clusters(pl_module),
        )

    @staticmethod
    def __is_fitting(trainer: Trainer) -> bool:
        trainer_function = getattr(getattr(trainer, "state", None), "fn", None)
        return trainer_function is None or trainer_function == TrainerFn.FITTING

    def __find_neuron_clusters(self, module: nn.Module) -> list[NeuronCluster]:
        from emperor.neuron._cluster.model import NeuronCluster

        return [child for child in module.modules() if isinstance(child, NeuronCluster)]

    def __prepare_optimizer_checkpoint_load(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        optimizers: list[Optimizer],
        saved: OptimizerCheckpoint,
        clusters: list[NeuronCluster],
    ) -> None:
        schedulers = self.__schedulers(trainer)
        self._optimizer_load_transaction.prepare_for_load(optimizers)
        self._checkpoint_scheduler_transaction.prepare(schedulers)
        self._checkpoint_sync_snapshot = MembershipSnapshot.capture(
            self.membership, self._clusters, clusters
        )
        try:
            self.__reconcile_membership(trainer, pl_module, optimizers, clusters)
            if saved.optimizer_states:
                self._named_layout.prepare_for_load(
                    pl_module,
                    optimizers,
                    saved.optimizer_states,
                    saved.require_layout(),
                )
            self._scheduler_reconciler.bind_checkpoint(
                schedulers, saved.scheduler_states, optimizers
            )
            if saved.optimizer_states:
                self.__register_optimizer_load_hooks(optimizers)
            else:
                for optimizer in optimizers:
                    self._optimizer_load_transaction.mark_optimizer_loaded(optimizer)
                    self._scheduler_reconciler.mark_optimizer_loaded(optimizer)
            self._checkpoint_load_prepared = True
        except BaseException:
            self.__rollback_optimizer_checkpoint_load()
            raise

    @staticmethod
    def __schedulers(trainer: Trainer) -> list[object]:
        return [
            config.scheduler
            for config in getattr(trainer, "lr_scheduler_configs", []) or []
        ]

    def __register_optimizer_load_hooks(
        self,
        optimizers: list[Optimizer],
    ) -> None:
        for optimizer in optimizers:
            optimizer_id = id(optimizer)
            if optimizer_id in self._optimizer_load_hook_handles:
                continue
            self._optimizer_load_hook_handles[optimizer_id] = (
                optimizer.register_load_state_dict_post_hook(
                    self.__complete_loaded_optimizer
                )
            )

    def __complete_loaded_optimizer(self, optimizer: Optimizer) -> None:
        self._named_layout.complete_optimizer_load(optimizer)
        self._scheduler_reconciler.mark_optimizer_loaded(optimizer)
        self._optimizer_load_transaction.mark_optimizer_loaded(optimizer)
        handle = self._optimizer_load_hook_handles.pop(id(optimizer))
        handle.remove()

    def __remove_optimizer_load_hooks(self) -> None:
        for handle in self._optimizer_load_hook_handles.values():
            handle.remove()
        self._optimizer_load_hook_handles.clear()

    def __rollback_optimizer_checkpoint_load(self) -> None:
        self.__remove_optimizer_load_hooks()
        self._scheduler_reconciler.clear()
        self._named_layout.clear()
        self._optimizer_load_transaction.clear()
        self._checkpoint_scheduler_transaction.clear()
        if self._checkpoint_sync_snapshot is not None:
            self.membership, self._clusters = self._checkpoint_sync_snapshot.restore()
        self._checkpoint_sync_snapshot = None
        self._checkpoint_load_prepared = False

    def on_save_checkpoint(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        checkpoint: StateRecord,
    ) -> None:
        saved_optimizer_states = checkpoint.get("optimizer_states")
        optimizers = list(trainer.optimizers)
        if (
            not OptimizerStateSchema.is_optimizer_state_sequence(saved_optimizer_states)
            or not optimizers
        ):
            return
        checkpoint[OPTIMIZER_LAYOUT_CHECKPOINT_KEY] = (
            NeuronOptimizerNamedLayout.capture(
                pl_module,
                optimizers,
                saved_optimizer_states,
                previous_names=self.membership.names_by_id,
            )
        )

    def on_fit_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        optimizers = list(trainer.optimizers)
        clusters = self.__find_neuron_clusters(pl_module)
        self.__validate_dynamic_fit(trainer, pl_module, optimizers, clusters)
        self.membership = OptimizerMembership.empty()
        self._fit_started = False
        self._clusters = clusters
        self._ddp_registered_param_ids.clear()
        self._fit_optimizers = optimizers
        if self._pending_checkpoint is not None:
            self.__prepare_optimizer_checkpoint_load(
                trainer,
                pl_module,
                optimizers,
                self._pending_checkpoint,
                clusters,
            )
        else:
            self.__reconcile_membership(trainer, pl_module, optimizers, clusters)
        self._fit_started = True

    def __commit_optimizer_checkpoint_load(self) -> None:
        if self._pending_checkpoint is not None and not self._checkpoint_load_prepared:
            raise RuntimeError(
                "Cannot commit a Neuron checkpoint before fit optimizers are ready."
            )
        self._optimizer_load_transaction.commit_loaded()
        self._scheduler_reconciler.commit_loaded()
        self._checkpoint_scheduler_transaction.commit()
        self._checkpoint_sync_snapshot = None
        self._checkpoint_load_prepared = False
        self._pending_checkpoint = None

    def on_train_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        self.__validate_dynamic_fit(trainer, pl_module, list(trainer.optimizers))
        self.__commit_optimizer_checkpoint_load()

    def on_train_batch_start(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        batch: object,
        batch_idx: int,
    ) -> None:
        self.__sync_if_membership_changed(trainer, pl_module)

    def on_before_zero_grad(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        optimizer: Optimizer,
    ) -> None:
        self.__sync_if_membership_changed(trainer, pl_module)

    def on_before_backward(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        loss: object,
    ) -> None:
        if hasattr(pl_module, "automatic_optimization") and any(
            cluster.growth_threshold is not None
            or cluster.pruning_threshold is not None
            for cluster in self._clusters
        ):
            self.__validate_ddp_communication(getattr(trainer, "strategy", None))
        self.__sync_if_membership_changed(trainer, pl_module)

    def __sync_if_membership_changed(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
    ) -> None:
        clusters = self._clusters or self.__find_neuron_clusters(pl_module)
        if self.membership.has_changed(clusters):
            self.sync_optimizers(trainer, pl_module)

    def on_train_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: object,
        batch: object,
        batch_idx: int,
    ) -> None:
        self.__sync_if_membership_changed(trainer, pl_module)

    def on_after_backward(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
    ) -> None:
        optimizers = list(trainer.optimizers)
        remaining_ids = self.membership.post_wrap_parameter_ids
        for index, optimizer in enumerate(optimizers, start=1):
            PostWrapGradientReducer.average(pl_module, optimizer, remaining_ids)
            if remaining_ids and index < len(optimizers):
                remaining_ids = remaining_ids.difference(
                    id(parameter)
                    for group in optimizer.param_groups
                    for parameter in group["params"]
                )

    def on_fit_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        self.__clear_fit_state()

    def __clear_fit_state(self) -> None:
        self.__rollback_optimizer_checkpoint_load()
        self._clusters.clear()
        self.membership = OptimizerMembership.empty()
        self._ddp_registered_param_ids.clear()
        self._fit_started = False
        self._fit_optimizers = None
        self._pending_checkpoint = None

    def on_exception(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        exception: BaseException,
    ) -> None:
        self.__clear_fit_state()

    def sync_optimizers(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
    ) -> None:
        optimizers = list(trainer.optimizers)
        if not optimizers:
            return
        # A site can contain a whole cluster. Rediscover only on synchronization,
        # keeping the unchanged batch hooks on their cached membership check.
        clusters = self.__find_neuron_clusters(pl_module)
        self.__reconcile_membership(trainer, pl_module, optimizers, clusters)

    def __reconcile_membership(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        optimizers: list[Optimizer],
        clusters: list[NeuronCluster],
    ) -> None:
        starting_fit = self._fit_optimizers is not None and not self._fit_started
        if not optimizers or not clusters:
            if starting_fit:
                self.__record_wrapped_parameters(pl_module.parameters())
            return

        changes = OptimizerMembershipChange(
            self.membership,
            pl_module,
            clusters,
            optimizers,
            self._ddp_registered_param_ids if self._fit_started else None,
        )
        if starting_fit:
            self.__record_wrapped_parameters(changes.parameters_by_name.values())
        group_changes = changes.plan_group_changes()
        schedulers = self.__schedulers(trainer)
        optimizer_transaction = NeuronOptimizerLoadTransaction()
        optimizer_transaction.prepare_for_load(optimizers)
        scheduler_transaction = NeuronSchedulerMutationTransaction()
        scheduler_transaction.prepare(schedulers)
        try:
            self.__apply_group_changes(group_changes, schedulers)
            membership = changes.assign_new_parameters()
        except BaseException:
            scheduler_transaction.clear()
            optimizer_transaction.clear()
            raise
        scheduler_transaction.commit()
        optimizer_transaction.commit()
        self.membership = membership
        if self._fit_optimizers is not None:
            self._clusters = clusters

    def __record_wrapped_parameters(self, parameters: Iterable[nn.Parameter]) -> None:
        # A later site can reuse a weight already wrapped on the host.
        self._ddp_registered_param_ids = {
            id(parameter) for parameter in parameters if parameter.requires_grad
        }

    @staticmethod
    def __apply_group_changes(
        changes: list[OptimizerGroupChange], schedulers: list[object]
    ) -> None:
        removals = [
            SchedulerGroupRemoval.plan(
                scheduler,
                change.removed_indices,
                previous_group_count=len(change.groups),
            )
            for change in changes
            if change.removed_indices
            for scheduler in schedulers
            if getattr(scheduler, "optimizer", None) is change.optimizer
        ]
        for change in changes:
            change.apply()
        for removal in removals:
            removal.apply()
