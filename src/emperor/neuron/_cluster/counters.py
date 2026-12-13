from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, cast

import torch
from torch import Tensor

from emperor.neuron._cluster.routing.state import IndexRows
from emperor.nn import ForwardScheduleCounterOptions

if TYPE_CHECKING:
    from emperor.neuron._cluster.model import NeuronCluster

    class _CounterCollectives(Protocol):
        def all_reduce(
            self, tensor: Tensor, *, op: torch.distributed.ReduceOp.RedOpType
        ) -> None: ...


_collectives = cast("_CounterCollectives", torch.distributed)


@dataclass(frozen=True)
class GrowthCounterBaseline:
    neuron_names: tuple[str, ...]
    batch_counters: Tensor
    escape_counts: Tensor | None
    maturity_counters: Tensor | None = None


class GrowthCounters:
    """Track a single forward's contributions without counting shared history twice."""

    def __init__(self, owner: NeuronCluster) -> None:
        self.__owner = owner

    @staticmethod
    def is_distributed() -> bool:
        return torch.distributed.is_available() and torch.distributed.is_initialized()

    def capture_growth_counter_baseline(self) -> GrowthCounterBaseline | None:
        if self.__owner.growth_threshold is None:
            return None
        neuron_names = tuple(sorted(self.__owner.cluster.keys()))
        return GrowthCounterBaseline(
            neuron_names=neuron_names,
            batch_counters=torch.stack(
                [self.__owner.cluster[name].batch_counter for name in neuron_names]
            ),
            escape_counts=(
                None
                if self.__owner.escape_counts is None
                else self.__owner.escape_counts.clone()
            ),
            maturity_counters=(
                self.__stack_maturity_counters(neuron_names)
                if self.__owner.growth_local_maturity_flag and self.is_distributed()
                else None
            ),
        )

    def __stack_maturity_counters(self, neuron_names: tuple[str, ...]) -> Tensor:
        counters: list[Tensor] = []
        for name in neuron_names:
            neuron = self.__owner.cluster[name]
            calls = neuron.routed_training_calls
            schedule = neuron.nucleus.processing_iteration_schedule
            progress = (
                calls.new_zeros(())
                if schedule is None
                else schedule.schedule.value(
                    ForwardScheduleCounterOptions.FORWARD_CALL_PROGRESS
                )
            )
            counters.append(torch.stack((calls, progress)))
        return torch.stack(counters)

    def synchronize_maturity(self, baseline: GrowthCounterBaseline | None) -> None:
        if not self.is_distributed():
            return
        names = tuple(sorted(self.__owner.cluster.keys()))
        if (
            baseline is None
            or baseline.maturity_counters is None
            or baseline.neuron_names != names
        ):
            raise RuntimeError(
                "Distributed Neuron maturity requires a matching forward baseline."
            )
        local_counters = self.__stack_maturity_counters(names)
        # Ranks start the forward from the same maturity and warmup progress.
        global_deltas = local_counters - baseline.maturity_counters
        _collectives.all_reduce(global_deltas, op=torch.distributed.ReduceOp.SUM)
        global_calls = baseline.maturity_counters[:, 0] + global_deltas[:, 0]
        remote_progress = cast(
            IndexRows[list[int]],
            (
                global_deltas[:, 1]
                + baseline.maturity_counters[:, 1]
                - local_counters[:, 1]
            ),
        ).tolist()
        for name, calls, progress in zip(
            names, global_calls, remote_progress, strict=True
        ):
            neuron = self.__owner.cluster[name]
            neuron.routed_training_calls.copy_(calls)
            if progress > 0:
                schedule = neuron.nucleus.processing_iteration_schedule
                assert schedule is not None
                schedule.record_successful_forward(progress)

    def synchronize_batches(
        self,
        growth_counter_baseline: GrowthCounterBaseline | None,
    ) -> dict[str, int]:
        sorted_neuron_names = tuple(sorted(self.__owner.cluster.keys()))
        stacked_batch_counters = torch.stack(
            [
                self.__owner.cluster[neuron_name].batch_counter
                for neuron_name in sorted_neuron_names
            ]
        )
        if self.is_distributed():
            stacked_batch_counters = self.__distributed_sum_since_baseline(
                stacked_batch_counters,
                self.__batch_counter_baseline(
                    growth_counter_baseline,
                    sorted_neuron_names,
                ),
            )
            _collectives.all_reduce(
                stacked_batch_counters,
                op=torch.distributed.ReduceOp.SUM,
            )
            for neuron_name, counter in zip(
                sorted_neuron_names,
                stacked_batch_counters,
                strict=True,
            ):
                self.__owner.cluster[neuron_name].batch_counter.copy_(counter)
        return {
            neuron_name: int(counter.item())
            for neuron_name, counter in zip(
                sorted_neuron_names,
                stacked_batch_counters,
                strict=True,
            )
        }

    def __distributed_sum_since_baseline(
        self,
        current_counters: Tensor,
        counter_baseline: Tensor | None,
    ) -> Tensor:
        if counter_baseline is None:
            return current_counters.clone()
        rank_counter_contribution = current_counters - counter_baseline
        if torch.distributed.get_rank() == 0:
            rank_counter_contribution.add_(counter_baseline)
        return rank_counter_contribution

    def __batch_counter_baseline(
        self,
        growth_counter_baseline: GrowthCounterBaseline | None,
        neuron_names: tuple[str, ...],
    ) -> Tensor | None:
        if not self.__owner.growth_counters_are_global:
            return None
        if (
            growth_counter_baseline is None
            or growth_counter_baseline.neuron_names != neuron_names
        ):
            raise RuntimeError(
                "Distributed Neuron growth topology changed during a forward pass."
            )
        return growth_counter_baseline.batch_counters

    def synchronize_escapes(
        self,
        growth_counter_baseline: GrowthCounterBaseline | None,
    ) -> Tensor | None:
        if self.__owner.escape_counts is None:
            return None
        if not self.is_distributed():
            return self.__owner.escape_counts
        escape_count_baseline = None
        if self.__owner.growth_counters_are_global:
            if (
                growth_counter_baseline is None
                or growth_counter_baseline.escape_counts is None
            ):
                raise RuntimeError(
                    "Distributed Neuron escape-count state changed during a "
                    "forward pass."
                )
            escape_count_baseline = growth_counter_baseline.escape_counts
        synchronized_escape_counts = self.__distributed_sum_since_baseline(
            self.__owner.escape_counts,
            escape_count_baseline,
        )
        _collectives.all_reduce(
            synchronized_escape_counts,
            op=torch.distributed.ReduceOp.SUM,
        )
        self.__owner.escape_counts.copy_(synchronized_escape_counts)
        return synchronized_escape_counts

    def synchronize_atrophy(self) -> dict[str, int]:
        sorted_neuron_names = sorted(self.__owner.cluster.keys())
        stacked_atrophy_counters = torch.stack(
            [
                self.__owner.cluster[neuron_name].atrophy_counter
                for neuron_name in sorted_neuron_names
            ]
        )
        if self.is_distributed():
            _collectives.all_reduce(
                stacked_atrophy_counters,
                op=torch.distributed.ReduceOp.MIN,
            )
            for neuron_name, counter in zip(
                sorted_neuron_names,
                stacked_atrophy_counters,
                strict=True,
            ):
                self.__owner.cluster[neuron_name].atrophy_counter.copy_(counter)
        return {
            neuron_name: int(counter.item())
            for neuron_name, counter in zip(
                sorted_neuron_names,
                stacked_atrophy_counters,
                strict=True,
            )
        }
