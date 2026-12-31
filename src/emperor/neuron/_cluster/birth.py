from __future__ import annotations

from collections.abc import Generator
from contextlib import AbstractContextManager, contextmanager
from typing import TYPE_CHECKING, Protocol, cast

import torch
from torch import Tensor

from emperor.neuron._cluster.counters import GrowthCounters
from emperor.neuron._validation.growth import NeuronBirthValidator

if TYPE_CHECKING:
    from emperor.neuron._cluster.model import NeuronCluster
    from emperor.neuron._neuron.core import Neuron

    class _RandomState(Protocol):
        def fork_rng(self, *, devices: list[int]) -> AbstractContextManager[None]: ...
        def manual_seed(self, seed: int) -> object: ...


class NeuronBirth:
    VALIDATOR = NeuronBirthValidator

    def __init__(self, owner: NeuronCluster) -> None:
        self.__owner = owner

    @staticmethod
    @contextmanager
    def isolated_initialization(seed: int | None = None) -> Generator[None, None, None]:
        devices = (
            list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        )
        random = cast("_RandomState", torch.random)
        with random.fork_rng(devices=devices):
            if seed is not None:
                random.manual_seed(seed)
            yield

    def initialize(
        self,
        x: int,
        y: int,
        z: int,
        parent_neuron: Neuron,
    ) -> Neuron:
        if not GrowthCounters.is_distributed():
            return self.__initialize_grown_neuron(x, y, z, parent_neuron)

        shared_seed = self.__broadcast_growth_seed_from_first_rank()
        with self.isolated_initialization(shared_seed):
            return self.__initialize_grown_neuron(x, y, z, parent_neuron)

    def __initialize_grown_neuron(
        self,
        x: int,
        y: int,
        z: int,
        parent_neuron: Neuron,
    ) -> Neuron:
        grown_neuron = self.__owner.initialize_neuron(
            x,
            y,
            z,
            runtime_template=parent_neuron,
        )
        if not self.__owner.mitosis_initialization_flag:
            return grown_neuron
        return self.copy_and_perturb_parent_parameters(grown_neuron, parent_neuron)

    def copy_and_perturb_parent_parameters(
        self,
        grown_neuron: Neuron,
        parent_neuron: Neuron,
    ) -> Neuron:
        # Matching names can have different meanings (and shapes) across regions.
        # Keep the new nucleus intact and still inherit the shared routing heads.
        excluded = ("student.",)
        if hasattr(parent_neuron, "active_identity") or getattr(
            grown_neuron, "nucleus_region_index", None
        ) != getattr(parent_neuron, "nucleus_region_index", None):
            # The compressor's scorer can use the nucleus's adaptive linear template.
            excluded += ("nucleus.", "sequence_compressor.")
        grown_parameters = {
            name: parameter
            for name, parameter in grown_neuron.named_parameters(remove_duplicate=False)
            if not name.startswith(excluded)
        }
        parent_parameters = {
            name: parameter
            for name, parameter in parent_neuron.named_parameters(
                remove_duplicate=False
            )
            if not name.startswith(excluded)
        }
        self.VALIDATOR.validate_parameter_roles(grown_parameters, parent_parameters)

        copied_sources_by_grown_parameter_id: dict[int, int] = {}
        with torch.no_grad():
            for parameter_name, grown_parameter in grown_parameters.items():
                parent_parameter = parent_parameters[parameter_name]
                grown_parameter_id = id(grown_parameter)
                existing_source_parameter_id = copied_sources_by_grown_parameter_id.get(
                    grown_parameter_id
                )
                if existing_source_parameter_id is not None:
                    self.VALIDATOR.validate_tied_parent_parameter(
                        existing_source_parameter_id, parent_parameter
                    )
                    continue
                grown_parameter.copy_(parent_parameter)
                self.__perturb_copied_parameter(grown_parameter, parent_parameter)
                copied_sources_by_grown_parameter_id[grown_parameter_id] = id(
                    parent_parameter
                )
        return grown_neuron

    @staticmethod
    def __perturb_copied_parameter(
        grown_parameter: Tensor,
        parent_parameter: Tensor,
    ) -> None:
        if grown_parameter.is_floating_point() or grown_parameter.is_complex():
            statistics_source_parameter = (
                parent_parameter
                if parent_parameter.dtype == torch.float64
                or parent_parameter.is_complex()
                else parent_parameter.float()
            )
            parameter_standard_deviation = statistics_source_parameter.std(correction=0)
            if parameter_standard_deviation > 1e-6:
                grown_parameter.add_(
                    torch.randn_like(grown_parameter)
                    * parameter_standard_deviation.to(grown_parameter.dtype)
                    * 0.01
                )

    def __broadcast_growth_seed_from_first_rank(self) -> int:
        shared_seed_container: list[int | None] = [None]
        if torch.distributed.get_rank() == 0:
            shared_seed_container[0] = int(
                torch.randint(
                    0,
                    torch.iinfo(torch.int64).max,
                    (1,),
                    dtype=torch.int64,
                ).item()
            )
        torch.distributed.broadcast_object_list(shared_seed_container, src=0)
        seed = shared_seed_container[0]
        assert seed is not None
        return seed
