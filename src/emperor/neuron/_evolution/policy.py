from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch.optim import Optimizer

from emperor.neuron._cluster.birth import NeuronBirth
from emperor.neuron._cluster.validation import NeuronClusterValidator
from emperor.neuron._config import NeuronClusterConfig, NeuronEvolutionStage
from emperor.neuron._evolution.boundary import NucleusRegistration
from emperor.neuron._evolution.promotion import NucleusPromotion
from emperor.neuron._learning.batch import LocalLearningBatch

if TYPE_CHECKING:
    from torch import Tensor

    from emperor.neuron._cluster.model import NeuronCluster
    from emperor.neuron._config import NeuronRegionConfig
    from emperor.neuron._neuron.core import Neuron, SequenceState
    from emperor.neuron._nucleus import Nucleus


class EvolutionPolicy:
    """The cluster supplies immutable targets. Progress belongs to the site."""

    VALIDATOR = NeuronClusterValidator

    def __init__(self, owner: NeuronCluster, site: Neuron) -> None:
        self.owner = owner
        self.site = site
        self.region = owner.usage_region(site)

    @staticmethod
    def stages(region: NeuronRegionConfig | None) -> tuple[NeuronEvolutionStage, ...]:
        if region is None:
            return ()
        if region.evolution_stages:
            return region.evolution_stages
        if region.student_config is not None:
            assert region.student_after_batches is not None
            return (
                NeuronEvolutionStage(
                    region.student_after_batches, region.student_config
                ),
            )
        return ()

    @classmethod
    def initialize(cls, site: Neuron, region: NeuronRegionConfig) -> None:
        site.student_requires_preparation = bool(cls.stages(region))
        site.register_buffer("processed_batches", site.batch_counter.new_zeros(()))
        if region.freeze_after_batches is not None:
            site.register_buffer(
                "updates_resumed", site.batch_counter.new_zeros((), dtype=torch.bool)
            )
        if region.evolution_stages:
            for name in (
                "evolution_stage",
                "imitation_steps",
                "student_experts",
                "introduced_experts",
                "introduction_progress",
            ):
                site.register_buffer(name, site.batch_counter.new_zeros(()))

    def next_stage(self) -> NeuronEvolutionStage | None:
        stages = self.stages(self.region)
        if not stages:
            return None
        index = int(getattr(self.site, "evolution_stage", 0))
        return stages[index] if index < len(stages) else None

    def prepare(self) -> Nucleus | None:
        site = self.site
        stage = self.next_stage()
        if stage is None or site.student is not None:
            return None
        self.VALIDATOR.validate_usage_boundary(site.boundary.busy)
        LocalLearningBatch.require_closed(self.owner)
        if int(site.processed_batches) < stage.after_batches:
            return None
        with NeuronBirth.isolated_initialization(), site.boundary.processing():
            student = site.build_student(stage.nucleus_config)
            if self.region and self.region.evolution_stages:
                self.VALIDATOR.validate_stage_growth(site, student)
            old_experts = 0
            if stage.initialization != "fresh":
                from emperor.experts import SoftExpertExpansion

                old_experts = SoftExpertExpansion.initialize(
                    site.nucleus,
                    student,
                    copy_from=0 if stage.initialization == "copy" else None,
                )
                if stage.introduction_batches:
                    SoftExpertExpansion.set_contribution(
                        student, old_experts, 1.0 / stage.introduction_batches
                    )
            self.owner.reserve_processor_capacity(student)
            NucleusRegistration.attach(site, student)
            if hasattr(site, "student_experts"):
                site.student_experts.fill_(old_experts)
        return student

    def discard(self, student_optimizer: Optimizer | None) -> None:
        site = self.site
        site.VALIDATOR.validate_change_boundary(site, clustered=True)
        NucleusPromotion.discard(site, student_optimizer=student_optimizer)
        self.__reset_student()

    def __reset_student(self) -> None:
        if hasattr(self.site, "imitation_steps"):
            self.site.imitation_steps.zero_()
            self.site.student_experts.zero_()

    def replace(
        self,
        candidate: Nucleus,
        *,
        probe: Tensor | SequenceState,
        optimizers: tuple[Optimizer, ...],
        schedulers: tuple[object, ...],
        promoting: bool = False,
        student_optimizer: Optimizer | None = None,
    ) -> Nucleus:
        site = self.site
        site.VALIDATOR.validate_change_boundary(site, clustered=True)
        LocalLearningBatch.require_closed(self.owner)
        self.VALIDATOR.validate_cluster_replacement(
            self.owner, site, candidate, self.region, promoting
        )
        stage = self.next_stage() if promoting else None
        if stage is not None:
            self.VALIDATOR.validate_imitation_progress(site, stage)
            if stage.tolerance is not None:
                self.VALIDATOR.validate_imitation_tolerance(
                    site.evaluate_student(probe), stage.tolerance
                )
        identity = NeuronClusterConfig.architecture_identity(candidate.cfg)
        digest = site.batch_counter.new_tensor(list(identity), dtype=torch.uint8)
        progress = {"active_identity": digest}
        if stage is not None:
            progress["evolution_stage"] = site.batch_counter.new_tensor(
                int(getattr(site, "evolution_stage", 0)) + 1
            )
            if hasattr(site, "introduction_progress"):
                progress["introduced_experts"] = site.student_experts.clone()
                for key in (
                    "introduction_progress",
                    "imitation_steps",
                    "student_experts",
                ):
                    progress[key] = site.batch_counter.new_zeros(())
        with site.boundary.processing():
            retired = NucleusPromotion.replace(
                site,
                candidate,
                probe=probe,
                optimizers=optimizers,
                schedulers=schedulers,
                promoting=promoting,
                student_optimizer=student_optimizer,
                progress=progress,
            )
        if stage is not None:
            site.advance_experts = None
            site.introduction_length = (
                stage.introduction_batches if stage.introduction_batches > 1 else 0
            )
        return retired

    @staticmethod
    def advance_introduction(site: Neuron) -> None:
        from emperor.experts import SoftExpertExpansion

        if site.advance_experts is None:
            site.advance_experts = SoftExpertExpansion.bind_contribution(
                site.nucleus, int(site.introduced_experts)
            )
        progress = int(site.introduction_progress) + 2
        length = site.introduction_length
        site.advance_experts(min(progress / length, 1.0))
        site.introduction_progress.add_(1)
        if progress >= length:
            site.introduction_length = 0
            site.advance_experts = None
