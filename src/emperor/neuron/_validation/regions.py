import copy
import math
from dataclasses import replace
from typing import TYPE_CHECKING, cast

from emperor._validation import ConfigurationVisit
from emperor.neuron._neuron.validation import NeuronValidator
from emperor.neuron._options import (
    NeuronHaltingGranularityOptions,
    NeuronSequenceRoutingOptions,
)
from emperor.neuron._validation.common import NeuronValidationMixin

if TYPE_CHECKING:
    from torch import Tensor

    from emperor.neuron._cluster.model import NeuronCluster
    from emperor.neuron._config import (
        NeuronClusterConfig,
        NeuronConfig,
        NeuronEvolutionStage,
        NeuronRegionConfig,
        NucleusConfig,
    )
    from emperor.neuron._neuron.core import Neuron
    from emperor.neuron._nucleus import Nucleus
    from emperor.transformer.sequence_expansion import SequenceExpansionConfig


class RegionalValidationMixin(NeuronValidationMixin):
    """Validate processor templates, shared expansion and per-site policies."""

    NEURON_VALIDATOR = NeuronValidator

    @classmethod
    def validate_nucleus_attention(cls, nucleus: "NucleusConfig") -> None:
        """Check resolved attention templates before a site or candidate exists."""
        from emperor.attention import MultiHeadAttentionConfig

        for visit in ConfigurationVisit.walk(
            nucleus,
            "nucleus",
            stop_at=MultiHeadAttentionConfig,
            resolve_boundaries=False,
        ):
            attention = visit.config
            if isinstance(attention, MultiHeadAttentionConfig):
                cls.validate_child_config(attention.registry_owner(), attention)

    @classmethod
    def validate_neuron_template(cls, neuron_config: "NeuronConfig") -> None:
        from emperor.neuron._config import TerminalConfig

        terminal_config = neuron_config.terminal_config
        positions = ("x_axis_position", "y_axis_position", "z_axis_position")
        if isinstance(terminal_config, TerminalConfig) and not all(
            getattr(terminal_config, field_name) is not None for field_name in positions
        ):
            neuron_config = copy.deepcopy(neuron_config)
            assert neuron_config.terminal_config is not None
            for field_name in positions:
                if getattr(neuron_config.terminal_config, field_name) is None:
                    setattr(neuron_config.terminal_config, field_name, 0)
        # Cluster-owned growth runs before routing branches enter the Nucleus.
        # Validate precisely the same fixed-layout template each Neuron builds.
        if any(
            e.policy is not None
            for e in ConfigurationVisit.expansions(neuron_config.nucleus_config)
        ):
            neuron_config = copy.deepcopy(neuron_config)
            ConfigurationVisit.expansions(neuron_config.nucleus_config, claim=True)
        cls.NEURON_VALIDATOR.validate(neuron_config)

    @classmethod
    def validate_nucleus_regions(cls, cfg: "NeuronClusterConfig") -> None:
        from emperor.neuron._config import NeuronRegionConfig, NucleusConfig

        regions = cfg.nucleus_regions
        if regions is None:
            return
        if not isinstance(cast(object, regions), (tuple, list)):
            raise TypeError("nucleus_regions requires an ordered tuple or list.")
        assert cfg.neuron_config is not None
        if regions and cfg.neuron_config.nucleus_config is not None:
            cls.validate_nucleus_attention(cfg.neuron_config.nucleus_config)
        capacity = (
            cfg.x_axis_total_neurons,
            cfg.y_axis_total_neurons,
            cfg.z_axis_total_neurons,
        )
        for region in regions:
            if not isinstance(cast(object, region), NeuronRegionConfig):
                raise TypeError("nucleus_regions requires NeuronRegionConfig entries.")
            for corner in (region.minimum, region.maximum):
                if not isinstance(cast(object, corner), tuple) or len(corner) != 3:
                    raise TypeError("Region corners must be (x, y, z) tuples.")
                for coordinate in corner:
                    cls.validate_positive_integer("Region coordinate", coordinate)
            for low, high, limit in zip(
                region.minimum, region.maximum, capacity, strict=True
            ):
                assert limit is not None
                if low > high or high > limit:
                    raise ValueError(
                        "Region bounds must satisfy minimum <= maximum <= grid capacity."
                    )
            if not isinstance(cast(object, region.nucleus_config), NucleusConfig):
                raise TypeError("Each region requires a NucleusConfig.")
            template = replace(cfg.neuron_config, nucleus_config=region.nucleus_config)
            cls.validate_neuron_template(template)
            cls.__validate_region_layout(cfg, template)
            cls.validate_regional_updates(cfg, region)
            cls.validate_evolution(cfg, region)
            if region.student_after_batches is None and region.student_config is None:
                continue
            if region.student_after_batches is None or region.student_config is None:
                raise ValueError(
                    "Set student_after_batches and student_config together."
                )
            cls.validate_positive_integer(
                "student_after_batches", region.student_after_batches
            )
            if not isinstance(cast(object, region.student_config), NucleusConfig):
                raise TypeError("student_config requires a NucleusConfig.")
            target = replace(
                template,
                nucleus_config=region.student_config,
                sequence_compression_config=None,
            )
            cls.validate_neuron_template(target)
            cls.__validate_region_layout(cfg, target)

    @classmethod
    def validate_evolution(
        cls, cfg: "NeuronClusterConfig", region: "NeuronRegionConfig"
    ) -> None:
        from emperor.neuron._config import NeuronEvolutionStage, NucleusConfig

        stages = region.evolution_stages
        if stages is None:
            return
        if not isinstance(cast(object, stages), tuple):
            raise TypeError("evolution_stages must be an ordered tuple.")
        if not stages:
            return
        if (
            region.student_config is not None
            or region.student_after_batches is not None
        ):
            raise ValueError("Choose either evolution_stages or student_config.")
        if cfg.learning_config is not None:
            raise ValueError("Evolution requires ordinary end-to-end learning.")
        assert cfg.neuron_config is not None
        if any(
            declaration.policy is not None and declaration.policy.enabled
            for declaration in ConfigurationVisit.expansions(
                cfg.neuron_config.nucleus_config
            )
        ):
            raise ValueError(
                "Evolution does not support a scheduled cluster expansion."
            )
        previous = 0
        for stage in stages:
            if not isinstance(cast(object, stage), NeuronEvolutionStage):
                raise TypeError("Expected a NeuronEvolutionStage.")
            cls.validate_positive_integer("after_batches", stage.after_batches)
            if stage.after_batches <= previous:
                raise ValueError("Stage thresholds must be strictly increasing.")
            previous = stage.after_batches
            if stage.initialization not in ("fresh", "mean", "copy"):
                raise ValueError("initialization must be fresh, mean or copy.")
            if (
                type(stage.introduction_batches) is not int
                or stage.introduction_batches < 0
            ):
                raise ValueError("introduction_batches requires a nonnegative integer.")
            if stage.initialization == "fresh" and stage.introduction_batches:
                raise ValueError(
                    "Gradual introduction requires mean or copy expansion."
                )
            if stage.imitation_batches is not None:
                cls.validate_positive_integer(
                    "imitation_batches", stage.imitation_batches
                )
            if stage.tolerance is not None and (
                type(stage.tolerance) not in (int, float)
                or not math.isfinite(stage.tolerance)
                or stage.tolerance < 0
            ):
                raise ValueError("tolerance requires a finite nonnegative number.")
            if not isinstance(cast(object, stage.nucleus_config), NucleusConfig):
                raise TypeError("A stage requires a NucleusConfig.")
            template = replace(
                cfg.neuron_config,
                nucleus_config=stage.nucleus_config,
                sequence_compression_config=None,
            )
            cls.validate_neuron_template(template)
            cls.__validate_region_layout(cfg, template)
            if region.train_attention_source_memory:
                cls.validate_regional_updates(
                    cfg, replace(region, nucleus_config=stage.nucleus_config)
                )

    @classmethod
    def validate_regional_updates(
        cls, cfg: "NeuronClusterConfig", region: "NeuronRegionConfig"
    ) -> None:
        detach = region.detach_frozen_output
        interval = region.update_interval_batches
        memory = region.train_attention_source_memory
        if detach is not None and type(detach) is not bool:
            raise TypeError("detach_frozen_output must be a bool.")
        if memory is not None and type(memory) is not bool:
            raise TypeError("train_attention_source_memory must be a bool.")
        if region.freeze_after_batches is None:
            if interval is not None or detach or memory:
                raise ValueError(
                    "Regional update options require freeze_after_batches."
                )
            return
        cls.validate_positive_integer(
            "freeze_after_batches", region.freeze_after_batches
        )
        if interval is not None:
            cls.validate_positive_integer("update_interval_batches", interval)
        if cfg.learning_config is not None:
            raise ValueError(
                "Regional freezing requires ordinary backpropagation without local learning."
            )
        if memory:
            from emperor.attention import AttentionSourceMemoryConfig

            if detach:
                raise ValueError(
                    "train_attention_source_memory is incompatible with detach_frozen_output."
                )
            # Check even unoccupied regions. A student or an axon memory cannot
            # satisfy the active nucleus's requirement.
            if not any(
                isinstance(
                    getattr(visit.config, "source_memory_config", None),
                    AttentionSourceMemoryConfig,
                )
                and getattr(visit.config, "source_memory_flag", True)
                for visit in ConfigurationVisit.walk(
                    region.nucleus_config, "nucleus", resolve_boundaries=False
                )
            ):
                raise ValueError(
                    "train_attention_source_memory requires enabled attention source "
                    "memory in the active nucleus."
                )

    @classmethod
    def __validate_region_layout(
        cls, cfg: "NeuronClusterConfig", template: "NeuronConfig"
    ) -> None:
        assert cfg.neuron_config is not None and template.nucleus_config is not None
        assert template.terminal_config is not None
        model = template.nucleus_config.model_config
        if getattr(model, "embedding_dim", None) not in (
            None,
            template.terminal_config.input_dim,
        ):
            raise ValueError("Region embedding_dim must match terminal input_dim.")
        cls.validate_nucleus_attention(template.nucleus_config)
        # A scheduled expansion happens before routing, once for the whole grid.
        default = ConfigurationVisit.expansions(cfg.neuron_config.nucleus_config)
        shared = default[0] if default and default[0].policy is not None else None
        declarations = ConfigurationVisit.expansions(template.nucleus_config)
        cls.__validate_token_positions(cfg, declarations)
        for declaration in declarations:
            if declaration.policy is not None and declaration != shared:
                raise ValueError(
                    "Region expansion must match the cluster expansion policy."
                )
        if shared is not None and shared.policy is not None and shared.policy.enabled:
            cls.__validate_expansion_input_gradient(template)

    @staticmethod
    def __validate_token_positions(
        cfg: "NeuronClusterConfig", declarations: list["SequenceExpansionConfig"]
    ) -> None:
        if cfg.halting_granularity is NeuronHaltingGranularityOptions.TOKEN and any(
            e.policy is None or e.policy.enabled for e in declarations
        ):
            raise ValueError(
                "TOKEN halting requires unchanged token positions. Disable sequence expansion."
            )

    @classmethod
    def validate_expansion(cls, cfg: "NeuronClusterConfig") -> None:
        from emperor.transformer.sequence_expansion import (
            ExpansionOwner,
            SequenceExpansion,
        )

        neuron = cfg.neuron_config
        assert neuron is not None
        declarations = ConfigurationVisit.expansions(neuron.nucleus_config)
        cls.__validate_token_positions(cfg, declarations)
        if not any(getattr(e, "policy", None) is not None for e in declarations):
            return
        expansion = declarations[0]
        if not expansion.policy or any(e != expansion for e in declarations):
            raise ValueError(
                "Use one shared expansion policy across all nucleus roles."
            )
        SequenceExpansion.VALIDATOR.validate_template(expansion)
        if expansion.policy.owner is ExpansionOwner.DISABLED:
            return
        if (
            expansion.policy.owner is not ExpansionOwner.NEURON
            or cfg.sequence_routing_mode is None
        ):
            raise ValueError(
                "Scheduled cluster expansion requires NEURON ownership and whole-sequence routing."
            )
        cls.__validate_expansion_input_gradient(neuron)
        visits = (
            (cfg.max_steps or 0) + 1
            if cfg.sequence_routing_mode is NeuronSequenceRoutingOptions.LEARNED
            else (cfg.x_axis_total_neurons or 1)
            * (cfg.y_axis_total_neurons or 1)
            * (cfg.z_axis_total_neurons or 1)
        )
        if expansion.policy.first > visits:
            raise ValueError("No eligible neuron expansion visit.")
        if (cfg.beam_width or 1) > 1 or cfg.learning_config or cfg.stopping_config:
            raise ValueError(
                "Neuron expansion requires a single route per example without local learning or fixed-grid convergence."
            )
        if (
            neuron.sequence_compression_config
            and neuron.sequence_compression_config.requires_fixed_sequence
        ):
            raise ValueError(
                "Neuron expansion requires variable-length sequence restoration."
            )

    @staticmethod
    def __validate_expansion_input_gradient(neuron: "NeuronConfig") -> None:
        """A residual shortcut cannot replace a trainable path through the nucleus."""
        from emperor.layers import (
            HierarchicalReasoningModelRecurrentConfig,
            RecurrentIterationSchedule,
            RecurrentLayerConfig,
            TinyRecursiveModelRecurrentConfig,
        )

        assert neuron.nucleus_config is not None
        stage = neuron.nucleus_config.model_config
        if type(stage) is RecurrentLayerConfig:
            if stage.reinject_original_hidden_flag:
                return
            bounds = RecurrentIterationSchedule.describe(stage)
            if bounds.untracked(bounds.maximum_iterations):
                raise ValueError(
                    "NEURON expansion needs a gradient through the recurrent input. "
                    "Set no_gradient_transition_count=0 or enable original input reinjection."
                )
        elif isinstance(
            stage,
            (
                TinyRecursiveModelRecurrentConfig,
                HierarchicalReasoningModelRecurrentConfig,
            ),
        ):
            # Only fast/low updates read the fixed input. At the smallest
            # active depth the gradient suffix must still contain one such update.
            bounds = RecurrentIterationSchedule.describe(stage)
            initial = bounds.initial_iterations * bounds.transitions_per_iteration
            if initial - bounds.untracked(initial) < 2:
                raise ValueError(
                    "NEURON expansion needs a gradient through a fast or low update "
                    "and the completed answer. Set no_gradient_transition_count=0 "
                    "or track at least two transitions."
                )

    @staticmethod
    def validate_imitation_progress(
        site: "Neuron", stage: "NeuronEvolutionStage"
    ) -> None:
        if (
            stage.imitation_batches is not None
            and int(site.imitation_steps) < stage.imitation_batches
        ):
            raise RuntimeError("The required imitation steps have not completed.")

    @staticmethod
    def validate_imitation_tolerance(error: "Tensor", tolerance: float) -> None:
        if not float(error) <= tolerance:
            raise ValueError("Held-out student error exceeds the configured tolerance.")

    @classmethod
    def validate_replacement_template(
        cls, cfg: "NeuronClusterConfig", config: "NucleusConfig"
    ) -> None:
        from emperor.neuron._config import NucleusConfig

        if not isinstance(cast(object, config), NucleusConfig):
            raise TypeError("Register a NucleusConfig for checkpoint restoration.")
        assert cfg.neuron_config is not None
        target = replace(
            cfg.neuron_config, nucleus_config=config, sequence_compression_config=None
        )
        cls.validate_neuron_template(target)
        cls.__validate_region_layout(cfg, target)

    @classmethod
    def validate_cluster_replacement(
        cls,
        owner: "NeuronCluster",
        site: "Neuron",
        candidate: "Nucleus",
        region: "NeuronRegionConfig | None",
        promoting: bool,
    ) -> None:
        from emperor.neuron._nucleus import Nucleus

        if not isinstance(cast(object, candidate), Nucleus):
            raise TypeError("Replacement requires a Nucleus.")
        if owner.processor_batch_multiplier > 1 and not (
            promoting and site.student_requires_preparation
        ):
            raise ValueError(
                "Beam routing requires a configured student built with the cluster batch capacity."
            )
        if site.student_requires_preparation and not promoting:
            raise ValueError("Use the configured capacity stages for this site.")
        if owner.sequence_expansion is not None:
            raise ValueError(
                "Replacement does not support a scheduled cluster expansion."
            )
        cls.validate_replacement_template(owner.cfg, candidate.cfg)
        if region and region.train_attention_source_memory:
            cls.validate_regional_updates(
                owner.cfg, replace(region, nucleus_config=candidate.cfg)
            )

    @staticmethod
    def validate_stage_growth(site: "Neuron", candidate: "Nucleus") -> None:
        # A family-independent capacity bound. Parameter count says nothing
        # about throughput, reasoning quality, or the usefulness of this stage.
        current = sum(p.numel() for p in site.nucleus.parameters())
        proposed = sum(p.numel() for p in candidate.parameters())
        if proposed <= current:
            raise ValueError(
                "A capacity stage requires a larger nucleus with more registered parameters."
            )
