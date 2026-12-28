from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

from model_runtime.inspection.errors import InspectionError

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from emperor.config import ConfigBase
    from emperor.layers import (
        EvolvingGraphRecurrentConfig,
        LatentTreeRecurrentConfig,
        RecurrentLayerConfig,
    )
    from model_runtime.packages import InspectionConstructionLimits


@dataclass(frozen=True)
class ReasoningEstimate:
    limits: InspectionConstructionLimits
    effective: Mapping[str, int | float]
    block_estimate: Callable[[ConfigBase, int], int]
    width: int
    prefix: str
    sites: int
    backbone_estimate: int
    smooth: bool

    def _size(self, key: str, default: int = 1) -> int:
        return int(self.effective.get(key, default))

    def _bound(self, field: str, size: int | None, maximum: int) -> int:
        if type(size) is not int or not 1 <= size <= maximum:
            raise InspectionError(
                f"Reasoning {field} must be a positive integer no larger than {maximum}, got {size}."
            )
        return size

    def _calls(self, inner: int, maximum: int | None = None, extra: int = 0) -> None:
        outer = self._size(self.prefix + "MAX_STEPS")
        if self.smooth and self._size(self.prefix + "INITIAL_ITERATIONS") < outer:
            tracked = self._size(self.prefix + "GRADIENT_TRANSITION_COUNT", 0)
            outer += max(0, tracked - 1)
        limit = self.limits.maximum_recurrent_steps
        if maximum is not None:
            limit = min(limit, maximum)
        self._bound("transition calls", outer * inner + extra, limit)

    def _role(self, role: ConfigBase | None, inputs: int, outputs: int) -> int:
        if role is None:
            return (inputs + 1) * outputs
        return self.block_estimate(role, max(inputs, outputs))

    def total(self, config: RecurrentLayerConfig) -> int:
        from emperor.layers import (
            AppendOnlyThoughtRecurrentConfig,
            CallStackRecurrentConfig,
            DenoisedBlocksRecurrentConfig,
            EnergyDescentRecurrentConfig,
            EvolvingGraphRecurrentConfig,
            FlowReasoningRecurrentConfig,
            GlobalWorkspaceRecurrentConfig,
            GuidedParticlesRecurrentConfig,
            LatentProgramRecurrentConfig,
            LatentTreeRecurrentConfig,
            PredictiveCorrectionRecurrentConfig,
            SegmentMemoryRecurrentConfig,
            SynchronyRecurrentConfig,
        )

        config = config.with_defaults()
        width = self.width
        batch = self._size("BATCH_SIZE")
        length = self.sites
        estimate = 0
        if config.block_config is not None:
            estimate += self.block_estimate(config.block_config, width)
        self._calls(1)
        if isinstance(config, GlobalWorkspaceRecurrentConfig):
            slots = self._bound(
                "workspace_slots",
                config.workspace_slots,
                self.limits.maximum_sequence_length,
            )
            self._bound(
                "workspace_slots elements",
                batch * max(width, length) * slots,
                min(
                    self.limits.maximum_parameter_estimate,
                    cast(int, config.max_workspace_elements),
                ),
            )
            estimate += slots * width
            estimate += 3 * self._role(config.write_config, width, width)
            estimate += 3 * self._role(config.read_config, width, width)
            if config.gated_workspace_flag:
                estimate += 3 * self._role(config.gate_projection_config, width, width)
        elif isinstance(config, EnergyDescentRecurrentConfig):
            estimate += self._role(config.energy_head_config, width, 1)
            if config.energy_head_config is None:
                estimate += width * (width + 1)
        elif isinstance(config, FlowReasoningRecurrentConfig):
            self._calls(
                cast(int, config.belief_updates_per_interval),
                config.max_denoiser_calls,
            )
            classes = self._size("OUTPUT_DIM", self._size("VOCAB_SIZE"))
            if config.solution_classes is not None:
                classes = max(classes, config.solution_classes)
            self._bound(
                "solution field elements",
                max(batch * length, width) * classes,
                min(
                    self.limits.maximum_parameter_estimate,
                    cast(int, config.max_solution_elements),
                ),
            )
            estimate += self._role(config.field_projection_config, classes, width)
            estimate += self._role(config.belief_projection_config, classes, width)
            estimate += self._role(config.time_projection_config, 1, width)
        elif isinstance(config, EvolvingGraphRecurrentConfig):
            estimate += self._graph(config, batch, length)
        elif isinstance(config, GuidedParticlesRecurrentConfig):
            particles = cast(int, config.particle_count)
            self._calls(
                particles * (cast(int, config.latent_updates_per_answer) + 1),
                config.max_proposal_calls,
            )
            self._bound(
                "particle population elements",
                2 * batch * particles * length * width,
                min(
                    self.limits.maximum_parameter_estimate,
                    cast(int, config.max_particle_elements),
                ),
            )
            estimate += self._role(config.guide_config, width, 1)
        elif isinstance(config, SynchronyRecurrentConfig):
            action = (
                config.action_neurons
                if config.action_neurons is not None
                else min(4, max(1, width // 2))
            )
            answer = (
                config.output_neurons
                if config.output_neurons is not None
                else min(4, max(1, width // 2))
            )
            action_pairs = action * (action + 1) // 2
            answer_pairs = answer * (answer + 1) // 2
            history_length = cast(int, config.history_length)
            hidden = config.neuron_hidden_dim or 1
            peak = max(
                length + 1,
                action_pairs,
                answer_pairs,
                2 * width * hidden,
                width * history_length,
            )
            self._bound(
                "synchrony elements",
                max(
                    batch * length * peak,
                    2 * width * width,
                    2 * width * hidden * history_length,
                    width * max(action_pairs, answer_pairs),
                ),
                cast(int, config.max_synchrony_elements),
            )
            estimate += action_pairs + answer_pairs
            estimate += width * (1 + history_length) * (1 + 2 * hidden)
            if config.neuron_hidden_dim is not None:
                estimate += 2 * width * (hidden + 1)
            estimate += self._role(config.query_config, action_pairs, width)
            estimate += 2 * self._role(config.observation_config, width, width)
            estimate += self._role(config.synapse_input_config, 2 * width, width)
            estimate += self._role(config.readout_config, answer_pairs, width)
        elif isinstance(config, AppendOnlyThoughtRecurrentConfig):
            thoughts = self._size(self.prefix + "MAX_STEPS")
            self._calls(length, config.max_prefix_calls, extra=length)
            self._bound(
                "private prefix tokens",
                length + thoughts + 2,
                min(
                    cast(int, config.max_prefix_tokens),
                    self.limits.maximum_sequence_length,
                ),
            )
            self._bound(
                "thought elements",
                batch * length * width * thoughts,
                min(
                    cast(int, config.max_thought_elements),
                    self.limits.maximum_parameter_estimate,
                ),
            )
            estimate += (thoughts + 4) * width
        elif isinstance(config, DenoisedBlocksRecurrentConfig):
            self._calls(
                cast(int, config.intervals_per_block),
                config.max_denoiser_calls,
            )
            blocks = self._size(self.prefix + "MAX_STEPS")
            dim = (
                width
                if config.latent_dim is None
                else self._bound(
                    "latent_dim",
                    config.latent_dim,
                    self.limits.maximum_hidden_dimension,
                )
            )
            slots = self._bound(
                "block_slots",
                config.block_slots,
                self.limits.maximum_sequence_length,
            )
            history = slots * blocks
            self._bound(
                "denoised block elements",
                max(
                    batch * max(length, history) * max(width, dim),
                    batch * max(slots, dim) * (length + history),
                    batch * length * history,
                    width * dim,
                ),
                min(
                    self.limits.maximum_parameter_estimate,
                    cast(int, config.max_block_elements),
                ),
            )
            estimate += (1 + int(bool(config.variational_codec_flag))) * self._role(
                config.codec_encoder_config, width, dim
            )
            estimate += self._role(config.codec_decoder_config, dim, width)
            estimate += self._role(config.velocity_config, width, dim)
            estimate += self._role(config.time_projection_config, 1, dim)
            estimate += dim * (slots + blocks)
        elif isinstance(config, LatentTreeRecurrentConfig):
            estimate += self._tree(config, batch, length)
        elif isinstance(config, PredictiveCorrectionRecurrentConfig):
            self._calls(2, extra=2)
            self._bound(
                "level elements",
                max(width * width, batch * length * width),
                min(
                    cast(int, config.max_level_elements),
                    self.limits.maximum_parameter_estimate,
                ),
            )
            upper = config.upper_block_config or config.block_config
            estimate += (
                self.backbone_estimate
                if upper is None
                else self.block_estimate(upper, width)
            )
            estimate += self._role(config.lower_predictor_config, width, width)
            estimate += self._role(config.upper_predictor_config, width, width)
        elif isinstance(config, LatentProgramRecurrentConfig):
            self._calls(1, extra=2)
            classes = self._size("OUTPUT_DIM")
            if config.num_classes is not None and config.num_classes != classes:
                raise InspectionError(
                    "num_classes must match the package output dimension."
                )
            self._bound(
                "episode elements for one support pair per task",
                max(
                    width * (width + classes),
                    batch * max(self._size("INPUT_DIM"), width + classes),
                ),
                cast(int, config.max_episode_elements),
            )
            estimate += self._role(config.pair_encoder_config, width + classes, width)
            if config.pair_encoder_config is None:
                estimate += width * (width + 1)
        elif isinstance(config, CallStackRecurrentConfig):
            frame = width * batch * (1 if config.pooled_frames_flag else length)
            self._bound(
                "stack elements",
                max(
                    width * max(width, 4),
                    (cast(int, config.max_stack_depth) + 1) * frame,
                ),
                min(
                    cast(int, config.max_stack_elements),
                    self.limits.maximum_parameter_estimate,
                ),
            )
            estimate += self._role(config.frame_config, width, width)
            estimate += self._role(config.controller_config, width, 4)
            if config.actuator_config is not None:
                estimate += self._role(config.actuator_config, width, width)
        elif isinstance(config, SegmentMemoryRecurrentConfig):
            memory_slots = cast(int, config.memory_slots)
            max_tokens = cast(int, config.max_segment_tokens)
            size = self._bound(
                "segment_length",
                config.segment_length,
                max_tokens,
            )
            self._bound(
                "augmented segment",
                size + 2 * memory_slots,
                min(
                    max_tokens,
                    self.limits.maximum_sequence_length,
                ),
            )
            count = self._bound(
                "segment count",
                (length + size - 1) // size,
                cast(int, config.max_segments),
            )
            self._calls(count)
            estimate += width * memory_slots
        return estimate

    def _tree(self, config: LatentTreeRecurrentConfig, batch: int, length: int) -> int:
        width = self.width
        limit = self.limits.maximum_recurrent_steps
        max_nodes = cast(int, config.max_tree_nodes)
        actions = self._bound(
            "action_count",
            config.action_count,
            max_nodes,
        )
        if actions < 2:
            raise InspectionError("action_count must be at least two.")
        self._bound("tree_depth", config.tree_depth, limit)
        nodes = self._bound("tree nodes", config.bounded_node_count(), max_nodes)
        self._calls((nodes - 1) // actions)
        self._bound(
            "tree elements",
            max(batch * length * width * nodes, actions * width**2),
            min(
                cast(int, config.max_tree_elements),
                self.limits.maximum_parameter_estimate,
            ),
        )
        return (
            self._role(config.action_config, width, actions * width)
            + self._role(config.reward_config, width, actions)
            + self._role(config.value_config, width, 1)
            + self._role(config.readout_config, actions, width)
        )

    def _graph(
        self, config: EvolvingGraphRecurrentConfig, batch: int, length: int
    ) -> int:
        width, dim, slots = (
            self.width,
            cast(int, config.edge_dim),
            cast(int, config.edge_slots),
        )
        self._bound("referral nodes", length, cast(int, config.max_nodes))
        self._bound(
            "referral elements",
            max(
                batch
                * length
                * max(length * slots**2, slots**2 * dim, 3 * slots, width),
                max(width, dim) * max(slots * dim, 3 * slots, width),
            ),
            min(
                self.limits.maximum_parameter_estimate,
                cast(int, config.max_referral_elements),
            ),
        )
        edge = config.referral_config
        message = config.message_config
        estimate = slots * dim
        estimate += self._role(edge, dim, 1)
        estimate += 3 * self._role(edge, width, slots * dim)
        estimate += 4 * self._role(edge, dim, slots * dim)
        estimate += self._role(edge, width, slots * 3)
        estimate += self._role(edge, dim, dim)
        estimate += self._role(message, dim, 1)
        estimate += 2 * self._role(message, width, dim)
        estimate += self._role(message, dim, dim)
        estimate += self._role(message, width, 2)
        estimate += self._role(message, width, width)
        estimate += self._role(config.edge_model_config, dim, dim)
        if config.edge_model_config is None:
            estimate += dim * (dim + 1)
        return estimate
