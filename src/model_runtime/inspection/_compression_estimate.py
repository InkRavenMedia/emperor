from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, cast

from model_runtime.inspection.errors import InspectionError

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from emperor.augmentations.adaptive_parameters import (
        AdaptiveParameterAugmentationConfig,
    )
    from emperor.compression import (
        CompressionConfig,
        CrossAttentionDecoderConfig,
        LatentResamplerConfig,
    )
    from emperor.config import ConfigBase, ModelConfig
    from emperor.experts import TokenMixtureOfExpertsConfig
    from emperor.halting import HaltingConfig
    from emperor.layers import (
        GateCompositionConfig,
        LayerConfig,
        LayerStackConfig,
        RecurrentCompositionConfig,
    )
    from emperor.memory import DynamicMemoryConfig
    from model_runtime.packages import InspectionConstructionLimits


@dataclass(frozen=True)
class CompressionEstimate:
    limits: InspectionConstructionLimits
    adaptive_cost: Callable[[AdaptiveParameterAugmentationConfig, int, int], int]
    config_sizes: Callable[[ConfigBase], Iterator[tuple[str, int]]]

    def total(self, config: ModelConfig | None, sites: int) -> int:
        if config is None or config.experiment_config is None:
            return 0
        from emperor.neuron import NeuronClusterConfig

        experiment = config.experiment_config
        width = config.hidden_dim or 1
        total = 0
        for field in (
            "model_config",
            "encoder_config",
            "decoder_config",
            "neuron_cluster_config",
        ):
            stage = getattr(experiment, field, None)
            if stage is None:
                continue
            cluster = getattr(stage, "cluster_config", stage)
            neuron = getattr(cluster, "neuron_config", None)
            if neuron is None:
                total += self._block(stage, width)
                continue
            model = neuron.nucleus_config.model_config
            # Some packages have no dense product limit. The effective cluster
            # still instantiates an independent compressor at each initial site.
            copies = sites
            if isinstance(cluster, NeuronClusterConfig):
                x = cluster.initial_x_axis_total_neurons or cluster.x_axis_total_neurons
                y = cluster.initial_y_axis_total_neurons or cluster.y_axis_total_neurons
                z = cluster.initial_z_axis_total_neurons or cluster.z_axis_total_neurons
                if x is not None and y is not None and z is not None:
                    copies = x * y * z
            outer = self._boundary(
                neuron.sequence_compression_config, width, model, copies=copies
            )
            total += copies * (
                outer
                + self._block(
                    getattr(model, "model_config", model), width, copies=copies
                )
            )
        return total

    def _block(self, block: ConfigBase, width: int, *, copies: int = 1) -> int:
        from emperor.compression import CompressionAxisOptions
        from emperor.layers import RecurrentCompositionConfig

        if isinstance(block, RecurrentCompositionConfig):
            return self._boundary(
                block.compression_config, width, block, copies=copies
            ) + sum(
                self._block(child, width, copies=copies)
                for child in block.transition_configs()
            )
        stack = getattr(block, "stack_config", block)
        spec = getattr(stack, "compression_config", None)
        estimate = self._boundary(spec, width, copies=copies)
        if spec is not None and spec.axis is CompressionAxisOptions.FEATURE:
            width = spec.max_slots
        layer = getattr(stack, "layer_config", None)
        if layer is not None:
            count = self._layer_count(stack)
            estimate += count * self._boundary(
                layer.compression_config, width, copies=copies * count
            )
        return estimate

    @staticmethod
    def _layer_count(stack: ConfigBase) -> int:
        from emperor.layers import MirroredLayerStackConfig

        depth = getattr(stack, "num_layers", None) or 1
        return 2 * depth if isinstance(stack, MirroredLayerStackConfig) else depth

    def _boundary(
        self,
        spec: CompressionConfig | None,
        width: int,
        owner: ConfigBase | None = None,
        *,
        copies: int = 1,
    ) -> int:
        if spec is None:
            return 0
        from emperor.compression import RestorationOptions
        from emperor.layers import LayerConfig

        self.validate_sizes(spec, copies=copies)
        if spec.max_slots is None or spec.max_slots <= 0:
            raise InspectionError("Compression requires a positive max_slots.")
        slots = spec.max_slots
        # Stack and layer configs are still templates until the enclosing module
        # supplies its effective width. In particular FEATURE groups use that width.
        spec = replace(spec, input_dim=width)
        if (
            owner is not None
            and spec.uses_scorer_template
            and spec.scorer_config is None
        ):
            spec = spec.with_scorer_template(
                LayerConfig.find_processing_linear_template(owner), width
            )
        estimate = self._method(spec, width, slots, copies)
        if spec.restoration_option is RestorationOptions.PRESERVE_AND_APPEND:
            if spec.sequence_length is None or spec.sequence_length < slots:
                raise InspectionError(
                    "PRESERVE_AND_APPEND needs a fixed sequence length at least as large as max_slots."
                )
            generated = spec.sequence_length - slots
            if generated:
                estimate += self._model(spec.generator_model_config, slots, generated)
                estimate += int(bool(spec.generator_gate_flag))
            return estimate
        return estimate + self._decoder(spec, width, slots, copies)

    def validate_sizes(self, spec: ConfigBase, *, copies: int = 1) -> None:
        from emperor.compression import (
            CompressionConfig,
            CompressionOptions,
            SuperTokenConfig,
        )

        for name, value in self.config_sizes(spec):
            limit = self.limits.maximum_for(name)
            if name in {
                "group_size",
                "max_positions",
                "neighbors",
                "slots_per_expert",
                "num_memory_slots",
            }:
                limit = self.limits.maximum_sequence_length
            elif name in {"iterations", "read_iterations", "refinement_iterations"}:
                limit = self.limits.maximum_recurrent_steps
            elif name in {
                "query_key_projection_dim",
                "value_projection_dim",
                "feature_count",
            }:
                limit = self.limits.maximum_hidden_dimension
            if limit is not None and value > limit:
                raise InspectionError(
                    f"Compression field '{name}' exceeds the Inspection maximum of {limit}."
                )
        if not isinstance(spec, CompressionConfig):
            return
        layout = spec.patch_layout
        if layout is not None and layout.length > self.limits.maximum_sequence_length:
            raise InspectionError(
                "Compression patch layout exceeds the Inspection maximum sequence length."
            )
        if (
            layout is not None
            and spec.selected_option is CompressionOptions.SUPER_TOKEN
            and spec.max_slots is not None
        ):
            # The flattened neighborhood buffer exists even for a parameter-free
            # method. Bound its indices across all copies before constructing it.
            centers = min(spec.slot_budget, layout.length - spec.prefix_tokens)
            neighbors = spec.method_or_default(SuperTokenConfig).neighbors or 9
            entries = copies * centers * min(centers, neighbors)
            if entries > self.limits.maximum_sequence_length:
                raise InspectionError(
                    f"SUPER_TOKEN neighborhood requires {entries} indices, above "
                    f"the Inspection limit of {self.limits.maximum_sequence_length}."
                )

    def _method(
        self, spec: CompressionConfig, width: int, slots: int, copies: int
    ) -> int:
        from emperor.compression import (
            CompressionOptions,
            DynamicChunkConfig,
            LatentResamplerConfig,
            LocalPoolConfig,
            LocalPoolOptions,
            LocalProjectionConfig,
            SuperTokenConfig,
            TokenMergeConfig,
        )

        method = spec.selected_option
        features = spec.feature_width
        settings = spec.settings
        if method.uses_scorer:
            return self._model(spec.resolved_scorer, features, slots)
        if method is CompressionOptions.TOKEN_MIXER:
            length = spec.sequence_length or width
            estimate = self._model(spec.compression_model_config, length, slots)
            if spec.use_native_decoder:
                estimate += self._model(spec.decompression_model_config, slots, length)
            return estimate
        if method is CompressionOptions.LOCAL_POOL:
            pool = spec.method_or_default(LocalPoolConfig)
            return (
                pool.capacity(spec) if pool.pooling is LocalPoolOptions.LEARNED else 0
            )
        if method is CompressionOptions.LOCAL_PROJECTION:
            projection = spec.method_or_default(LocalProjectionConfig)
            packed = projection.capacity(spec) * features
            estimate = self._model(
                projection.compression_model_config, packed, features
            )
            if spec.use_native_decoder:
                estimate += self._model(
                    projection.decompression_model_config, features, packed
                )
            return estimate
        if method in (CompressionOptions.SUPER_TOKEN, CompressionOptions.TOKEN_MERGE):
            if isinstance(settings, (SuperTokenConfig, TokenMergeConfig)):
                if settings.similarity_model_config is not None:
                    return self._model(
                        settings.similarity_model_config, features, features
                    )
            return 0
        if method is CompressionOptions.SPECTRAL:
            return 0
        if method is CompressionOptions.LATENT_RESAMPLER:
            reader = spec.method_or_default(LatentResamplerConfig)
            # Refinement reuses the same learned latents and projected reader.
            return slots * width + self._attention(reader, width, slots, copies)
        if method is CompressionOptions.DYNAMIC_CHUNK:
            boundary = spec.method_or_default(DynamicChunkConfig)
            return self._model(boundary.boundary_model_config, width, 1)
        raise InspectionError(f"Unknown compression method {method}.")

    def _decoder(
        self, spec: CompressionConfig, width: int, slots: int, copies: int
    ) -> int:
        from emperor.compression import (
            CrossAttentionDecoderConfig,
            DecoderQueryOptions,
            TokenFuserDecoderConfig,
        )

        decoder = spec.resolved_decoder()
        if decoder is None:
            return 0
        if isinstance(decoder, TokenFuserDecoderConfig):
            mixing = slots * slots if decoder.mix_slots_flag else 0
            return self._model(decoder.scorer_config, width, slots) + mixing
        if isinstance(decoder, CrossAttentionDecoderConfig):
            estimate = self._attention(decoder, width, slots, copies)
            if decoder.query_option is DecoderQueryOptions.LEARNED:
                estimate += (decoder.max_positions or 0) * width
            return estimate
        raise InspectionError(f"Unknown compression decoder {type(decoder).__name__}.")

    def _attention(
        self,
        config: LatentResamplerConfig | CrossAttentionDecoderConfig,
        width: int,
        slots: int,
        copies: int,
    ) -> int:
        from emperor.compression import CompressionConfig

        attention = CompressionConfig.bind_attention(config, width, slots)
        if attention is None:
            # torch.nn.MultiheadAttention uses four biased projections.
            return 4 * (width + 1) * width
        from emperor.attention import (
            AttentionScoreOptions,
            DifferentialAttentionConfig,
            LinformerAttentionConfig,
            PerformerAttentionConfig,
            SelfAttentionConfig,
            SparseTopKAttentionConfig,
        )

        heads = attention.num_heads or 1
        estimate = sum(
            self._model(attention.projection_template(role), inputs, outputs)
            for role, (inputs, outputs) in attention.projection_shapes().items()
        )
        query = attention.query_key_projection_dim or width
        value = attention.value_projection_dim or width
        if (
            isinstance(attention, SelfAttentionConfig)
            and attention.score_mode is AttentionScoreOptions.COSINE
        ):
            estimate += heads
        if isinstance(attention, DifferentialAttentionConfig):
            # Two learned query/key multipliers and one per-head value scale.
            estimate += (2 * query + value) // heads
        if isinstance(attention, LinformerAttentionConfig):
            # Key and value tables span the configured source capacity. The
            # writer inherits the slot budget when its source length is unset.
            source = attention.source_sequence_length
            if source is None:
                raise InspectionError("Linformer requires a source sequence length.")
            rank = attention.rank or min(64, source)
            estimate += 2 * (1 if attention.share_heads_flag else heads) * rank * source
        if isinstance(attention, PerformerAttentionConfig):
            # Random features share a non-parameter projection across heads.
            entries = copies * (attention.feature_count or 64) * (query // heads)
            if entries > self.limits.maximum_sequence_length:
                raise InspectionError(
                    f"Performer projection requires {entries} entries, above "
                    f"the Inspection limit of {self.limits.maximum_sequence_length}."
                )
        if isinstance(attention, SparseTopKAttentionConfig):
            experts = attention.experts_config
            if experts is not None:
                estimate += (experts.num_experts or 1) * (
                    self._model(experts.expert_model_config, width, query)
                    + self._model(experts.expert_model_config, value, width)
                )
                estimate += self._router(experts, width)
        if attention.add_key_value_bias_flag:
            estimate += query + value
        relative = attention.relative_positional_embedding_config
        if relative is not None:
            estimate += (relative.embedding_dim or query) * (
                2 * (relative.max_positions or 0) + 1
            )
        return estimate

    def _router(self, experts: TokenMixtureOfExpertsConfig, inputs: int) -> int:
        sampler = experts.sampler_config
        router = sampler.router_config if sampler is not None else None
        if router is None or router.model_config is None:
            return 0
        outputs = getattr(router.model_dimension_overrides(inputs), "output_dim", None)
        if not isinstance(outputs, int) or outputs < 1:
            raise InspectionError(
                "Compression expert routing requires a positive output width."
            )
        return self._model(router.model_config, inputs, outputs)

    def _model(self, model: ConfigBase | None, inputs: int, outputs: int) -> int:
        from emperor.experts import (
            MixtureOfExpertsConfig,
            MixtureOfExpertsModelConfig,
            RoutingInitializationMode,
            SoftMixtureOfExpertsConfig,
            TokenMixtureOfExpertsConfig,
        )
        from emperor.layers import (
            LayerConfig,
            LayerStackConfig,
            RecurrentCompositionConfig,
        )

        if isinstance(model, RecurrentCompositionConfig):
            estimate = self._boundary(model.compression_config, outputs, model)
            estimate += self._pipeline(model, outputs, outputs)
            return estimate + sum(
                self._model(child, outputs, outputs)
                for child in model.transition_configs()
            )
        if isinstance(model, MixtureOfExpertsModelConfig):
            stack = model.stack_config
            estimate = self._model(stack, inputs, outputs)
            layer = stack.layer_config if stack is not None else None
            experts = layer.layer_model_config if layer is not None else None
            if (
                isinstance(experts, TokenMixtureOfExpertsConfig)
                and experts.routing_initialization_mode
                is RoutingInitializationMode.SHARED
            ):
                estimate += self._router(experts, inputs)
            return estimate
        if isinstance(model, LayerStackConfig):
            return self._projection_stack(model, inputs, outputs)
        if isinstance(model, LayerConfig):
            return self._layer(model, inputs, outputs)
        if isinstance(model, MixtureOfExpertsConfig):
            count = model.num_experts or 1
            estimate = count * self._model(model.expert_model_config, inputs, outputs)
            if isinstance(model, SoftMixtureOfExpertsConfig):
                router = model.resolve_router_config().router_config
                if router is not None:
                    slots = count * (model.slots_per_expert or 1)
                    estimate += self._model(router.model_config, inputs, slots) + 1
            elif (
                isinstance(model, TokenMixtureOfExpertsConfig)
                and model.routing_initialization_mode is RoutingInitializationMode.LAYER
            ):
                estimate += self._router(model, inputs)
            return estimate
        estimate = (inputs + int(bool(getattr(model, "bias_flag", True)))) * outputs
        augmentation = getattr(model, "adaptive_augmentation_config", None)
        if augmentation is not None:
            estimate += self.adaptive_cost(augmentation, inputs, outputs)
        return estimate

    def _projection_stack(
        self, stack: LayerStackConfig, inputs: int, outputs: int
    ) -> int:
        from emperor.layers import LayerStack

        # Bound the topology before resolving a layer list, including for
        # inherited templates outside the user's compression configuration.
        depth = stack.num_layers
        if type(depth) is not int or not 1 <= depth <= self.limits.maximum_layer_count:
            raise InspectionError(
                "Compression projection num_layers is outside the Inspection limits."
            )
        if stack.layer_config is None:
            raise InspectionError(
                "A compression projection stack needs a layer_config."
            )
        stack = replace(stack, input_dim=inputs, output_dim=outputs)
        owner = cast(type[LayerStack], stack.registry_owner())
        estimate = self._boundary(stack.compression_config, inputs)
        previous = None
        cost = 0
        for index, layer in enumerate(owner.resolved_layer_configs(stack)):
            layer_inputs, layer_outputs = layer.input_dim, layer.output_dim
            if layer_inputs is None or layer_outputs is None:
                raise InspectionError("Unresolved compression projection dimensions.")
            # A mirrored stack selects its expansion gate here. All other
            # shared controllers require identical dimensions across sites.
            if index == depth - 1:
                estimate += self._gate(
                    stack.shared_gate_config, layer_inputs, layer_outputs
                )
                estimate += self._halting(stack.shared_halting_config, layer_outputs)
                estimate += self._memory(
                    stack.shared_memory_config, layer_inputs, layer_outputs
                )
            if layer != previous:
                cost = self._layer(layer, layer_inputs, layer_outputs)
                previous = layer
            estimate += cost
        return estimate

    def _layer(self, layer: LayerConfig, inputs: int, outputs: int) -> int:
        from emperor.compression import CompressionAxisOptions

        estimate = self._pipeline(layer, inputs, outputs)
        spec = layer.compression_config
        estimate += self._boundary(spec, inputs)
        if spec is not None and spec.axis is CompressionAxisOptions.FEATURE:
            inputs = outputs = spec.max_slots or inputs
        return estimate + self._model(layer.layer_model_config, inputs, outputs)

    def _pipeline(
        self, owner: LayerConfig | RecurrentCompositionConfig, inputs: int, outputs: int
    ) -> int:
        from emperor.layers import (
            AttentionResidualConfig,
            InnerThinkingRecurrentConfig,
            LayerConfig,
            LayerNormPositionOptions,
            NormalizationOptions,
            WeightedBlendResidualConfig,
            WeightedResidualConfig,
        )

        estimate = self._gate(owner.gate_config, inputs, outputs)
        estimate += self._halting(owner.halting_config, outputs)
        estimate += self._memory(owner.memory_config, inputs, outputs)
        if isinstance(owner, LayerConfig):
            position, normalization = owner.layer_norm_position, owner.normalization
        else:
            position = owner.recurrent_layer_norm_position
            normalization = owner.recurrent_normalization
        if position is not None and position is not LayerNormPositionOptions.DISABLED:
            size = inputs if position is LayerNormPositionOptions.BEFORE else outputs
            estimate += (
                size
                if normalization in (None, NormalizationOptions.RMS_NORM)
                else 2 * size
            )
            if normalization in (
                NormalizationOptions.DYNAMIC_TANH,
                NormalizationOptions.DYISRU,
            ):
                estimate += 1
            elif normalization is NormalizationOptions.DERF:
                estimate += 2
        residual = owner.residual_config
        if isinstance(residual, (WeightedResidualConfig, WeightedBlendResidualConfig)):
            model = residual.model_config
            estimate += 1 if model is None else self._model(model, 2 * outputs, outputs)
        elif isinstance(residual, AttentionResidualConfig):
            model = residual.model_config
            query = outputs if model is None else self._model(model, outputs, outputs)
            copies = (
                1
                if residual.share_model_flag
                else (
                    getattr(owner, "max_steps", None)
                    or getattr(owner, "answer_update_count", None)
                    or getattr(owner, "high_cycles", None)
                    or 1
                )
            )
            estimate += copies * (query + outputs)
        if isinstance(owner, InnerThinkingRecurrentConfig):
            steps = owner.max_steps or 1
            sampler = owner.sampler_config
            estimate += steps * outputs
            if sampler is not None and sampler.router_config is not None:
                estimate += (steps - 1) * self._model(
                    sampler.router_config.model_config, outputs, 1
                )
        return estimate

    def _gate(
        self, gate: GateCompositionConfig | None, inputs: int, outputs: int
    ) -> int:
        from emperor.layers import GateConfig, ParallelGateCompositionConfig

        if isinstance(gate, ParallelGateCompositionConfig):
            return self._model(
                gate.model_config, inputs, gate.projection_width(outputs)
            )
        if isinstance(gate, GateConfig):
            return self._model(gate.model_config, outputs, outputs)
        return 0

    def _halting(self, config: HaltingConfig | None, width: int) -> int:
        if config is None:
            return 0
        gate = config.halting_gate_config
        if gate is None:
            # SoftHalting's default is a biased hidden layer and two logits.
            return width * (width + 1) + 2 * width
        return self._model(gate, width, gate.output_dim or 1)

    def _memory(
        self, config: DynamicMemoryConfig | None, inputs: int, outputs: int
    ) -> int:
        if config is None or config.model_config is None:
            return 0
        from emperor.memory import (
            AttentionDynamicMemoryConfig,
            GatedResidualDynamicMemoryConfig,
            MemoryPositionOptions,
            WeightedDynamicMemoryConfig,
        )

        width = (
            inputs
            if config.memory_position_option is MemoryPositionOptions.BEFORE_AFFINE
            else outputs
        )
        template = config.model_config
        bank = width * (getattr(config, "num_memory_slots", None) or 1)
        estimate = self._model(template, width, bank)
        if config.test_time_training_learning_rate is not None:
            estimate += self._model(template, bank, width)
        if isinstance(config, AttentionDynamicMemoryConfig):
            estimate += 4 * self._model(template, width, width)
        if isinstance(
            config, (AttentionDynamicMemoryConfig, GatedResidualDynamicMemoryConfig)
        ):
            template = replace(template, hidden_dim=2 * width)
        weights = 2 if isinstance(config, WeightedDynamicMemoryConfig) else width
        return estimate + self._model(template, 2 * width, weights)
