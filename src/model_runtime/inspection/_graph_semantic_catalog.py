from __future__ import annotations

import sys
from dataclasses import dataclass
from types import MappingProxyType

from model_runtime.inspection._gate_descriptions import gate_descriptions
from model_runtime.inspection.records import GraphRole


@dataclass(frozen=True, slots=True)
class _LazyTypeReference:
    module_name: str
    qualified_name: str

    @classmethod
    def parse(cls, reference: str) -> _LazyTypeReference:
        module_name, separator, qualified_name = reference.rpartition(".")
        if not separator or not module_name or not qualified_name:
            raise ValueError(f"Invalid semantic type reference: {reference!r}.")
        return cls(module_name, qualified_name)

    @property
    def key(self) -> tuple[str, str]:
        return self.module_name, self.qualified_name


@dataclass(frozen=True, slots=True)
class SemanticTypePolicy:
    type_reference: _LazyTypeReference
    description: str | None = None
    graph_role: GraphRole = "architecture"
    residual_field_descriptions: tuple[str, str] | None = None
    shares_layer_configuration: bool = False
    fallback_description: str | None = None


class SemanticTypeCatalog:
    def __init__(self, policies: tuple[SemanticTypePolicy, ...]) -> None:
        policies_by_reference: dict[tuple[str, str], SemanticTypePolicy] = {}
        for policy in policies:
            key = policy.type_reference.key
            if key in policies_by_reference:
                reference = ".".join(key)
                raise ValueError(f"Duplicate semantic type policy for '{reference}'.")
            policies_by_reference[key] = policy
        self._policies_by_reference = MappingProxyType(policies_by_reference)

    @staticmethod
    def is_registered_type(class_type: type[object]) -> bool:
        registered: object = sys.modules.get(class_type.__module__)
        for name in class_type.__qualname__.split("."):
            if registered is None or name == "<locals>":
                return False
            registered = getattr(registered, name, None)
        return registered is class_type

    def policy_for(self, class_type: type[object]) -> SemanticTypePolicy | None:
        if not self.is_registered_type(class_type):
            return None
        return self._policies_by_reference.get(
            (class_type.__module__, class_type.__qualname__)
        )


DEFAULT_RESIDUAL_OPTION_DESCRIPTION = (
    "Residual connection behavior. Enabled options require input_dim == output_dim."
)
DEFAULT_RESIDUAL_MODEL_DESCRIPTION = (
    "Optional model that generates input-dependent attention queries or weighted "
    "residual coefficients. When omitted, attention uses a learned query vector "
    "and weighted modes use a learned scalar parameter."
)


def _semantic_type_policy(
    type_reference: str,
    description: str | None = None,
    *,
    graph_role: GraphRole = "architecture",
    residual_field_descriptions: tuple[str, str] | None = None,
    shares_layer_configuration: bool = False,
    fallback_description: str | None = None,
) -> SemanticTypePolicy:
    return SemanticTypePolicy(
        type_reference=_LazyTypeReference.parse(type_reference),
        description=description,
        graph_role=graph_role,
        residual_field_descriptions=residual_field_descriptions,
        shares_layer_configuration=shares_layer_configuration,
        fallback_description=fallback_description,
    )


_RECURRENT_RESIDUAL_DESCRIPTIONS = (
    "Residual connection behavior between recurrent steps. Set to null to "
    "disable recurrent residuals.",
    DEFAULT_RESIDUAL_MODEL_DESCRIPTION,
)
_TRANSFORMER_RESIDUAL_DESCRIPTIONS = (
    "Residual connection behavior applied to every encoder sub-block join.",
    "Optional data-dependent coefficient model used at each encoder join.",
)
_TRANSFORMER_DECODER_RESIDUAL_DESCRIPTIONS = (
    "Residual connection behavior applied to every decoder sub-block join.",
    "Optional data-dependent coefficient model used at each decoder join.",
)

PROJECT_MODEL_DESCRIPTION: str = "Top-level inspected model wrapper that owns the architecture, loss, metrics, and runtime modules for the selected preset."
SEMANTIC_TYPE_CATALOG = SemanticTypeCatalog(
    (
        _semantic_type_policy(
            "torch.nn.modules.container.ModuleList",
            "Container that stores an ordered list of child modules; execution is defined by the parent module.",
        ),
        _semantic_type_policy(
            "torch.nn.modules.container.Sequential",
            "Container that applies child modules in order, passing each output to the next child.",
        ),
        _semantic_type_policy(
            "torch.nn.modules.dropout.Dropout",
            "Regularization module that randomly zeroes activations during training and is inactive during evaluation.",
            graph_role="internal",
        ),
        _semantic_type_policy(
            "torch.nn.modules.normalization.LayerNorm",
            "Normalizes features within each sample to stabilize hidden-state scale before or after a layer block.",
            graph_role="internal",
        ),
        _semantic_type_policy(
            "emperor.layers._composition.recurrent.runtime.iteration_schedule."
            "RecurrentIterationSchedule",
            "Tracks forward-call progress, active recurrent depth, and the gradient-enabled transition suffix.",
            graph_role="internal",
        ),
        _semantic_type_policy(
            "torch.nn.modules.loss.CrossEntropyLoss",
            "Runtime loss module for multi-class classification targets.",
            graph_role="runtime",
        ),
        _semantic_type_policy(
            "emperor.experiments.classifier._metrics.ClassifierMetricsLogger",
            "Runtime module that groups classifier metrics for train, validation, and test reporting.",
            graph_role="runtime",
        ),
        _semantic_type_policy(
            "emperor.experiments.language_model._metrics.LanguageModelMetricsLogger",
            "Runtime module that groups language-model metrics for train, validation, and test reporting.",
            graph_role="runtime",
        ),
        _semantic_type_policy(
            "emperor.experiments.sequence_classifier._metrics."
            "SequenceClassifierMetricsLogger",
            "Runtime module that groups sequence-classifier metrics for train, validation, and test reporting.",
            graph_role="runtime",
        ),
        _semantic_type_policy(
            "torchmetrics.classification.accuracy.MulticlassAccuracy",
            "Runtime metric that reports the share of classified examples whose predicted class matches the target class.",
            graph_role="runtime",
        ),
        _semantic_type_policy(
            "torchmetrics.classification.f_beta.MulticlassF1Score",
            "Runtime metric that reports the harmonic mean of classifier precision and recall across classes.",
            graph_role="runtime",
        ),
        _semantic_type_policy(
            "emperor.attention._ops.bias.KeyValueBias",
            "Internal attention helper that adds learned key/value bias terms.",
            graph_role="internal",
        ),
        _semantic_type_policy(
            "emperor.sampler._selection.losses.SamplerAuxiliaryLosses",
            "Internal mixture-of-experts helper that tracks auxiliary routing losses.",
            graph_role="internal",
        ),
        _semantic_type_policy(
            "emperor.attention._variants.self_attention.processing."
            "SelfAttentionProcessor",
            "Internal attention helper that prepares attention inputs and masks.",
            graph_role="internal",
        ),
        _semantic_type_policy(
            "emperor.attention._variants.self_attention.projection."
            "SelfAttentionProjector",
            "Internal attention helper that projects hidden states into attention query, key, and value tensors.",
            graph_role="internal",
        ),
        _semantic_type_policy(
            "torch.nn.modules.fold.Unfold",
            "Internal tensor reshaping module that extracts sliding local blocks from an input tensor.",
            graph_role="internal",
        ),
        _semantic_type_policy(
            "emperor.linears._layer.LinearLayer",
            "Applies a learned linear projection with configured input/output dimensions and optional bias.",
        ),
        _semantic_type_policy(
            "emperor.linears._config.LinearLayerConfig",
            "Builds a learned linear projection with configured input/output dimensions and optional bias.",
        ),
        _semantic_type_policy(
            "emperor.augmentations.adaptive_parameters._linear_adapter."
            "AdaptiveLinearLayer",
            "Applies a learned linear projection that can optionally augment parameters from the current input.",
        ),
        _semantic_type_policy(
            "emperor.augmentations.adaptive_parameters._config."
            "AdaptiveLinearLayerConfig",
            "Builds a linear projection that can optionally augment parameters from the current input.",
        ),
        _semantic_type_policy(
            "emperor.layers._layer.core.Layer",
            "Applies one configured layer block with optional activation, residuals, normalization, gating, halting, and memory hooks.",
        ),
        _semantic_type_policy(
            "emperor.layers._pipeline.core.LayerProcessingPipeline",
            "Applies the owning layer's normalization, memory, activation, residual and halting operations.",
            graph_role="internal",
            shares_layer_configuration=True,
        ),
        _semantic_type_policy(
            "emperor.layers._pipeline.delegates.postprocessing.LayerPostprocessingDelegate",
            "Internal Layer Pipeline Module that applies activation, gating, and dropout in order.",
            graph_role="internal",
            shares_layer_configuration=True,
        ),
        _semantic_type_policy(
            "emperor.layers._pipeline.delegates.halting.LayerHaltingDelegate",
            "Internal Layer Pipeline Module that owns halting updates and finalization.",
            graph_role="internal",
            shares_layer_configuration=True,
        ),
        _semantic_type_policy(
            "emperor.layers._pipeline.delegates.memory.LayerMemoryDelegate",
            "Internal Layer Pipeline Module that applies dynamic memory at its configured position.",
            graph_role="internal",
            shares_layer_configuration=True,
        ),
        _semantic_type_policy(
            "emperor.layers._pipeline.delegates.residual.LayerResidualDelegate",
            "Internal Layer Pipeline Module that owns residual state and composition.",
            graph_role="internal",
            shares_layer_configuration=True,
        ),
        _semantic_type_policy(
            "emperor.layers._pipeline.delegates.normalization.LayerNormalizationDelegate",
            "Internal Layer Pipeline Module that applies normalization at its configured position.",
            graph_role="internal",
            shares_layer_configuration=True,
        ),
        _semantic_type_policy(
            "emperor.layers._config.LayerConfig",
            "Builds a Layer block with optional activation, residuals, normalization, gating, halting, and memory hooks.",
        ),
        _semantic_type_policy(
            "emperor.compression._variants.soft_slot.SoftSlotCompression",
            "Pools inputs into slots using learned scores and restores the input shape after processing.",
        ),
        _semantic_type_policy(
            "emperor.compression._variants.token_mixer.TokenMixerCompression",
            "Projects the selected axis into slots and restores the input shape after processing.",
        ),
        _semantic_type_policy(
            "emperor.compression._variants.soft_cluster.SoftClusterCompression",
            "Pools each slot by its assigned mass and redistributes processed centroids.",
        ),
        _semantic_type_policy(
            "emperor.compression._variants.local_pool.LocalPoolCompression",
            "Pools neighboring positions and restores groups by repetition or interpolation.",
        ),
        _semantic_type_policy(
            "emperor.compression._variants.local_projection.LocalProjectionCompression",
            "Projects local groups into individual slots and expands processed slots back into groups.",
        ),
        _semantic_type_policy(
            "emperor.compression._variants.super_token.SuperTokenCompression",
            "Refines local patch assignments on the original image grid and preserves special tokens.",
        ),
        _semantic_type_policy(
            "emperor.compression._variants.latent_resampler.LatentResamplerCompression",
            "Uses learned latent queries to read the input and aligned output queries to recover it.",
        ),
        _semantic_type_policy(
            "emperor.compression._variants.token_merge.TokenMergeCompression",
            "Combines similar neighbors and tracks membership across successive merges.",
        ),
        _semantic_type_policy(
            "emperor.compression._variants.spectral.SpectralCompression",
            "Processes low-frequency cosine coefficients and synthesizes the original positions.",
        ),
        _semantic_type_policy(
            "emperor.compression._variants.optimal_transport.OptimalTransportCompression",
            "Balances valid tokens and slots with entropy-regularized transport.",
        ),
        _semantic_type_policy(
            "emperor.compression._variants.dynamic_chunk.DynamicChunkCompression",
            "Predicts contiguous groups and runs the block at each actual group count.",
        ),
        _semantic_type_policy(
            "emperor.compression._cross_attention.CrossAttentionDecoder",
            "Queries the processed slots once per original position.",
        ),
        _semantic_type_policy(
            "emperor.compression._token_fuser.TokenFuserDecoder",
            "Combines processed slots with independently predicted sigmoid gates.",
        ),
        _semantic_type_policy(
            "emperor.layers._stack.core.LayerStack",
            "Runs an ordered stack of Layer blocks, with shared dimensions and optional shared gate, halting, or memory modules.",
        ),
        _semantic_type_policy(
            "emperor.layers._config.LayerStackConfig",
            "Builds an ordered stack of Layer blocks, with shared dimensions and optional shared gate, halting, or memory modules.",
        ),
        _semantic_type_policy(
            "emperor.layers._composition.recurrent.variants.standard.core.RecurrentLayer",
            "Reuses a configured block for multiple recurrent steps, optionally adding recurrent gating, normalization, halting, or memory.",
        ),
        _semantic_type_policy(
            "emperor.layers._composition.recurrent.config.RecurrentLayerConfig",
            "Builds a recurrent block that can run for multiple steps with optional gating, normalization, halting, or memory.",
            residual_field_descriptions=_RECURRENT_RESIDUAL_DESCRIPTIONS,
        ),
        _semantic_type_policy(
            "emperor.layers._composition.recurrent.config.RecurrentCompositionConfig",
            "Abstract recurrent composition Interface; use a concrete recurrent config.",
        ),
        _semantic_type_policy(
            "emperor.layers._composition.recurrent.variants.multi_rate.core.MultiRateRecurrent",
            "Reuses one block with per-channel update rates and exposes the slow channels to readout and halting.",
        ),
        _semantic_type_policy(
            "emperor.layers._composition.recurrent.variants.multi_rate.config.MultiRateRecurrentConfig",
            "Configures logarithmic rates, per-example training jitter and the nominal slow-channel cutoff.",
            residual_field_descriptions=_RECURRENT_RESIDUAL_DESCRIPTIONS,
        ),
        _semantic_type_policy(
            "emperor.layers._composition.recurrent.variants.fixed_point.core.FixedPointRecurrent",
            "Reuses one conditioned map and freezes each example when its undamped residual meets tolerance or its step size is exhausted.",
        ),
        _semantic_type_policy(
            "emperor.layers._composition.recurrent.variants.fixed_point.config.FixedPointRecurrentConfig",
            "Configures the bounded fixed-point solve and its initial state.",
            residual_field_descriptions=_RECURRENT_RESIDUAL_DESCRIPTIONS,
        ),
        _semantic_type_policy(
            "emperor.layers._composition.recurrent.variants.fixed_point.config.DampedFixedPointSolverConfig",
            "Controls convergence, patience, residual reduction and mode-dependent damping.",
        ),
        _semantic_type_policy(
            "emperor.layers._composition.recurrent.variants.global_workspace.core.GlobalWorkspaceRecurrent",
            "Competes for shared slots and broadcasts the updated workspace to private processors.",
        ),
        _semantic_type_policy(
            "emperor.layers._composition.recurrent.variants.global_workspace.config.GlobalWorkspaceRecurrentConfig",
            "Selects workspace capacity, competition, gating and independent write and read models.",
            residual_field_descriptions=_RECURRENT_RESIDUAL_DESCRIPTIONS,
        ),
        _semantic_type_policy(
            "emperor.layers._composition.recurrent.variants.energy_descent.core.EnergyDescentRecurrent",
            "Differentiates a learned energy with respect to the latent state and projects the updated state.",
        ),
        _semantic_type_policy(
            "emperor.layers._composition.recurrent.variants.energy_descent.config.EnergyDescentRecurrentConfig",
            "Selects the scalar head, noise, step size and normalization axes for bounded energy descent.",
            residual_field_descriptions=_RECURRENT_RESIDUAL_DESCRIPTIONS,
        ),
        _semantic_type_policy(
            "emperor.layers._composition.recurrent.variants.flow_reasoning.core.FlowReasoningRecurrent",
            "Revises a whole categorical belief at fixed physical times and integrates the field toward that belief.",
        ),
        _semantic_type_policy(
            "emperor.layers._composition.recurrent.variants.flow_reasoning.config.FlowReasoningRecurrentConfig",
            "Selects the solution alphabet, time and field encoders, revision count and decoder.",
            residual_field_descriptions=_RECURRENT_RESIDUAL_DESCRIPTIONS,
        ),
        _semantic_type_policy(
            "emperor.layers._composition.recurrent.variants.segment_memory.core.SegmentMemoryRecurrent",
            "Scans bounded segments and passes their write slots to the next segment as read memory.",
        ),
        _semantic_type_policy(
            "emperor.layers._composition.recurrent.variants.segment_memory.config.SegmentMemoryRecurrentConfig",
            "Selects segment length, slot count, memory gradient policy and pointwise mixing.",
            residual_field_descriptions=_RECURRENT_RESIDUAL_DESCRIPTIONS,
        ),
        _semantic_type_policy(
            "emperor.layers._composition.recurrent.variants.evolving_graph.core.EvolvingGraphRecurrent",
            "Updates edge addresses by two-hop referral and routes node messages over the resulting graph.",
        ),
        _semantic_type_policy(
            "emperor.layers._composition.recurrent.variants.evolving_graph.config.EvolvingGraphRecurrentConfig",
            "Selects edge slots, features, graph limits and learned message and referral projections.",
            residual_field_descriptions=_RECURRENT_RESIDUAL_DESCRIPTIONS,
        ),
        _semantic_type_policy(
            "emperor.layers._composition.recurrent.variants.guided_particles.core.GuidedParticlesRecurrent",
            "Runs bounded evaluation trajectories, copies complete ancestral state and selects one guided answer per problem.",
        ),
        _semantic_type_policy(
            "emperor.layers._composition.recurrent.variants.guided_particles.config.GuidedParticlesRecurrentConfig",
            "Chooses population size, guide projection, resampling policy, noise and proposal count.",
            residual_field_descriptions=_RECURRENT_RESIDUAL_DESCRIPTIONS,
        ),
        _semantic_type_policy(
            "emperor.layers._composition.recurrent.variants.synchrony.core.SynchronyRecurrent",
            "Queries evidence from prior action synchrony and produces answers from the updated private neuron histories.",
        ),
        _semantic_type_policy(
            "emperor.layers._composition.recurrent.variants.synchrony.config.SynchronyRecurrentConfig",
            "Selects memory length, pair sets and independent observation, synapse input and answer projections.",
            residual_field_descriptions=_RECURRENT_RESIDUAL_DESCRIPTIONS,
        ),
        _semantic_type_policy(
            "emperor.layers._composition.recurrent.variants.latent_program.core.LatentProgramRecurrent",
            "Refine a task code against valid demonstration pairs before decoding held-out inputs.",
        ),
        _semantic_type_policy(
            "emperor.layers._composition.recurrent.variants.latent_program.config.LatentProgramRecurrentConfig",
            "Configure the pair encoder and bounded support likelihood search.",
            residual_field_descriptions=_RECURRENT_RESIDUAL_DESCRIPTIONS,
        ),
        _semantic_type_policy(
            "emperor.layers._composition.recurrent.variants.call_stack.core.CallStackRecurrent",
            "Execute an independent differentiable frame stack for each example.",
        ),
        _semantic_type_policy(
            "emperor.layers._composition.recurrent.variants.call_stack.config.CallStackRecurrentConfig",
            "Configure the four-action controller, return pathway, frame geometry and stack limits.",
            residual_field_descriptions=_RECURRENT_RESIDUAL_DESCRIPTIONS,
        ),
        _semantic_type_policy(
            "emperor.layers._composition.recurrent.variants.append_only_thought.core.AppendOnlyThoughtRecurrent",
            "Append continuous hidden vectors to private causal prefixes for aligned predictions.",
        ),
        _semantic_type_policy(
            "emperor.layers._composition.recurrent.variants.append_only_thought.config.AppendOnlyThoughtRecurrentConfig",
            "Configure the marker initialization, pause control, embedding ownership and causal prefix budgets.",
            residual_field_descriptions=_RECURRENT_RESIDUAL_DESCRIPTIONS,
        ),
        _semantic_type_policy(
            "emperor.layers._composition.recurrent.variants.latent_tree.core.LatentTreeRecurrent",
            "Expand action-conditioned states and back up discounted values before each readout.",
        ),
        _semantic_type_policy(
            "emperor.layers._composition.recurrent.variants.latent_tree.config.LatentTreeRecurrentConfig",
            "Configure the lookahead, shared action and score projections and complete tree limits.",
            residual_field_descriptions=_RECURRENT_RESIDUAL_DESCRIPTIONS,
        ),
        _semantic_type_policy(
            "emperor.layers._composition.recurrent.variants.predictive_correction.core.PredictiveCorrectionRecurrent",
            "Alternate top-down predictions with two levels of corrected bottom-up evidence.",
        ),
        _semantic_type_policy(
            "emperor.layers._composition.recurrent.variants.predictive_correction.config.PredictiveCorrectionRecurrentConfig",
            "Configure independent encoders, predictor roles and local error correction weights.",
            residual_field_descriptions=_RECURRENT_RESIDUAL_DESCRIPTIONS,
        ),
        _semantic_type_policy(
            "emperor.layers._composition.recurrent.variants.denoised_blocks.core.DenoisedBlocksRecurrent",
            "Denoise a block of latent slots jointly while conditioning on fixed earlier blocks.",
        ),
        _semantic_type_policy(
            "emperor.layers._composition.recurrent.variants.denoised_blocks.config.DenoisedBlocksRecurrentConfig",
            "Configure the feature codec, velocity model, reverse integration and retained history limits.",
            residual_field_descriptions=_RECURRENT_RESIDUAL_DESCRIPTIONS,
        ),
        _semantic_type_policy(
            "emperor.layers._composition.recurrent.variants.tiny_recursive_model.core."
            "TinyRecursiveModelRecurrent",
            "Reuses one transition block for Tiny Recursive Model latent and answer updates across a fixed answer-update schedule.",
        ),
        _semantic_type_policy(
            "emperor.layers._composition.recurrent.config."
            "TinyRecursiveModelRecurrentConfig",
            "Builds Tiny Recursive Model recurrence with one shared transition, a latent-update count per answer update, and an answer-update count.",
        ),
        _semantic_type_policy(
            "emperor.layers._composition.recurrent.variants."
            "hierarchical_reasoning_model.core.HierarchicalReasoningModelRecurrent",
            "Runs distinct low- and high-level transitions on nested recurrent clocks.",
        ),
        _semantic_type_policy(
            "emperor.layers._composition.recurrent.config."
            "HierarchicalReasoningModelRecurrentConfig",
            "Builds Hierarchical Reasoning Model recurrence with separate low- and high-level transitions and clock counts.",
        ),
        _semantic_type_policy(
            "emperor.experts._variants.dense.DenseMixtureOfExperts",
            "Runs every token through every expert and combines the contributions in token order.",
        ),
        _semantic_type_policy(
            "emperor.experts._variants.sparse_top_k.SparseTopKMixtureOfExperts",
            "Dispatches each token to selected experts and restores token order after capacity handling.",
        ),
        _semantic_type_policy(
            "emperor.experts._variants.soft.SoftMixtureOfExperts",
            "Pools tokens into expert slots and reconstructs each token from the processed slots.",
        ),
        _semantic_type_policy(
            "emperor.experts._routing.soft.SoftMoERouter",
            "Scores active tokens and computes slot dispatch and reconstruction weights.",
        ),
        _semantic_type_policy(
            "emperor.experts._model.MixtureOfExpertsModel",
            "Runs a stack of expert layers with the routing policy selected by the mixture configuration.",
        ),
        _semantic_type_policy(
            "emperor.experts._layers.layer.MixtureOfExpertsLayer",
            "Wraps mixture-of-experts routing in the standard Layer pipeline.",
        ),
        _semantic_type_policy(
            "emperor.experts._config.DenseMixtureOfExpertsConfig",
            "Configures all-expert token routing and contribution weighting.",
        ),
        _semantic_type_policy(
            "emperor.experts._config.SparseTopKMixtureOfExpertsConfig",
            "Configures sparse token routing, expert capacity, dropped assignments and weighting.",
        ),
        _semantic_type_policy(
            "emperor.experts._config.SoftMixtureOfExpertsConfig",
            "Configures expert slots and the scoring network for sequence routing.",
        ),
        _semantic_type_policy(
            "emperor.experts._config.SoftMoERouterConfig",
            "Configures slot scoring and pooling for a soft expert bank.",
        ),
        _semantic_type_policy(
            "emperor.experts._config.MixtureOfExpertsLayerConfig",
            "Builds a mixture-of-experts layer inside the standard Layer pipeline.",
        ),
        _semantic_type_policy(
            "emperor.experts._config.MixtureOfExpertsModelConfig",
            "Builds a model around a mixture-of-experts layer stack.",
        ),
        *(_semantic_type_policy(path, text) for path, text in gate_descriptions()),
        _semantic_type_policy(
            "emperor.layers._composition.residual.variants.additive.AdditiveResidual",
            "Adds the current and previous hidden values.",
        ),
        _semantic_type_policy(
            "emperor.layers._composition.residual.variants.weighted.WeightedResidual",
            "Adds the previous hidden value to a weighted current value, using the explicitly configured coefficient activation.",
        ),
        _semantic_type_policy(
            "emperor.layers._composition.residual.variants.weighted_blend."
            "WeightedBlendResidual",
            "Blends current and previous hidden values with complementary weights, using the explicitly configured coefficient activation.",
        ),
        _semantic_type_policy(
            "emperor.layers._composition.residual.variants.attention.core.AttentionResidual",
            "Routes across forward-local residual-depth sources with learned attention.",
        ),
        _semantic_type_policy(
            "emperor.layers._composition.residual.config.ResidualConfig",
            "Abstract residual configuration Interface; use a concrete residual config.",
        ),
        _semantic_type_policy(
            "emperor.layers._composition.residual.config.AdditiveResidualConfig",
            "Builds direct additive residual composition.",
        ),
        _semantic_type_policy(
            "emperor.layers._composition.residual.config.WeightedResidualConfig",
            "Builds weighted residual composition with a scalar or generated coefficient and an explicitly selected activation.",
        ),
        _semantic_type_policy(
            "emperor.layers._composition.residual.config.WeightedBlendResidualConfig",
            "Builds complementary residual blending with a scalar or generated coefficient and an explicitly selected activation.",
        ),
        _semantic_type_policy(
            "emperor.layers._composition.residual.config.AttentionResidualConfig",
            "Builds learned attention routing across residual-depth history.",
        ),
        _semantic_type_policy(
            "emperor.halting._config.HaltingConfig",
            "Configures adaptive computation halting thresholds, dropout, hidden-state mode, and gate network.",
        ),
        _semantic_type_policy(
            "emperor.halting._variants.adaptive_computation_time.AdaptiveComputationTime",
            "Accumulates additive gate mass and assigns the remainder to the selected answer.",
        ),
        _semantic_type_policy(
            "emperor.halting._config.AdaptiveComputationTimeConfig",
            "Builds adaptive computation time with one scalar gate and zero ponder cost.",
        ),
        _semantic_type_policy(
            "emperor.halting._variants.soft.SoftHalting",
            "Accumulates weighted recurrent states until the halting threshold is met.",
        ),
        _semantic_type_policy(
            "emperor.halting._config.SoftHaltingConfig",
            "Builds soft halting, which accumulates weighted recurrent states until the threshold is met.",
        ),
        _semantic_type_policy(
            "emperor.halting._variants.stick_breaking.StickBreaking",
            "Allocates remaining recurrent probability mass step by step until the halting threshold is met.",
        ),
        _semantic_type_policy(
            "emperor.halting._config.StickBreakingConfig",
            "Builds stick-breaking halting, which allocates remaining recurrent probability mass over steps.",
        ),
        _semantic_type_policy(
            "emperor.neuron._cluster.model.NeuronCluster",
            "Maintains a 3D cluster of routed neurons that can traverse, branch, and grow during training.",
        ),
        _semantic_type_policy(
            "emperor.neuron._config.NeuronClusterConfig",
            "Configures a 3D routed neuron cluster, including capacity, traversal, sampling, and growth controls.",
        ),
        _semantic_type_policy(
            "emperor.neuron._update.optimizer.VisitOptimizer",
            graph_role="runtime",
        ),
        _semantic_type_policy(
            "emperor.transformer._config.TransformerEncoderLayerConfig",
            residual_field_descriptions=_TRANSFORMER_RESIDUAL_DESCRIPTIONS,
        ),
        _semantic_type_policy(
            "emperor.transformer._config.TransformerDecoderLayerConfig",
            residual_field_descriptions=_TRANSFORMER_DECODER_RESIDUAL_DESCRIPTIONS,
        ),
        _semantic_type_policy(
            "emperor.attention._ops.processing.MaskedAttentionProcessor",
            fallback_description="Attention with explicit score, normalization and dropout stages.",
        ),
        _semantic_type_policy(
            "emperor.attention._variants.depthwise.layer.DepthwiseMixer",
            fallback_description="Filters neighboring tokens or image patches separately for each channel.",
        ),
        _semantic_type_policy(
            "emperor.attention._variants.differential.layer.DifferentialAttention",
            fallback_description="Two masked query/key streams per head sharing one value projection.",
        ),
        _semantic_type_policy(
            "emperor.attention._variants.differential.processing.DifferentialAttentionProcessor",
            fallback_description="Subtract the two reads before head normalization, as in Differential Transformer §2.1.",
        ),
        _semantic_type_policy(
            "emperor.attention._variants.dynamic_convolution.layer.DynamicConvolution",
            fallback_description="Predict per-token temporal taps shared within each channel group.",
        ),
        _semantic_type_policy(
            "emperor.attention._variants.fourier.layer.FourierMixer",
            fallback_description="Mixes tokens and features using the real part of a two-dimensional Fourier transform.",
        ),
        _semantic_type_policy(
            "emperor.attention._variants.gated_delta.layer.GatedDeltaNet",
            fallback_description="Decay, write a fraction of the prediction error, then read the updated memory.",
        ),
        _semantic_type_policy(
            "emperor.attention._variants.gmlp.layer.GMLPMixer",
            fallback_description="Multiply tokenwise content by a spatial gate shared across channels.",
        ),
        _semantic_type_policy(
            "emperor.attention._variants.gmlp.layer.GateLayerNorm",
            fallback_description="Keep the saved inverse deviation representable after a module cast.",
        ),
        _semantic_type_policy(
            "emperor.attention._variants.hyena.layer.HyenaMixer",
            fallback_description="Causal short filtering followed by order minus one gated long convolutions.",
        ),
        _semantic_type_policy(
            "emperor.attention._variants.linear_attention.feature_map.EluFeatureMap",
            fallback_description="ELU(x) + 1, evaluating the negative branch without cancellation.",
        ),
        _semantic_type_policy(
            "emperor.attention._variants.linear_attention.layer.LinearAttention",
            fallback_description="Positive-feature attention with invocation-local key/value summaries.",
        ),
        _semantic_type_policy(
            "emperor.attention._variants.linformer.layer.LinformerAttention",
            fallback_description="Project token features first, then compress the sanitized source rows.",
        ),
        _semantic_type_policy(
            "emperor.attention._variants.mamba.convolution.CausalConvolution",
            fallback_description="Past-only depthwise taps and a history of the last K-1 valid inputs.",
        ),
        _semantic_type_policy(
            "emperor.attention._variants.mamba.layer.MambaMixer",
            fallback_description="Mamba-1 selective state-space token mixing with caller-owned caches.",
        ),
        _semantic_type_policy(
            "emperor.attention._variants.mixer.layer.MixerAttention",
            fallback_description="Apply one shared configured model across every token-axis vector.",
        ),
        _semantic_type_policy(
            "emperor.attention._variants.performer.feature_map.FavorFeatureMap",
            fallback_description="Positive Gaussian orthogonal features shared by every query and key.",
        ),
        _semantic_type_policy(
            "emperor.attention._variants.performer.layer.PerformerAttention",
            fallback_description="FAVOR+ attention with a persistent, explicitly refreshed random feature map.",
        ),
        _semantic_type_policy(
            "emperor.attention._variants.retention.layer.Retention",
            fallback_description="Fixed-decay retention. A step advances only on a valid token.",
        ),
        _semantic_type_policy(
            "emperor.attention._variants.synthesizer.layer.SynthesizerAttention",
            fallback_description="Attention scores from fixed positions or a query network, without learned keys.",
        ),
        _semantic_type_policy(
            "emperor.attention._config.MixtureAttentionConfig",
            fallback_description="Geometry shared by attention over several expert branches.",
        ),
        _semantic_type_policy(
            "emperor.compression._cross_attention.CrossAttention",
            fallback_description="Keep the internal batch layout local to each projected attention model.",
        ),
        _semantic_type_policy(
            "emperor.compression._projection.RowProjection",
            fallback_description="Project the last dimension of [batch, rows, features] with row isolation.",
        ),
        _semantic_type_policy(
            "emperor.embedding.contextual._encoding.Utf8BitEncoder",
            fallback_description="Parameter-free, uncached UTF-8 byte-to-bit conversion.",
        ),
        _semantic_type_policy(
            "emperor.embedding.hierarchical.decoder._config.HierarchicalByteDecoderConfig",
            fallback_description="Explicit child composition for the HAT v2 adaptation, not a paper preset.",
        ),
        _semantic_type_policy(
            "emperor.experiments.classifier._joint.JointImageClassifierConfig",
            fallback_description="The selected ViT configuration with fixed, dataset-local output heads.",
        ),
        _semantic_type_policy(
            "emperor.experiments.classifier._masked_image_config.MaskedImageModelConfig",
            fallback_description="Image geometry and native encoder stages for masked pixel reconstruction.",
        ),
        _semantic_type_policy(
            "emperor.experiments.classifier._mixed.MixedImageClassifier",
            fallback_description="Predict the source dataset and local class from one shared image projection.",
        ),
        _semantic_type_policy(
            "emperor.experiments.classifier._mixed.MixedImageClassifierConfig",
            fallback_description="An image backbone with a single dataset-and-class output projection.",
        ),
        _semantic_type_policy(
            "emperor.experiments.language_model._config.HierarchicalObjectiveConfig",
            fallback_description="Equation 5 by default; normalization and native auxiliaries are explicit.",
        ),
        SemanticTypePolicy(
            type_reference=_LazyTypeReference(
                "emperor.experiments.language_model._hierarchical", "_AccumulatedRatio"
            ),
            fallback_description="Sum both sides before division, including control-only document batches.",
        ),
        _semantic_type_policy(
            "emperor.experiments.translation._experiment.TranslationExperiment",
            fallback_description="Shared teacher-forced training and corpus evaluation for translation models.",
        ),
        _semantic_type_policy(
            "emperor.experts._layers.experts.Experts",
            fallback_description="Own only the expert networks so iteration and state keys follow expert order.",
        ),
        _semantic_type_policy(
            "emperor.experts._variants.soft.SoftExperts",
            fallback_description="Slot networks shared by Soft MoE and attention projections.",
        ),
        _semantic_type_policy(
            "emperor.layers._composition.recurrent.config.InnerThinkingRecurrentConfig",
            fallback_description="Token-selective recurrence with a full first pass and masked updates.",
        ),
        _semantic_type_policy(
            "emperor.layers._composition.recurrent.config.RecurrentCompressionConfig",
            fallback_description="Compress recurrent transition inputs and recover their original positions.",
        ),
        _semantic_type_policy(
            "emperor.layers._composition.recurrent.runtime.projection.RecurrentProjection",
            fallback_description="Applies the same feature projection at each reasoning step.",
        ),
        _semantic_type_policy(
            "emperor.layers._composition.recurrent.variants.denoised_blocks.codec.ThoughtBlockCodec",
            fallback_description="Encodes features into latent blocks and decodes them back into features.",
        ),
        _semantic_type_policy(
            "emperor.layers._composition.recurrent.variants.evolving_graph.referral.EdgeAddresses",
            fallback_description="Assigns each outgoing edge a distribution over valid target nodes.",
        ),
        _semantic_type_policy(
            "emperor.layers._composition.recurrent.variants.evolving_graph.referral.EdgeAugmentedAttention",
            fallback_description="Combines node similarity and edge probabilities to weight incoming messages.",
        ),
        _semantic_type_policy(
            "emperor.layers._composition.recurrent.variants.evolving_graph.referral.EdgeReferral",
            fallback_description="Updates an edge by following connections through an intermediate node.",
        ),
        _semantic_type_policy(
            "emperor.layers._composition.recurrent.variants.fixed_point.solver.DampedFixedPointSolver",
            fallback_description="Adjusts the update size and checks convergence separately for each example.",
        ),
        _semantic_type_policy(
            "emperor.layers._composition.recurrent.variants.guided_particles.search.ParticleSearch",
            fallback_description="Updates particle weights and resamples candidates when the weights become concentrated.",
        ),
        _semantic_type_policy(
            "emperor.layers._composition.recurrent.variants.synchrony.neurons.PairAccumulator",
            fallback_description="Tracks how pairs of neurons activate together over time.",
        ),
        _semantic_type_policy(
            "emperor.layers._composition.recurrent.variants.synchrony.neurons.PrivateNeuronModels",
            fallback_description="Updates each neuron from its own recent history.",
        ),
        _semantic_type_policy(
            "emperor.layers._pipeline.delegates.normalization_variants.DynamicErf",
            fallback_description="Derf: weight * erf(alpha * x + shift) + bias.",
        ),
        _semantic_type_policy(
            "emperor.layers._pipeline.delegates.normalization_variants.DynamicISRU",
            fallback_description="Experimental DyISRU: sqrt(C) * x / sqrt(beta + x**2), then affine.",
        ),
        _semantic_type_policy(
            "emperor.layers._pipeline.delegates.normalization_variants.DynamicTanh",
            fallback_description="DyT: weight * tanh(alpha * x) + bias, with scalar alpha initially 0.5.",
        ),
        _semantic_type_policy(
            "emperor.layers._pipeline.delegates.normalization_variants.ElementwiseNormalization",
            fallback_description="Share feature validation, affine parameters, and precision handling.",
        ),
        _semantic_type_policy(
            "emperor.layers._stack.shared_controllers.LayerStackSharedControllers",
            fallback_description="Own stack-wide controller construction, validation, and binding.",
        ),
        _semantic_type_policy(
            "emperor.neuron._cluster.model.NeuronGrid",
            fallback_description="Registered neurons in checkpoint order. Only Neurons are added to the grid.",
        ),
        _semantic_type_policy(
            "emperor.neuron._neuron.core.Neuron",
            fallback_description="Compose signal processing, memory, and spatial routing for one neuron.",
        ),
        _semantic_type_policy(
            "emperor.neuron._terminal.routing.delegate.RoutingTreeDelegate",
            fallback_description="Own and execute an independently parameterized spatial routing tree.",
        ),
        _semantic_type_policy(
            "emperor.neuron._terminal.routing.node.RoutingTreeNode",
            fallback_description="Own one direction or leaf sampler and route its selected input rows.",
        ),
        _semantic_type_policy(
            "emperor.nn._module.Module",
            fallback_description="The base class of models.",
        ),
        _semantic_type_policy(
            "emperor.transformer._feed_forward.variants.swiglu.SwiGLUFeedForward",
            fallback_description="Three native dense, bias-free projections implementing SwiGLU.",
        ),
        _semantic_type_policy(
            "emperor.transformer.hierarchical._config.HierarchicalLanguageModelConfig",
            fallback_description="Supplied encoder, causal backbone and byte head; no word vocabulary.",
        ),
        _semantic_type_policy(
            "emperor.transformer.hierarchical._language_model.HierarchicalLanguageModel",
            fallback_description="Compose independent token encoding, causal context, and byte prediction.",
        ),
        _semantic_type_policy(
            "emperor.transformer.sequence_expansion._block.SequenceExpansionBlockLayer",
            fallback_description="Expand before residual capture, committing state only after the block succeeds.",
        ),
        _semantic_type_policy(
            "emperor.transformer.sequence_expansion._model.SequenceExpansion",
            fallback_description="Predict per-sample growth and place generated positions after valid tokens.",
        ),
        _semantic_type_policy(
            "models._adaptive_linear_template.AdaptiveLinearLayerTemplateConfig",
            fallback_description="Construct a concrete configuration when the owning layer supplies dimensions.",
        ),
        _semantic_type_policy(
            "models._image_patches.ImagePatchStages",
            fallback_description="Expose the native encoder schedule to both reconstruction and head selection.",
        ),
        _semantic_type_policy(
            "models.mlp_mixer.expert_linear_adaptive._text_model.MaskedWordModel",
            fallback_description="Reuse the shared pretraining task, never a sibling Model Package.",
        ),
        _semantic_type_policy(
            "models.mlp_mixer.expert_linear_adaptive.experiment_config.MaskedWordExperimentConfig",
            fallback_description="Package-owned text boundary; independent of the image classifier.",
        ),
        _semantic_type_policy(
            "models.vit._classification_reconstruction.ImageClassificationReconstruction",
            fallback_description="Share normalized ViT features between class and masked RGB readouts.",
        ),
    )
)

__all__ = [
    "DEFAULT_RESIDUAL_MODEL_DESCRIPTION",
    "DEFAULT_RESIDUAL_OPTION_DESCRIPTION",
    "PROJECT_MODEL_DESCRIPTION",
    "SEMANTIC_TYPE_CATALOG",
    "SemanticTypeCatalog",
    "SemanticTypePolicy",
]
