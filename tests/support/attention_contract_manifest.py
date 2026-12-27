"""Traceability manifest for the complete ``emperor.attention`` package."""


def class_contract(responsibilities, test_module):
    return {
        "responsibilities": tuple(responsibilities),
        "tests": (test_module.removeprefix("tests."),),
    }


def module_contract(responsibilities, test_module, **classes):
    return {
        "responsibilities": tuple(responsibilities),
        "tests": (test_module.removeprefix("tests."),),
        "classes": classes,
    }


EXPORT_TEST = "tests.unit.test_attention_contracts.TestAttentionExports"

ATTENTION_CONTRACT_MANIFEST = {
    "emperor.attention": module_contract(("exports",), EXPORT_TEST),
    "emperor.attention.monitoring": module_contract(
        ("monitoring exports",),
        EXPORT_TEST,
    ),
    "emperor.attention._monitoring": module_contract(
        ("private monitoring exports",),
        EXPORT_TEST,
    ),
    "emperor.attention._config": module_contract(
        ("configuration schema", "build dispatch", "runtime maxima documentation"),
        "tests.unit.test_attention",
        MultiHeadAttentionConfig=class_contract(
            ("defaults", "overrides", "abstract build"),
            "tests.unit.test_attention",
        ),
        SelfAttentionProjectionStrategy=class_contract(
            ("fused mapping", "separate mapping"),
            "tests.unit.test_attention_projector",
        ),
        SelfAttentionConfig=class_contract(
            ("construction", "overrides", "build mapping"),
            "tests.unit.test_attention",
        ),
        IndependentAttentionConfig=class_contract(
            ("construction", "overrides", "build mapping"),
            "tests.unit.test_attention",
        ),
        MixtureAttentionConfig=class_contract(
            ("branch geometry",),
            "tests.unit.test_attention_interface",
        ),
        SoftMixtureAttentionConfig=class_contract(
            ("slot config", "shared keys and values"),
            "tests.unit.test_attention_soft_moe",
        ),
        SparseTopKAttentionConfig=class_contract(
            ("experts", "K/V expert mode", "build mapping"),
            "tests.unit.test_attention_mixture_of_attention_heads",
        ),
        MixerAttentionConfig=class_contract(
            (
                "exact dimensions",
                "explicit layout",
                "nested model selection",
                "per-sample routing",
            ),
            "tests.unit.test_attention_model_mixer",
        ),
        AttentionNormalizerOptions=class_contract(
            ("softmax, sparsemax and alpha-entmax policies",),
            "tests.unit.test_attention_score_policies",
        ),
        LinearAttentionConfig=class_contract(
            ("positive kernel configuration",),
            "tests.unit.test_attention_mixer_boundaries",
        ),
        TokenMixerConfig=class_contract(
            ("layout and self-only options",),
            "tests.unit.test_attention_mixer_boundaries",
        ),
        FourierMixerConfig=class_contract(
            ("FFT axes and normalization",),
            "tests.unit.test_attention_mixer_boundaries",
        ),
        DepthwiseMixerConfig=class_contract(
            ("grid and convolution settings",),
            "tests.unit.test_attention_mixer_boundaries",
        ),
        DifferentialAttentionConfig=class_contract(
            ("paired attention branches and per-head RMS normalization",),
            "tests.unit.test_attention_differential",
        ),
        LearnedTokenMixerConfig=class_contract(
            ("learned pointwise mixer channels",), "tests.unit.test_attention_gmlp"
        ),
        GMLPMixerConfig=class_contract(
            ("spatial gate and channel dimensions",), "tests.unit.test_attention_gmlp"
        ),
        ProjectionTemplates=class_contract(
            ("geometry and fallback resolution for active learned roles",),
            "tests.unit.test_attention_gmlp",
        ),
        RecurrentMixerConfig=class_contract(
            ("explicit recurrent state geometry and channel templates",),
            "tests.unit.test_attention_retention",
        ),
        RetentionConfig=class_contract(
            ("independent per-head fixed decay",), "tests.unit.test_attention_retention"
        ),
        GatedDeltaNetConfig=class_contract(
            ("per-head learned decay and write models",),
            "tests.unit.test_attention_gated_delta",
        ),
        SynthesizerModeOptions=class_contract(
            ("choice of four score modes",), "tests.unit.test_attention_synthesizer"
        ),
        SynthesizerAttentionConfig=class_contract(
            ("position capacity, offset and active projection templates",),
            "tests.unit.test_attention_synthesizer",
        ),
        MambaMixerConfig=class_contract(
            ("selective scan and causal convolution settings",),
            "tests.unit.test_attention_mamba",
        ),
        DynamicConvolutionConfig=class_contract(
            ("token-dependent convolution kernel generation",),
            "tests.unit.test_attention_dynamic_convolution",
        ),
        HyenaMixerConfig=class_contract(
            ("causal long filters and gate settings",),
            "tests.unit.test_attention_hyena",
        ),
        AttentionScoreOptions=class_contract(
            ("dot product or scaled cosine scores",),
            "tests.unit.test_attention_grouped_heads",
        ),
        LinformerAttentionConfig=class_contract(
            ("compressed source capacity and head sharing",),
            "tests.unit.test_attention_linformer",
        ),
        PerformerAttentionConfig=class_contract(
            ("orthogonal feature count, private seed and additive floor",),
            "tests.unit.test_attention_performer",
        ),
        AttentionVariants=class_contract(
            ("allowed config types for self, causal and cross roles",),
            "tests.unit.test_attention_interface",
        ),
    ),
    "emperor.attention._base": module_contract(
        ("attention pipeline", "transactional execution", "public output contract"),
        "tests.unit.test_attention_resolution",
        MultiHeadAttentionAbstract=class_contract(
            ("construction", "validation", "forward orchestration", "abstract guard"),
            "tests.unit.test_attention_contracts",
        ),
        AttentionSettings=class_contract(
            ("shared, parameter-free construction fields for owner validation",),
            "tests.unit.test_attention_interface",
        ),
    ),
    "emperor.attention._state": module_contract(
        ("layer-state mask preservation",),
        "tests.unit.test_attention_contracts",
        AttentionLayerState=class_contract(
            ("hidden state", "padding mask", "attention mask"),
            "tests.unit.test_attention_contracts",
        ),
    ),
    "emperor.attention._runtime": module_contract(
        ("immutable runtime values", "runtime layout helpers"),
        "tests.unit.test_attention_runtime_values",
        AttentionProjectionState=class_contract(
            ("invocation-local loss and routing",),
            "tests.unit.test_attention_invocation",
        ),
        SparseAttentionRouting=class_contract(
            ("assignment order", "skip mask"),
            "tests.unit.test_attention_projector",
        ),
        MultiHeadAttentionInputs=class_contract(
            (
                "direct tensor and mask fields",
                "runtime value preservation",
                "immutable stage replacement",
            ),
            "tests.unit.test_attention_runtime_values",
        ),
        AttentionRuntimeLayout=class_contract(
            ("branch count", "source extension", "real source length"),
            "tests.unit.test_attention_contracts",
        ),
    ),
    "emperor.attention._validation": module_contract(
        ("configuration validation", "runtime errors", "static contracts"),
        "tests.unit.test_attention_validator",
        MultiHeadAttentionValidator=class_contract(
            ("configuration", "runtime tensor", "selected source validation"),
            "tests.unit.test_attention_correctness_regressions",
        ),
        SummaryAttentionValidator=class_contract(
            ("padding and unsupported pair operations",),
            "tests.unit.test_attention_mixer_boundaries",
        ),
    ),
    "emperor.attention._shape_validation": module_contract(
        ("tensor and mask shape validation",),
        "tests.unit.test_attention_validator",
        AttentionValidatorBase=class_contract(
            ("shape", "mask", "exact branches", "static projection validation"),
            "tests.unit.test_attention_validator",
        ),
    ),
    "emperor.attention._grouping_validation": module_contract(
        ("projection grouping",),
        "tests.unit.test_attention_adaptive_grouping",
        AttentionGroupingValidator=class_contract(
            ("adaptive projection grouping", "padding eligibility"),
            "tests.unit.test_attention_adaptive_grouping",
        ),
    ),
    "emperor.attention._monitoring.validation": module_contract(
        ("monitor configuration and callable hooks",),
        "tests.unit.test_attention_monitor",
        AttentionMonitorValidator=class_contract(
            ("logging interval", "history bounds", "observable methods"),
            "tests.unit.test_attention_monitor",
        ),
    ),
    "emperor.attention._monitoring.callback": module_contract(
        (
            "transactional instrumentation lifecycle",
            "logging fallbacks",
            "bounded history",
        ),
        "tests.unit.test_attention_monitor",
        _AttentionTrackingContext=class_contract(
            ("typed metric-emission context",),
            "tests.unit.test_attention_monitor",
        ),
        AttentionMonitorCallback=class_contract(
            ("lifecycle", "cadence", "metric emission", "bounded history"),
            "tests.unit.test_attention_monitor",
        ),
    ),
    "emperor.attention._monitoring.instrumentation": module_contract(
        ("subscription and restoration",),
        "tests.unit.test_attention_monitor",
        AttentionMethodObserver=class_contract(
            ("before-call state", "after-call observation"),
            "tests.unit.test_attention_monitor",
        ),
        _AttentionMethodProbe=class_contract(
            ("single method wrapper", "observer dispatch", "attribute provenance"),
            "tests.unit.test_attention_monitor",
        ),
        AttentionMethodInstrumentation=class_contract(
            ("shared probes", "independent removal", "last-subscriber restoration"),
            "tests.unit.test_attention_monitor",
        ),
    ),
    "emperor.attention._monitoring.tracker": module_contract(
        ("detached observations",),
        "tests.unit.test_attention_monitor",
        AttentionDiagnosticsTracker=class_contract(
            (
                "staged attention observation capture",
                "exact-weight priority",
                "detachment",
            ),
            "tests.unit.test_attention_monitor",
        ),
    ),
    "emperor.attention._monitoring.manager": module_contract(
        ("hook and invocation lifetime",),
        "tests.unit.test_attention_monitor",
        AttentionDiagnosticsTrackerManager=class_contract(
            ("instrumentation attachment", "exact restoration", "cleanup"),
            "tests.unit.test_attention_monitor",
        ),
        _ForwardScope=class_contract(
            ("per-attachment sampling", "forward hook pairing", "stage observation"),
            "tests.unit.test_attention_monitor",
        ),
        _Capture=class_contract(
            ("nested calls", "failure cleanup"),
            "tests.unit.test_attention_monitor",
        ),
    ),
    "emperor.attention._monitoring.diagnostics": module_contract(
        ("pure metric calculation", "approximate fallback", "mask handling"),
        "tests.unit.test_attention_monitor",
        AttentionObservation=class_contract(
            ("typed detached forward-pass values",),
            "tests.unit.test_attention_monitor",
        ),
        AttentionDiagnosticMetrics=class_contract(
            ("typed calculator output",),
            "tests.unit.test_attention_monitor",
        ),
        AttentionMonitorAdapter=class_contract(
            (
                "conservative stage-capture profile",
                "rank-3/rank-4 canonicalization",
            ),
            "tests.unit.test_attention_monitor",
        ),
        ExactAttentionMonitorAdapter=class_contract(
            (
                "self logit and weight-stage capture",
                "standard canonicalization",
            ),
            "tests.unit.test_attention_monitor",
        ),
        AttentionDiagnostics=class_contract(
            ("pure metric calculation", "approximate fallback", "mask handling"),
            "tests.unit.test_attention_monitor",
        ),
    ),
    "emperor.attention._ops": module_contract(("private namespace",), EXPORT_TEST),
    "emperor.attention._ops.batching": module_contract(
        ("explicit layout", "identity preservation", "output restoration"),
        "tests.unit.test_attention_batch_dimension_manager",
        BatchDimensionManager=class_contract(
            ("unbatched", "sequence-first", "batch-first", "runtime-state restoration"),
            "tests.unit.test_attention_batch_dimension_manager",
        ),
    ),
    "emperor.attention._ops.bias": module_contract(
        ("source extension", "neutral mask padding", "bias gradients"),
        "tests.unit.test_attention_key_value_bias",
        KeyValueBias=class_contract(
            ("disabled identity", "head-layout append", "gradient flow"),
            "tests.unit.test_attention_key_value_bias",
        ),
    ),
    "emperor.attention._ops.masking": module_contract(
        (
            "validation",
            "canonicalization",
            "causal generation",
            "mask merge",
            "memory visibility",
        ),
        "tests.unit.test_attention_mask",
        Mask=class_contract(
            (
                "bool masks",
                "additive masks",
                "rectangular masks",
                "no mutation",
                "inherited and explicit memory masks",
            ),
            "tests.unit.test_attention_mask",
        ),
        KeyPaddingMask=class_contract(
            ("padding-only causal scans",), "tests.unit.test_attention_mixer_boundaries"
        ),
    ),
    "emperor.attention._memory": module_contract(
        ("private memory namespace",), EXPORT_TEST
    ),
    "emperor.attention._memory.config": module_contract(
        ("memory generator and grouping configuration",),
        "tests.unit.test_grouped_attention_memory",
        AttentionSourceMemoryConfig=class_contract(
            (
                "independent generator",
                "context grouping",
                "inferred embedding width",
                "registry construction and overrides",
                "source-memory capacity and construction interface",
            ),
            "tests.unit.test_grouped_attention_memory",
        ),
    ),
    "emperor.attention._memory.validation": module_contract(
        ("memory configuration and tensor contracts",),
        "tests.unit.test_attention_memory_contracts",
        AttentionSourceMemoryValidator=class_contract(
            ("memory dimensions", "token independence", "self-attention restriction"),
            "tests.unit.test_attention_source_memory",
        ),
    ),
    "emperor.attention._memory.context": module_contract(
        ("independent sequence contexts", "runtime chunk divisibility"),
        "tests.unit.test_grouped_attention_memory",
        MemoryContext=class_contract(
            ("group reduction", "padding exclusion", "valid chunk selection"),
            "tests.unit.test_grouped_attention_memory",
        ),
    ),
    "emperor.attention._memory.masking": module_contract(
        ("context visibility", "causal masking", "explicit memory masking"),
        "tests.unit.test_grouped_attention_memory",
        GroupedMemoryMask=class_contract(
            ("configured mask extension", "context visibility", "branch expansion"),
            "tests.unit.test_grouped_attention_memory",
        ),
    ),
    "emperor.attention._ops.processing": module_contract(
        ("relative logits", "output projection", "abstract dispatch"),
        "tests.unit.test_attention_processor",
        MaskedAttentionProcessor=class_contract(
            ("safely normalized weights", "dropout order"),
            "tests.unit.test_attention_processor",
        ),
        ProcessorBase=class_contract(
            ("dimension resolution", "relative source topology", "abstract guard"),
            "tests.unit.test_attention_processor",
        ),
    ),
    "emperor.attention._ops.projection": module_contract(
        (
            "projection construction",
            "state loss accumulation",
            "abstract dispatch",
            "temporary memory sources",
        ),
        "tests.unit.test_attention_projector",
        ProjectorBase=class_contract(
            (
                "query/key/value dimensions",
                "output projection",
                "auxiliary loss lifecycle",
                "source memory composition and shared K/V sources",
            ),
            "tests.unit.test_attention_projector",
        ),
        SeparateQKVProjector=class_contract(
            ("separate QKV projections and invocation-local losses",),
            "tests.unit.test_attention_projector",
        ),
        ProjectionPlan=class_contract(
            ("active-row dispatch and role-specific child losses",),
            "tests.unit.test_attention_projection_roles",
        ),
    ),
    "emperor.attention._ops.reshaping": module_contract(
        ("head layouts", "static replacement", "abstract dispatch"),
        "tests.unit.test_attention_contracts",
        ReshaperBase=class_contract(
            ("head dimensions", "identity pre-attention path", "abstract guard"),
            "tests.unit.test_attention_contracts",
        ),
        AttentionReshaper=class_contract(
            ("query reshape", "independent key/value widths", "static selection"),
            "tests.unit.test_attention_projector",
        ),
    ),
    "emperor.attention._ops.zero_attention": module_contract(
        ("zero source extension", "neutral mask padding"),
        "tests.unit.test_attention_zero_attention",
        ZeroAttention=class_contract(
            ("disabled identity", "head-layout append", "dtype and device"),
            "tests.unit.test_attention_zero_attention",
        ),
    ),
    "emperor.attention._memory.model": module_contract(
        (
            "memory model construction",
            "independent chunk generation",
            "projected K/V extension",
            "sequence source-memory interface",
        ),
        "tests.unit.test_attention_source_memory",
        AttentionSourceMemory=class_contract(
            (
                "key/value architecture",
                "adaptive and expert execution",
                "routing and auxiliary loss",
            ),
            "tests.unit.test_attention_source_memory",
        ),
    ),
    "emperor.attention._variants": module_contract(("private namespace",), EXPORT_TEST),
    "emperor.attention._variants.independent": module_contract(
        ("private namespace",), EXPORT_TEST
    ),
    "emperor.attention._variants.independent.layer": module_contract(
        ("independent component wiring", "public forward"),
        "tests.unit.test_attention",
        IndependentAttention=class_contract(
            ("cross attention", "static source", "relative positioning"),
            "tests.unit.test_attention_correctness_regressions",
        ),
    ),
    "emperor.attention._variants.independent.processing": module_contract(
        ("scaled-dot-product math", "relative logits", "mask combination"),
        "tests.unit.test_attention_processor",
        IndependentProcessor=class_contract(
            ("exact math", "relative gradients", "mask combination"),
            "tests.unit.test_attention_correctness_regressions",
        ),
    ),
    "emperor.attention._variants.independent.validation": module_contract(
        ("cross-attention validation",),
        "tests.unit.test_attention_validator",
        IndependentAttentionValidator=class_contract(
            ("weight restriction", "key/value compatibility"),
            "tests.unit.test_attention_validator",
        ),
    ),
    "emperor.attention._variants.self_attention": module_contract(
        ("private namespace",), EXPORT_TEST
    ),
    "emperor.attention._variants.self_attention.layer": module_contract(
        ("self-attention component wiring", "public forward"),
        "tests.unit.test_attention",
        SelfAttention=class_contract(
            (
                "identical query/key/value inputs",
                "returned weights",
                "source extensions",
            ),
            "tests.unit.test_attention_correctness_regressions",
        ),
    ),
    "emperor.attention._variants.self_attention.processing": module_contract(
        ("scaled dot-product math", "weights", "relative logits", "dropout"),
        "tests.unit.test_attention_processor",
        SelfAttentionProcessor=class_contract(
            (
                "raw masked logits",
                "normalized weights",
                "post-dropout weights",
                "weight formatting",
                "relative source topology",
            ),
            "tests.unit.test_attention_processor",
        ),
    ),
    "emperor.attention._variants.self_attention.projection": module_contract(
        ("fused and separate projections", "output projection"),
        "tests.unit.test_attention_projector",
        SelfAttentionProjector=class_contract(
            ("fused split", "separate projections", "gradient flow"),
            "tests.unit.test_attention_projector",
        ),
    ),
    "emperor.attention._variants.self_attention.validation": module_contract(
        ("self-attention identity", "projection constraints"),
        "tests.unit.test_attention_variant_contracts",
        SelfAttentionValidator=class_contract(
            (
                "query/key/value identity",
                "equal dimensions",
                "recurrent restriction",
            ),
            "tests.unit.test_attention_validator",
        ),
    ),
    "emperor.attention._variants.mixture": module_contract(
        ("private namespace",), EXPORT_TEST
    ),
    "emperor.attention._variants.mixture.config_validation": module_contract(
        ("branch configuration",),
        "tests.unit.test_multi_head_attention_validator_adapter",
        MixtureAttentionConfigValidator=class_contract(
            ("required expert settings",),
            "tests.unit.test_multi_head_attention_validator_adapter",
        ),
    ),
    "emperor.attention._variants.mixture.layer": module_contract(
        ("mixture component wiring", "public forward"),
        "tests.unit.test_attention_mixture_of_attention_heads",
        MixtureAttention=class_contract(
            ("shared geometry and masks",),
            "tests.unit.test_attention_mixture_of_attention_heads",
        ),
        SoftMixtureAttention=class_contract(
            ("slot projections", "token reconstruction"),
            "tests.unit.test_attention_soft_moe",
        ),
        SparseTopKAttention=class_contract(
            ("shared K/V", "expert K/V", "auxiliary loss"),
            "tests.unit.test_attention_mixture_of_attention_heads",
        ),
    ),
    "emperor.attention._variants.mixture.bias": module_contract(
        ("shared and expert bias extension",),
        "tests.unit.test_attention_mixture_of_attention_heads",
        MixtureOfAttentionHeadsKeyValueBias=class_contract(
            ("shared branches", "expert branches"),
            "tests.unit.test_attention_mixture_of_attention_heads",
        ),
    ),
    "emperor.attention._variants.mixture.masking": module_contract(
        ("expert mask normalization", "mask validation", "merge"),
        "tests.unit.test_attention_mixture_of_attention_heads",
        MixtureOfAttentionHeadsMask=class_contract(
            ("standard branches", "expert branches", "padding expansion"),
            "tests.unit.test_attention_mixture_of_attention_heads",
        ),
    ),
    "emperor.attention._variants.mixture.monitoring": module_contract(
        ("mixture attention-stage capture", "rank-5 canonicalization"),
        "tests.unit.test_attention_monitor",
        MixtureAttentionMonitorAdapter=class_contract(
            ("mixture capture method", "expert-axis flattening"),
            "tests.unit.test_attention_monitor",
        ),
    ),
    "emperor.attention._variants.mixture.processing": module_contract(
        ("expert attention equations", "relative logits", "dropout"),
        "tests.unit.test_attention_processor",
        MixtureOfAttentionHeadsProcessor=class_contract(
            (
                "shared K/V raw logits",
                "expert K/V raw logits",
                "normalized weights",
                "post-dropout weights",
                "relative source topology",
            ),
            "tests.unit.test_attention_mixture_of_attention_heads",
        ),
    ),
    "emperor.attention._variants.mixture.projection": module_contract(
        ("routing", "expert projections", "auxiliary loss"),
        "tests.unit.test_attention_projector",
        SparseTopKAttentionProjector=class_contract(
            ("sample once", "shared K/V", "expert K/V", "output reduction"),
            "tests.unit.test_attention_mixture_of_attention_heads",
        ),
    ),
    "emperor.attention._variants.mixture.reshaping": module_contract(
        ("expert/head axis restoration", "static replacement"),
        "tests.unit.test_attention_mixture_of_attention_heads",
        MixtureOfAttentionHeadsReshaper=class_contract(
            ("shared K/V layout", "expert K/V layout", "unsupported static expert K/V"),
            "tests.unit.test_attention_mixture_of_attention_heads",
        ),
    ),
    "emperor.attention._variants.mixture.validation": module_contract(
        ("expert configuration", "routing", "unsupported combinations"),
        "tests.unit.test_attention_resolution",
        MixtureOfAttentionHeadsValidator=class_contract(
            ("shared branch shapes",),
            "tests.unit.test_attention_mixture_of_attention_heads",
        ),
        SparseTopKAttentionValidator=class_contract(
            ("nested types", "routing dimensions", "static expert K/V rejection"),
            "tests.unit.test_attention_validator",
        ),
    ),
    "emperor.attention._variants.mixture.soft": module_contract(
        ("soft expert routing", "causal prefix attention", "slot attention"),
        "tests.unit.test_attention_soft_moe",
        SoftMixtureAttentionProjector=class_contract(
            ("slot pooling", "shared projections", "expert reduction"),
            "tests.unit.test_attention_soft_moe",
        ),
        SoftMixtureAttentionProcessor=class_contract(
            ("slot attention", "prefix visibility", "source extensions"),
            "tests.unit.test_attention_soft_moe",
        ),
    ),
    "emperor.attention._variants.mixture.soft_validation": module_contract(
        ("soft attention configuration and runtime restrictions",),
        "tests.unit.test_attention_variant_contracts",
        SoftMixtureAttentionValidator=class_contract(
            ("routing restrictions", "input validation", "mask restrictions"),
            "tests.unit.test_attention_soft_moe",
        ),
    ),
    "emperor.attention._variants.mixture.zero_attention": module_contract(
        ("shared and expert zero extension",),
        "tests.unit.test_attention_mixture_of_attention_heads",
        MixtureOfAttentionHeadsZeroAttention=class_contract(
            ("shared branches", "expert branches"),
            "tests.unit.test_attention_mixture_of_attention_heads",
        ),
    ),
    "emperor.attention._variants.mixer": module_contract(
        ("private namespace",),
        "tests.unit.test_attention_model_mixer",
    ),
    "emperor.attention._variants.mixer.layer": module_contract(
        ("mixer component orchestration", "attention-shaped forward contract"),
        "tests.unit.test_attention_model_mixer",
        MixerAttention=class_contract(
            ("self processing", "model registration", "auxiliary loss"),
            "tests.unit.test_attention_model_mixer",
        ),
    ),
    "emperor.attention._variants.mixer.masking": module_contract(
        ("input exclusion", "output exclusion"),
        "tests.unit.test_attention_mixer_source_memory",
        MixerMask=class_contract(
            ("Boolean and additive masks", "excluded output tokens"),
            "tests.unit.test_attention_mixer_source_memory",
        ),
    ),
    "emperor.attention._variants.mixer.memory": module_contract(
        ("source-memory construction", "source extension"),
        "tests.unit.test_attention_mixer_source_memory",
        MixerSourceMemory=class_contract(
            ("memory-owned generation", "fixed-capacity source extension"),
            "tests.unit.test_attention_mixer_source_memory",
        ),
    ),
    "emperor.attention._variants.mixer.processing": module_contract(
        (
            "mixing configuration and capacity",
            "model ownership",
            "token-axis model execution",
        ),
        "tests.unit.test_attention_model_mixer",
        MixerProcessor=class_contract(
            (
                "model construction",
                "recursive dimension overrides",
                "sequence-shaped token vectors",
                "model-owned input layout",
                "sample-isolated routing and mean loss",
            ),
            "tests.unit.test_attention_model_mixer",
        ),
    ),
    "emperor.attention._variants.mixer.reshaping": module_contract(
        ("token and memory layouts", "fixed capacity", "output restoration"),
        "tests.unit.test_attention_model_mixer",
        MixerReshaper=class_contract(
            ("layout conversion", "sequence padding", "retained output positions"),
            "tests.unit.test_attention_model_mixer",
        ),
    ),
    "emperor.attention._variants.mixer.validation": module_contract(
        ("mixer-attention configuration and runtime validation",),
        "tests.unit.test_attention_model_mixer",
        MixerAttentionValidator=class_contract(
            (
                "sequence capacity",
                "padding masks",
                "unsupported inputs",
                "nested output contract",
                "cross-example routing constraints",
            ),
            "tests.unit.test_attention_model_mixer",
        ),
    ),
    "emperor.attention._ops.normalization": module_contract(
        ("masked probability simplex, stable thresholds and support derivative",),
        "tests.unit.test_attention_score_policies",
        Entmax=class_contract(
            ("masked probability simplex, stable thresholds and support derivative",),
            "tests.unit.test_attention_score_policies",
        ),
    ),
    "emperor.attention._variants.self_attention.masking": module_contract(
        ("union of local and global visibility with caller and causal exclusions",),
        "tests.unit.test_attention_score_policies",
        WindowMask=class_contract(
            ("union of local and global visibility with caller and causal exclusions",),
            "tests.unit.test_attention_score_policies",
        ),
    ),
    "emperor.attention._token_mixer": module_contract(
        ("self-only mixer layout and padding handling",),
        "tests.unit.test_attention_mixer_boundaries",
        TokenMixer=class_contract(
            ("self-only mixer layout and padding handling",),
            "tests.unit.test_attention_mixer_boundaries",
        ),
        LearnedTokenMixer=class_contract(
            ("learned channel projection registration and per-call state",),
            "tests.unit.test_attention_gmlp",
        ),
    ),
    "emperor.attention._token_validation": module_contract(
        ("mixer settings and self-only input validation",),
        "tests.unit.test_attention_mixer_boundaries",
        TokenMixerValidator=class_contract(
            ("mixer settings and self-only input validation",),
            "tests.unit.test_attention_mixer_boundaries",
        ),
        LearnedTokenMixerValidator=class_contract(
            ("learned channel grouping and routing checks",),
            "tests.unit.test_attention_gmlp",
        ),
    ),
    "emperor.attention._variants.linear_attention": module_contract(
        ("positive-feature attention with bounded causal prefix reads",),
        "tests.unit.test_attention_linear_kernel",
    ),
    "emperor.attention._variants.linear_attention.feature_map": module_contract(
        ("positive-feature attention with bounded causal prefix reads",),
        "tests.unit.test_attention_linear_kernel",
        EluFeatureMap=class_contract(
            ("positive-feature attention with bounded causal prefix reads",),
            "tests.unit.test_attention_linear_kernel",
        ),
    ),
    "emperor.attention._variants.linear_attention.layer": module_contract(
        ("positive-feature attention with bounded causal prefix reads",),
        "tests.unit.test_attention_linear_kernel",
        LinearAttention=class_contract(
            ("positive-feature attention with bounded causal prefix reads",),
            "tests.unit.test_attention_linear_kernel",
        ),
    ),
    "emperor.attention._variants.linear_attention.processing": module_contract(
        ("positive-feature attention with bounded causal prefix reads",),
        "tests.unit.test_attention_linear_kernel",
        _CausalProduct=class_contract(
            ("positive-feature attention with bounded causal prefix reads",),
            "tests.unit.test_attention_linear_kernel",
        ),
        LinearAttentionProcessor=class_contract(
            ("positive-feature attention with bounded causal prefix reads",),
            "tests.unit.test_attention_linear_kernel",
        ),
    ),
    "emperor.attention._variants.linear_attention.validation": module_contract(
        ("positive-feature attention with bounded causal prefix reads",),
        "tests.unit.test_attention_linear_kernel",
        LinearAttentionValidator=class_contract(
            ("positive-feature attention with bounded causal prefix reads",),
            "tests.unit.test_attention_linear_kernel",
        ),
    ),
    "emperor.attention._variants.fourier": module_contract(
        ("fixed-length two-axis Fourier mixing and exclusion handling",),
        "tests.unit.test_attention_fourier",
    ),
    "emperor.attention._variants.fourier.layer": module_contract(
        ("fixed-length two-axis Fourier mixing and exclusion handling",),
        "tests.unit.test_attention_fourier",
        FourierMixer=class_contract(
            ("fixed-length two-axis Fourier mixing and exclusion handling",),
            "tests.unit.test_attention_fourier",
        ),
    ),
    "emperor.attention._variants.fourier.validation": module_contract(
        ("fixed-length two-axis Fourier mixing and exclusion handling",),
        "tests.unit.test_attention_fourier",
        FourierMixerValidator=class_contract(
            ("fixed-length two-axis Fourier mixing and exclusion handling",),
            "tests.unit.test_attention_fourier",
        ),
    ),
    "emperor.attention._variants.depthwise": module_contract(
        ("depthwise causal or centered sequence and rectangular-grid filtering",),
        "tests.unit.test_attention_depthwise",
    ),
    "emperor.attention._variants.depthwise.layer": module_contract(
        ("depthwise causal or centered sequence and rectangular-grid filtering",),
        "tests.unit.test_attention_depthwise",
        DepthwiseMixer=class_contract(
            ("depthwise causal or centered sequence and rectangular-grid filtering",),
            "tests.unit.test_attention_depthwise",
        ),
    ),
    "emperor.attention._variants.depthwise.validation": module_contract(
        ("depthwise causal or centered sequence and rectangular-grid filtering",),
        "tests.unit.test_attention_depthwise",
        DepthwiseMixerValidator=class_contract(
            ("depthwise causal or centered sequence and rectangular-grid filtering",),
            "tests.unit.test_attention_depthwise",
        ),
    ),
    "emperor.attention._projection_validation": module_contract(
        (
            "validate allocation-free geometry, routing, loss paths and row independence",
        ),
        "tests.unit.test_attention_projection_roles",
        ProjectionTemplateValidator=class_contract(
            (
                "validate allocation-free geometry, routing, loss paths and row independence",
            ),
            "tests.unit.test_attention_projection_roles",
        ),
    ),
    "emperor.attention._variants.gmlp": module_contract(
        ("causal or bidirectional spatial gating and near-identity initialization",),
        "tests.unit.test_attention_gmlp",
    ),
    "emperor.attention._variants.gmlp.layer": module_contract(
        ("causal or bidirectional spatial gating and near-identity initialization",),
        "tests.unit.test_attention_gmlp",
        GMLPMixer=class_contract(
            (
                "causal or bidirectional spatial gating and near-identity initialization",
            ),
            "tests.unit.test_attention_gmlp",
        ),
        GateLayerNorm=class_contract(
            ("normalization precision after model casting",),
            "tests.unit.test_attention_gmlp",
        ),
    ),
    "emperor.attention._variants.gmlp.validation": module_contract(
        ("causal or bidirectional spatial gating and near-identity initialization",),
        "tests.unit.test_attention_gmlp",
        GMLPMixerValidator=class_contract(
            (
                "causal or bidirectional spatial gating and near-identity initialization",
            ),
            "tests.unit.test_attention_gmlp",
        ),
    ),
    "emperor.attention._variants.differential": module_contract(
        ("paired attention, shared values and signed pre-normalization reads",),
        "tests.unit.test_attention_differential",
    ),
    "emperor.attention._variants.differential.layer": module_contract(
        ("paired attention, shared values and signed pre-normalization reads",),
        "tests.unit.test_attention_differential",
        DifferentialAttention=class_contract(
            ("paired attention, shared values and signed pre-normalization reads",),
            "tests.unit.test_attention_differential",
        ),
    ),
    "emperor.attention._variants.differential.processing": module_contract(
        ("paired attention, shared values and signed pre-normalization reads",),
        "tests.unit.test_attention_differential",
        DifferentialAttentionProcessor=class_contract(
            ("paired attention, shared values and signed pre-normalization reads",),
            "tests.unit.test_attention_differential",
        ),
    ),
    "emperor.attention._variants.differential.validation": module_contract(
        ("paired attention, shared values and signed pre-normalization reads",),
        "tests.unit.test_attention_differential",
        DifferentialAttentionValidator=class_contract(
            ("paired attention, shared values and signed pre-normalization reads",),
            "tests.unit.test_attention_differential",
        ),
    ),
    "emperor.attention._variants.synthesizer": module_contract(
        ("position or query scores with configured rectangular capacities",),
        "tests.unit.test_attention_synthesizer",
    ),
    "emperor.attention._variants.synthesizer.layer": module_contract(
        ("position or query scores with configured rectangular capacities",),
        "tests.unit.test_attention_synthesizer",
        SynthesizerAttention=class_contract(
            ("position or query scores with configured rectangular capacities",),
            "tests.unit.test_attention_synthesizer",
        ),
    ),
    "emperor.attention._variants.synthesizer.processing": module_contract(
        ("position or query scores with configured rectangular capacities",),
        "tests.unit.test_attention_synthesizer",
        SynthesizerProcessor=class_contract(
            ("position or query scores with configured rectangular capacities",),
            "tests.unit.test_attention_synthesizer",
        ),
    ),
    "emperor.attention._variants.synthesizer.projection": module_contract(
        ("position or query scores with configured rectangular capacities",),
        "tests.unit.test_attention_synthesizer",
        SynthesizerProjector=class_contract(
            ("position or query scores with configured rectangular capacities",),
            "tests.unit.test_attention_synthesizer",
        ),
        SynthesizerReshaper=class_contract(
            ("position or query scores with configured rectangular capacities",),
            "tests.unit.test_attention_synthesizer",
        ),
    ),
    "emperor.attention._variants.synthesizer.validation": module_contract(
        ("position or query scores with configured rectangular capacities",),
        "tests.unit.test_attention_synthesizer",
        SynthesizerValidator=class_contract(
            ("position or query scores with configured rectangular capacities",),
            "tests.unit.test_attention_synthesizer",
        ),
    ),
    "emperor.attention._variants.retention": module_contract(
        ("decay-based recurrent retention per head",),
        "tests.unit.test_attention_retention",
    ),
    "emperor.attention._variants.retention.layer": module_contract(
        ("decay-based recurrent retention per head",),
        "tests.unit.test_attention_retention",
        Retention=class_contract(
            ("decay-based recurrent retention per head",),
            "tests.unit.test_attention_retention",
        ),
    ),
    "emperor.attention._variants.retention.validation": module_contract(
        ("decay-based recurrent retention per head",),
        "tests.unit.test_attention_retention",
        RetentionValidator=class_contract(
            ("decay-based recurrent retention per head",),
            "tests.unit.test_attention_retention",
        ),
    ),
    "emperor.attention._variants.gated_delta": module_contract(
        ("learned forgetting and prediction-error write",),
        "tests.unit.test_attention_gated_delta",
    ),
    "emperor.attention._variants.gated_delta.layer": module_contract(
        ("learned forgetting and prediction-error write",),
        "tests.unit.test_attention_gated_delta",
        DeltaWrites=class_contract(
            ("learned forgetting and prediction-error write",),
            "tests.unit.test_attention_gated_delta",
        ),
        GatedDeltaNet=class_contract(
            ("learned forgetting and prediction-error write",),
            "tests.unit.test_attention_gated_delta",
        ),
    ),
    "emperor.attention._variants.gated_delta.validation": module_contract(
        ("learned forgetting and prediction-error write",),
        "tests.unit.test_attention_gated_delta",
        GatedDeltaNetValidator=class_contract(
            ("learned forgetting and prediction-error write",),
            "tests.unit.test_attention_gated_delta",
        ),
    ),
    "emperor.attention._ops.recurrent": module_contract(
        ("explicit recurrent states, reset boundaries and bounded reads",),
        "tests.unit.test_attention_retention",
        MatrixWrites=class_contract(
            ("explicit recurrent states, reset boundaries and bounded reads",),
            "tests.unit.test_attention_retention",
        ),
        RecurrentMixer=class_contract(
            ("explicit recurrent states, reset boundaries and bounded reads",),
            "tests.unit.test_attention_retention",
        ),
        StreamingMixer=class_contract(
            ("shared state precision and reset handling for streaming mixers",),
            "tests.unit.test_attention_mamba",
        ),
    ),
    "emperor.attention._ops.recurrent_validation": module_contract(
        ("explicit recurrent states, reset boundaries and bounded reads",),
        "tests.unit.test_attention_retention",
        RecurrentMixerValidator=class_contract(
            ("explicit recurrent states, reset boundaries and bounded reads",),
            "tests.unit.test_attention_retention",
        ),
    ),
    "emperor.attention._variants.self_attention.reshaping": module_contract(
        ("cosine scores and grouped source heads",),
        "tests.unit.test_attention_grouped_heads",
        SelfAttentionReshaper=class_contract(
            ("cosine scores and grouped source heads",),
            "tests.unit.test_attention_grouped_heads",
        ),
    ),
    "emperor.attention._variants.linformer": module_contract(
        ("feature-first source compression with learned slot projections",),
        "tests.unit.test_attention_linformer",
    ),
    "emperor.attention._variants.linformer.layer": module_contract(
        ("feature-first source compression with learned slot projections",),
        "tests.unit.test_attention_linformer",
        LinformerAttention=class_contract(
            ("feature-first source compression with learned slot projections",),
            "tests.unit.test_attention_linformer",
        ),
    ),
    "emperor.attention._variants.linformer.processing": module_contract(
        ("feature-first source compression with learned slot projections",),
        "tests.unit.test_attention_linformer",
        LinformerProcessor=class_contract(
            ("feature-first source compression with learned slot projections",),
            "tests.unit.test_attention_linformer",
        ),
    ),
    "emperor.attention._variants.linformer.validation": module_contract(
        ("feature-first source compression with learned slot projections",),
        "tests.unit.test_attention_linformer",
        LinformerValidator=class_contract(
            ("feature-first source compression with learned slot projections",),
            "tests.unit.test_attention_linformer",
        ),
    ),
    "emperor.attention._variants.mamba": module_contract(
        ("selective states and a streaming causal filter",),
        "tests.unit.test_attention_mamba",
    ),
    "emperor.attention._variants.mamba.convolution": module_contract(
        ("selective states and a streaming causal filter",),
        "tests.unit.test_attention_mamba",
        CausalConvolution=class_contract(
            ("selective states and a streaming causal filter",),
            "tests.unit.test_attention_mamba",
        ),
    ),
    "emperor.attention._variants.mamba.layer": module_contract(
        ("selective states and a streaming causal filter",),
        "tests.unit.test_attention_mamba",
        MambaState=class_contract(
            ("selective states and a streaming causal filter",),
            "tests.unit.test_attention_mamba",
        ),
        MambaMixer=class_contract(
            ("selective states and a streaming causal filter",),
            "tests.unit.test_attention_mamba",
        ),
    ),
    "emperor.attention._variants.mamba.scan": module_contract(
        ("selective states and a streaming causal filter",),
        "tests.unit.test_attention_mamba",
        SelectiveScan=class_contract(
            ("selective states and a streaming causal filter",),
            "tests.unit.test_attention_mamba",
        ),
    ),
    "emperor.attention._variants.mamba.validation": module_contract(
        ("selective states and a streaming causal filter",),
        "tests.unit.test_attention_mamba",
        MambaMixerValidator=class_contract(
            ("selective states and a streaming causal filter",),
            "tests.unit.test_attention_mamba",
        ),
    ),
    "emperor.attention._variants.hyena": module_contract(
        ("implicit long causal filters and channel gates",),
        "tests.unit.test_attention_hyena",
    ),
    "emperor.attention._variants.hyena.layer": module_contract(
        ("implicit long causal filters and channel gates",),
        "tests.unit.test_attention_hyena",
        HyenaMixer=class_contract(
            ("implicit long causal filters and channel gates",),
            "tests.unit.test_attention_hyena",
        ),
    ),
    "emperor.attention._variants.hyena.processing": module_contract(
        ("implicit long causal filters and channel gates",),
        "tests.unit.test_attention_hyena",
        HyenaRecurrence=class_contract(
            ("implicit long causal filters and channel gates",),
            "tests.unit.test_attention_hyena",
        ),
    ),
    "emperor.attention._variants.hyena.validation": module_contract(
        ("implicit long causal filters and channel gates",),
        "tests.unit.test_attention_hyena",
        HyenaMixerValidator=class_contract(
            ("implicit long causal filters and channel gates",),
            "tests.unit.test_attention_hyena",
        ),
    ),
    "emperor.attention._variants.dynamic_convolution": module_contract(
        ("dynamic local convolution per token and group",),
        "tests.unit.test_attention_dynamic_convolution",
    ),
    "emperor.attention._variants.dynamic_convolution.layer": module_contract(
        ("dynamic local convolution per token and group",),
        "tests.unit.test_attention_dynamic_convolution",
        DynamicConvolution=class_contract(
            ("dynamic local convolution per token and group",),
            "tests.unit.test_attention_dynamic_convolution",
        ),
    ),
    "emperor.attention._variants.dynamic_convolution.validation": module_contract(
        ("dynamic local convolution per token and group",),
        "tests.unit.test_attention_dynamic_convolution",
        DynamicConvolutionValidator=class_contract(
            ("dynamic local convolution per token and group",),
            "tests.unit.test_attention_dynamic_convolution",
        ),
    ),
    "emperor.attention._variants.performer": module_contract(
        ("positive orthogonal features and explicit reproducible redraws",),
        "tests.unit.test_attention_performer",
    ),
    "emperor.attention._variants.performer.feature_map": module_contract(
        ("positive orthogonal features and explicit reproducible redraws",),
        "tests.unit.test_attention_performer",
        FavorFeatureMap=class_contract(
            ("positive orthogonal features and explicit reproducible redraws",),
            "tests.unit.test_attention_performer",
        ),
    ),
    "emperor.attention._variants.performer.layer": module_contract(
        ("positive orthogonal features and explicit reproducible redraws",),
        "tests.unit.test_attention_performer",
        PerformerAttention=class_contract(
            ("positive orthogonal features and explicit reproducible redraws",),
            "tests.unit.test_attention_performer",
        ),
    ),
    "emperor.attention._variants.performer.processing": module_contract(
        ("positive orthogonal features and explicit reproducible redraws",),
        "tests.unit.test_attention_performer",
        PerformerAttentionProcessor=class_contract(
            ("positive orthogonal features and explicit reproducible redraws",),
            "tests.unit.test_attention_performer",
        ),
    ),
    "emperor.attention._variants.performer.validation": module_contract(
        ("positive orthogonal features and explicit reproducible redraws",),
        "tests.unit.test_attention_performer",
        PerformerAttentionValidator=class_contract(
            ("positive orthogonal features and explicit reproducible redraws",),
            "tests.unit.test_attention_performer",
        ),
    ),
    "emperor.attention._ops.projection_mask": module_contract(
        (
            "resolve per-head exclusions and protect stacked projections before and after each read",
        ),
        "tests.unit.test_attention_projection_roles",
        ProjectionMask=class_contract(
            (
                "resolve per-head exclusions and protect stacked projections before and after each read",
            ),
            "tests.unit.test_attention_projection_roles",
        ),
    ),
}


__all__ = ["ATTENTION_CONTRACT_MANIFEST"]
