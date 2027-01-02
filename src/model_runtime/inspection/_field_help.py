EXPLICIT_FIELD_DESCRIPTIONS = {
    **{
        f"{prefix}RECURRENT_VARIANT_CONFIG": (
            "Optional JSON settings for the selected reasoning method. "
            'Use its class name as "type" and put role projections or an optional '
            'replacement "block_config" inside this object. Set the iteration '
            "schedule on the package. Leave blank for method defaults."
        )
        for prefix in ("", "ATTN_", "FF_")
    },
    **{
        f"{prefix}RECURRENT_COMPOSITION_OPTION": (
            "Choose how the recurrent state evolves. Compatible reasoning methods "
            "reuse the processing stack selected for this stage."
        )
        for prefix in ("", "ATTN_", "FF_")
    },
    **{
        f"{prefix}RECURRENT_{role}_BLOCK_CONFIG": (
            f"Optional HRM {role.lower()} transition. Supply a JSON configuration "
            "with a registered type and matching feature width and layout. "
            + (
                "Leave blank to inherit the broadcast role or package block."
                if prefix in ("ENCODER_", "DECODER_")
                else "Leave blank to build an independent copy of the package block."
            )
        )
        for prefix in ("", "ATTN_", "FF_", "ENCODER_", "DECODER_")
        for role in ("HIGH", "LOW")
    },
    "RECURRENT_HIGH_CYCLES": "Maximum high updates per visit. Growth counts high cycles.",
    "RECURRENT_LOW_CYCLES": "Low updates before every high update. Each low update receives the fixed input.",
    "CLUSTER_REGIONS": (
        "Enter a JSON object with named encoder overrides under models and assign "
        "them to core, rings, shells or ordered boxes. An assignment can include "
        "evolution and learning settings. Leave empty for a uniform cluster."
    ),
    "CLUSTER_HALTING_OWNER": (
        "CLUSTER shares one route controller. WINNING_NEURON uses the occupied "
        "winner's predictor on the mixed response."
    ),
    "CLUSTER_HALTING_GRANULARITY": (
        "SEQUENCE scores the pooled mixture once per image. TOKEN scores each live "
        "position separately with the winning Neuron's ACT gate. All positions share "
        "one route and keep their original order."
    ),
    "RECURRENT_HALTING_MODEL_OPTION": (
        "Choose LINEAR, LINEAR_STACK or ADAPTIVE_LINEAR for the per-position ACT predictor."
    ),
    "CLUSTER_RESIDUAL_QUERY_MODEL_OPTION": (
        "Generate each occupied branch's history query after restoring its positions. "
        "Leave blank without a custom model to use a learned vector."
    ),
    **{
        f"{prefix}_MODEL_CONFIG": (
            "Supply a custom linear or layer stack query with matching input and output width. "
            "Leave the projection selector and scoped stack settings blank."
        )
        for prefix in ("RESIDUAL_QUERY", "CLUSTER_RESIDUAL_QUERY")
    },
    **{
        f"{prefix}_{name}": detail
        for prefix in (
            "RECURRENT_HALTING",
            "CLUSTER_HALTING",
            "RESIDUAL_QUERY",
            "CLUSTER_RESIDUAL_QUERY",
        )
        for name, detail in {
            "WEIGHT_MIXTURE_NUM_EXPERTS": "Number of learned matrices in this projection's matrix mixture.",
            "ADAPTIVE_GENERATOR_STACK_NUM_LAYERS": "Depth of this projection's generator network. Independent of predictor or query depth.",
            "GENERATOR_DEPTH": "Factor generation depth for compatible dynamic weights. For matrix mixtures set adaptive generator stack num layers.",
            "WEIGHT_GENERATOR_STACK_NUM_LAYERS": "Override the shared generator depth for this role's dynamic weights.",
            "BIAS_GENERATOR_STACK_NUM_LAYERS": "Override the shared generator depth for this role's dynamic bias.",
        }.items()
    },
    "RECURRENT_RESIDUAL_SHARE_MODEL_FLAG": (
        "Reuse one query generator and key RMSNorm across recurrent steps. "
        "Each step computes a fresh query from its restored output."
    ),
    "RESIDUAL_QUERY_MODEL_OPTION": (
        "Choose the projection that generates Attention Residual queries. "
        "Leave unset to use the existing residual linear stack."
    ),
    "RESIDUAL_QUERY_ADAPTIVE_GENERATOR_STACK_WEIGHTED_RESIDUAL_FLAG": (
        "Learn one sigmoid-weighted residual per width-preserving layer of the "
        "adaptive query generator. The final layer also requires output "
        "postprocessing. Disabled by default."
    ),
    **{
        f"{prefix}_COMPRESSION_OPTION": (
            "Choose how to form compact slots. SOFT_SLOT is the default. TOKEN_MIXER "
            "on sequences needs fixed, unpadded image positions. SUPER_TOKEN needs "
            "the original patch grid. Selecting a method alone leaves compression disabled."
        )
        for prefix in ("LAYER", "STACK", "RECURRENT", "CLUSTER_NUCLEUS")
    },
    **{
        f"{prefix}_COMPRESSION_CONFIG": (
            "Choose a concrete type such as SoftClusterCompressionConfig or "
            "LocalProjectionCompressionConfig and set max_slots. The type selects "
            "compression and native restoration. CompressionConfig also accepts "
            "option and nested method_config settings. "
            "Sequence decoder_config accepts CrossAttentionDecoderConfig or TokenFuserDecoderConfig. "
            "TOKEN_MIXER uses compression_model_config and decompression_model_config. "
            "For fixed images with PRESERVE_AND_APPEND, set generator_model_config "
            "to customize the model that generates the remaining positions."
        )
        for prefix in ("LAYER", "STACK", "RECURRENT", "CLUSTER_NUCLEUS")
    },
    **{
        f"{prefix}_COMPRESSION_RESTORATION_OPTION": (
            "DECOMPRESS restores all positions by default. PRESERVE_AND_APPEND keeps "
            "the processed slots first and generates the remaining positions from them. "
            "Appending requires fixed, unpadded images and a fixed slot count."
        )
        for prefix in ("LAYER", "STACK", "RECURRENT", "CLUSTER_NUCLEUS")
    },
    **{
        f"{prefix}_COMPRESSION_DECODER_OPTION": (
            "Leave blank for the method's native recovery. CROSS_ATTENTION reads processed "
            "slots from original-position queries. TOKEN_FUSER predicts independent sigmoid "
            "gates for each slot. Both require DECOMPRESS."
        )
        for prefix in ("LAYER", "STACK", "RECURRENT", "CLUSTER_NUCLEUS")
    },
    **{
        f"{prefix}_COMPRESSION_GENERATOR_GATE_FLAG": (
            "Scale only the appended positions by a learned scalar initialized to 0.01. "
            "Disabled by default. Equal input and slot counts skip generation and gating."
        )
        for prefix in ("LAYER", "STACK", "RECURRENT", "CLUSTER_NUCLEUS")
    },
    **{
        f"{prefix}_COMPRESSION_SHARE_PARAMETERS_FLAG": (
            "Generate a single set of adaptive weights and biases per image and projection "
            "across channel rows. Requires an adaptive token projection or append generator."
        )
        for prefix in ("RECURRENT", "CLUSTER_NUCLEUS")
    },
    "LAYER_COMPRESSION_SLOTS": "Positive feature width or token count inside each processing layer. Leave blank to disable.",
    "STACK_COMPRESSION_SLOTS": "Positive feature width or token count for one round trip around the whole processing stack.",
    "RECURRENT_COMPRESSION_SLOTS": "Positive slot count inside each recurrent transition. Requires recurrence.",
    "CLUSTER_NUCLEUS_COMPRESSION_SLOTS": "Maximum tokens inside the Nucleus on each Neuron visit, including any protected positions.",
    "RECURRENT_HALTING_MODEL_CONFIG": (
        "Supply a LayerStackConfig for the recurrent ACT gate. Its layers can use plain or adaptive linear models. "
        "It predicts one logit per active position. Leave blank to use the existing halting stack."
    ),
    "LOCAL_LEARNING_READINESS_MODEL_CONFIG": (
        "Supply a LayerStackConfig for each Neuron's readiness vote. Its layers can use plain or adaptive linear models. "
        "It predicts one logit from a detached summary. Leave blank for a biased linear layer."
    ),
    "CLUSTER_HALTING_OPTION": (
        "Choose weighted halting. Adaptive computation time uses one gate output and zero ponder cost."
    ),
    "CLUSTER_HALTING_MODEL_OPTION": (
        "Choose LINEAR or LINEAR_STACK, or ADAPTIVE_LINEAR for the legacy outer-product shortcut. On ViT, specify a weight option for an explicit adaptive family."
    ),
    "CLUSTER_HALTING_MODEL_CONFIG": (
        "Provide a custom linear, layer or layer stack template. Leave the projection selector empty to use this template."
    ),
    "CLUSTER_HALTING_MODEL_GENERATOR_WIDTH": (
        "Hidden width of the legacy outer-product shortcut generator."
    ),
    "CLUSTER_HALTING_MODEL_GENERATOR_DEPTH": (
        "Layer count of the legacy outer-product shortcut generator."
    ),
    "CLUSTER_NUCLEUS_ACCELERATION_THRESHOLD": (
        "Requires a recurrent Nucleus without weighted halting. During evaluation, stop "
        "after two consecutive second differences below this positive L2 threshold "
        "at every valid position. Leave blank to disable."
    ),
    "CLUSTER_STOPPING_OPTION": (
        "During evaluation, check the current task output after each routing round. "
        "Leave blank for the original exit rule. Training keeps its original round limit."
    ),
    "CLUSTER_STOPPING_MIN_STEPS": (
        "First round eligible for stopping. The entry visit counts as round one."
    ),
    "CLUSTER_STOPPING_ENTROPY_THRESHOLD": (
        "Maximum entropy in nats, exclusive. Low entropy indicates a confident prediction."
    ),
    "CLUSTER_STOPPING_INITIAL_THRESHOLD": (
        "Initial confidence reference for CATE, between zero and one."
    ),
    "CLUSTER_STOPPING_AGREEMENT_STEPS": (
        "Consecutive predictions of the same class needed for full discount. At least two."
    ),
    "CLUSTER_STOPPING_DISCOUNT": (
        "Threshold multiplier after full agreement, between zero and one."
    ),
    "CLUSTER_STOPPING_SMOOTHING": (
        "Weight of current confidence in the moving reference, between zero and one."
    ),
    "DECODER_TOKEN_KL_THRESHOLD": (
        "Select each token at the first divergence below this positive threshold. Later decoder steps retain its attention context."
    ),
    "CLUSTER_STOPPING_SCALE": (
        "Divide classification logits by this positive scale before taking softmax. Select using held-out data."
    ),
    "CLUSTER_STOPPING_THRESHOLD": (
        "Exit when the largest scaled class probability strictly exceeds this threshold in [0,1]. Select using held-out data."
    ),
    "CLUSTER_STOPPING_CONFIDENCE_THRESHOLD": (
        "Minimum top class probability of the current answer."
    ),
    "CLUSTER_STOPPING_JS_THRESHOLD": (
        "Maximum mean Jensen–Shannon divergence between adjacent predictions in the window."
    ),
    "CLUSTER_STOPPING_WINDOW": (
        "Number of successive answers to compare, at least two."
    ),
    "CLUSTER_STOPPING_DISTANCE_THRESHOLD": (
        "During masked-image pretraining evaluation, stop when the mean squared change in aligned reconstructed patches falls below this positive threshold."
    ),
    "CLUSTER_STOPPING_KL_THRESHOLD": (
        "Maximum divergence in nats, exclusive. Confidence stability compares current to previous from round two. Raven compares previous to current, starting with a uniform prior."
    ),
    "CLUSTER_TERMINAL_ROUTER_MODEL_CONFIG": (
        "Sets the projection as JSON, for example AdaptiveLinearLayerConfig "
        "with input-dependent weights and biases. Individual stack fields "
        "require LayerStackConfig and override its settings."
    ),
    "CLUSTER_ENTRY_ROUTER_MODEL_CONFIG": (
        "Supplies the entry projection as a model configuration in JSON. "
        "The initial entry plane determines its output width."
    ),
    "CLUSTER_ENTRY_TOP_K": (
        "Sets the number of initial routes independently of Terminal top-k. "
        "Leave blank to use Terminal top-k up to the number of entry positions."
    ),
    "CLUSTER_TERMINAL_ROUTER_OPTION": (
        "Leave blank for the default learned router. BRANCH learns a binary "
        "tree and selects destinations by path probability. CENTROID uses "
        "cosine similarity and moving averages without a learned projection."
    ),
    "CLUSTER_TERMINAL_CENTROID_GAIN": (
        "Sets the size of the ranking bias update. Zero freezes the biases "
        "while centroids still update. Defaults to 0.001."
    ),
    "CLUSTER_TERMINAL_CENTROID_RETENTION": (
        "Fraction of each assigned centroid to retain when mixing in the "
        "mean of its new inputs. Defaults to 0.99."
    ),
    "CLUSTER_TERMINAL_BALANCING_OPTION": (
        "Selects a balancing rule for each Terminal. Leave blank for ordinary "
        "routing. Balancing requires zero routing and sampler loss weights."
    ),
    "CLUSTER_TERMINAL_BALANCING_GAIN": (
        "Controls how strongly recent route counts adjust the next ranking. "
        "Leave blank to use the selected rule’s default gain."
    ),
    "CLUSTER_TERMINAL_DERIVATIVE_GAIN": (
        "Sets the additional correction when an imbalance worsens. "
        "Zero disables the derivative term."
    ),
    "CLUSTER_TERMINAL_SQUARE_ROOT": (
        "Divide the gain by the square root of the update number by default. "
        "Turn off to divide by the update number itself."
    ),
    "CLUSTER_TERMINAL_HISTOGRAM_BINS": (
        "Sets the number of bins per destination. More bins increase both "
        "quantile resolution and memory use. Defaults to 1000."
    ),
    "CLUSTER_TERMINAL_SELECTION_OPTION": (
        "Chooses destinations jointly for the rows at each Terminal during "
        "training. Leave blank for ordinary top-k selection."
    ),
    "CLUSTER_TERMINAL_PRICE_ITERATIONS": (
        "Sets the number of updates to destination prices for each training "
        "batch. Evaluation uses the saved prices. Defaults to 14."
    ),
    "CLUSTER_TERMINAL_TRANSPORT_PROBABILITY": (
        "Chance that a training visit uses a detached Sinkhorn plan. "
        "Defaults to 0.001. Evaluation always uses ordinary top-k."
    ),
    "CLUSTER_TERMINAL_TRANSPORT_TEMPERATURE": (
        "Sets the positive Sinkhorn temperature. Lower values favor the "
        "highest scores more strongly. Defaults to 0.5."
    ),
    "CLUSTER_TERMINAL_TRANSPORT_SOFTMAX": (
        "Apply softmax before computing the Sinkhorn plan. Leave off to use "
        "the router logits directly."
    ),
    "UPDATE_OPTION": (
        "BATCH is the default with active feedback. PER_VISIT updates each Neuron "
        "after an eligible packed visit, then applies its exit supervision at batch close."
    ),
    "LOCAL_LEARNING_OPTIMIZER_OPTION": (
        "Chooses the optimizer each Neuron uses for local and supervised steps. "
        "Defaults to ADAM."
    ),
    "LOCAL_LEARNING_LEARNING_RATE": (
        "Sets the learning rate per Neuron optimizer step. Defaults to 0.0001. "
        "Repeated visits can apply several updates within a batch."
    ),
    "LOCAL_LEARNING_WEIGHT_DECAY": (
        "Sets weight decay for active Neuron parameters. Defaults to zero."
    ),
    "LOCAL_LEARNING_GRADIENT_CLIP_VAL": (
        "Limits the combined gradient norm for one Neuron step. "
        "Leave blank or set zero to disable local clipping."
    ),
    "LOCAL_LEARNING_WARMUP_STEPS": (
        "Sets the number of optimizer steps each Neuron uses to reach its full "
        "learning rate. Defaults to zero."
    ),
    "LOCAL_LEARNING_DECAY_RATE": (
        "Multiplies the learning rate after each Neuron optimizer step following "
        "warmup. Defaults to 1 for a constant rate."
    ),
    "RESIDUAL_COEFFICIENT_ACTIVATION": (
        "Activation applied to scalar and model-generated coefficients in weighted "
        "and weighted-blend residuals throughout this model. SIGMOID is recommended "
        "and selected explicitly by the model recipe. DISABLED uses the raw "
        "coefficient; other activations may produce negative or unbounded weights. "
        "This does not change the activation inside the coefficient model."
    ),
    "ATTN_ENABLED_FLAG": (
        "Build self-attention or the selected token mixer. Disable it to keep only "
        "the feedforward sublayer inside each Transformer layer."
    ),
    "ENCODER_ATTN_ENABLED_FLAG": (
        "Build encoder self-attention or its token mixer. The encoder feedforward sublayer stays active."
    ),
    "DECODER_SELF_ATTN_ENABLED_FLAG": (
        "Build decoder self-attention or its token mixer. Cross-attention and the "
        "causal feedforward sublayer stay active."
    ),
    "ATTENTION_OPTION": (
        "Choose the attention or token mixer at model construction. "
        "Leave blank to keep the package default or supply a typed variant configuration."
    ),
    "ATTN_OPTION": (
        "Choose a shared mechanism for the encoder and both decoder paths. "
        "A path-specific selection overrides it."
    ),
    "ENCODER_ATTN_OPTION": "Choose bidirectional self-attention or a token mixer for the encoder.",
    "DECODER_SELF_ATTN_OPTION": "Choose a causal attention or token mixer for decoder input tokens.",
    "DECODER_CROSS_ATTN_OPTION": "Choose how decoder queries read the encoder source sequence.",
    "TOKEN_MIXER_OPTION": (
        "Choose the operation across tokens. Leave blank for the original MLP-Mixer. "
        "The channel block is unchanged."
    ),
    "TOKEN_MIXER_NUM_HEADS": "Number of heads for a token mixer with heads. Defaults to one.",
    **{
        f"{prefix}_{name}": description
        for prefix in (
            "ATTN",
            "ENCODER_ATTN",
            "DECODER_SELF_ATTN",
            "DECODER_CROSS_ATTN",
            "TOKEN_MIXER",
        )
        for name, description in {
            "VARIANT_CONFIG": (
                'Optional JSON template such as {"type":"LinearAttentionConfig","epsilon":0.001}. '
                "The type must match the selector. The parent supplies layout, lengths and embedding width."
            ),
            "WEIGHT_DROPOUT_PROBABILITY": (
                "Dropout on attention weights. Set zero to disable it independently of model dropout. "
                "Mechanisms without probability dropout accept only zero or a blank value."
            ),
            "PROJECTION_MODEL_CONFIG": (
                "Shared JSON model for active projections without an override. Each role builds its own parameters."
            ),
            **{
                f"{role.upper()}_MODEL_CONFIG": (
                    f"JSON model for the {role} projection. Replaces the shared template for this role. "
                    "Omit it if the selected mechanism or fusion strategy has no such projection."
                )
                for role in ("query", "key", "value", "output")
            },
            "PROJECTION_STRATEGY": (
                "SelfAttentionConfig only. Fuse all projections or only keys and values, "
                "or keep them separate for independent templates."
            ),
            "SCORE_MODE": "SelfAttentionConfig only. Select scaled dot product or cosine similarity.",
            "NORMALIZER": "SelfAttentionConfig only. Use softmax, sparsemax or entmax for visible scores.",
            "WINDOW_RADIUS": (
                "Inclusive distance from a query to each local key in self-attention. "
                "Zero keeps the current token. A blank value leaves the window disabled."
            ),
            "NUM_KEY_VALUE_HEADS": (
                "SelfAttentionConfig only. Use one key/value head for multi-query attention "
                "or a divisor of the query head count for grouped-query attention."
            ),
        }.items()
    },
    "ATTN_SOURCE_MEMORY_FLAG": (
        "Enables memory embeddings generated from grouped source chunks. "
        "Set a chunk size to control how many source tokens each embedding summarizes."
    ),
    "ATTN_SOURCE_MEMORY_MODEL_OPTION": (
        "Selects the generator that turns each grouped source chunk into a memory "
        "embedding. Choose a linear projection, a linear stack, or a recurrent linear layer."
    ),
    "ATTN_SOURCE_MEMORY_MODEL_BIAS_FLAG": (
        "Sets whether the linear source-memory generator includes a bias term."
    ),
    "ATTN_SOURCE_MEMORY_GROUPING_MODEL_OPTION": (
        "Selects the scorer for attention grouping or the statistics projection for "
        "mean/std grouping. Choose LINEAR for either learned grouping method."
    ),
    "SEQUENCE_EXPANSION_OWNER": "Choose LAYER before blocks, RECURRENT at entry or completed updates, NEURON before whole-sequence visits, or DISABLED. Blank retains legacy per-block prediction.",
    "SEQUENCE_EXPANSION_FIRST": "First eligible one-based layer, completed update or visit. Layers restart at one on stack reentry.",
    "SEQUENCE_EXPANSION_SKIP": "Number of events skipped between additions. Zero enables every event.",
    "SEQUENCE_EXPANSION_CUTOFF": "Last eligible event, inclusive. Later events keep refining the sequence.",
    "SEQUENCE_EXPANSION_BUDGET": "Maximum total number of latent positions added per example across the hierarchy.",
    "SEQUENCE_EXPANSION_MAX_LENGTH": "Absolute ceiling on valid context plus latent positions. No input is truncated.",
    "SEQUENCE_EXPANSION_FIXED_COUNT": "Request this many positions at each eligible event. Blank uses a learned predictor.",
    "SEQUENCE_EXPANSION_ON_ENTRY": "Expand once on recurrent entry before any transitions. Leave off to grow after completed updates.",
    "SEQUENCE_EXPANSION_ALLOW_STOP": "Allow the predictor to choose zero and stop adding positions for this example.",
    "SEQUENCE_EXPANSION_EXPLORATION": "Training probability of forcing the entire available count for adaptive supervision.",
    "CONTINUATION_LENGTH": "Positive values select joint hierarchical BERT with this many next words. Sequence length sets the observed prefix. Zero retains existing pretraining.",
    "CONTEXT_MASK_PROBABILITY": "Probability of masking each eligible observed word in predictive BERT.",
    "MASKED_WORD_WEIGHT": "Loss weight for reconstructing masked context words.",
    "CONTINUATION_WEIGHT": "Loss weight for predicting held-out words.",
    "COUNT_LOSS_WEIGHT": "Loss weight for the adaptive expansion count predictor.",
    "COUNT_COST": "Per-position penalty subtracted from the geometric mean correct-byte probability for adaptive counts.",
    "SEQUENCE_EXPANSION_FLAG": (
        "Enables latent positions. With no schedule each transformer block predicts its own count. "
        "Set an owner to share one schedule and budget. Defaults to false."
    ),
    "SEQUENCE_EXPANSION_CONFIG": (
        "Supplies a complete SequenceExpansionConfig as structured configuration JSON. "
        "Individual expansion settings override the corresponding fields."
    ),
    "SEQUENCE_EXPANSION_MAX_NEW_TOKENS": (
        "Sets the maximum additions per eligible event before budget and length limits."
    ),
    "SEQUENCE_EXPANSION_MODEL_CONFIG": (
        "Preserves a structured count-predictor configuration from an existing setup. "
        "Use the model option and bias flag to configure a linear predictor."
    ),
    "SEQUENCE_EXPANSION_MODEL_OPTION": (
        "Selects the count predictor. Linear and adaptive predictors can use one layer "
        "or a stack. The block supplies the input width and output count."
    ),
    "SEQUENCE_EXPANSION_MODEL_BIAS_FLAG": (
        "Sets whether the count predictor includes bias. Adaptive predictors require bias."
    ),
    "SEQUENCE_EXPANSION_POSITIONAL_EMBEDDING_CONFIG": (
        "Optionally supplies learned or sinusoidal text positions for generated tokens "
        "as structured JSON. Scheduled expansion uses scaled sinusoids without an explicit table. "
        "Legacy blocks omit position signals by default."
    ),
    "SEQUENCE_EXPANSION_POSITIONAL_EMBEDDING_OPTION": (
        "Selects learned or sinusoidal positions for newly generated tokens. "
        "Choose DISABLED to override inherited positions on a stack."
    ),
    "SEQUENCE_EXPANSION_POSITIONAL_EMBEDDING_NUM_EMBEDDINGS": (
        "Sets the initial positional table capacity for generated tokens."
    ),
    "HIERARCHICAL_EMBEDDING_FLAG": (
        "Enables the hierarchical byte encoder. For BERT, turn off MLM decoder "
        "weight tying to use this embedding."
    ),
    "CONTEXTUAL_EMBEDDING_FLAG": (
        "Enables contextual byte embeddings. For BERT, turn off MLM decoder "
        "weight tying to use this embedding."
    ),
    "BATCH_SIZE": (
        "Sets the number of examples processed in each training batch. Larger "
        "batches can improve throughput but use more memory and change optimizer "
        "dynamics."
    ),
    "NUM_EPOCHS": (
        "Sets the maximum number of full passes over the training dataset. "
        "Training can still stop earlier when trainer limits, early stopping, "
        "or max step settings are active."
    ),
    "LEARNING_RATE": (
        "Sets the optimizer step size for parameter updates. Lower values train "
        "more cautiously; higher values can converge faster but may destabilize "
        "training."
    ),
    "INPUT_DIM": (
        "Defines the flattened input feature dimension expected by the model. "
        "This should match the selected dataset or input projection."
    ),
    "OUTPUT_DIM": (
        "Defines the number of output logits produced by the model. For "
        "classification runs this should match the selected dataset class count."
    ),
    "OBJECTIVE": (
        "Chooses classification on clean labeled images, masked RGB reconstruction "
        "on all seven sources, or both heads on a shared masked view of the six labeled sources."
    ),
    "CLASSIFIER_HEAD_OPTION": (
        "Selects the linear or adaptive projection from the class token to "
        "the 1,140 class logits."
    ),
    "CLASSIFIER_HEAD_BANK_SIZE": (
        "Sets the number of learned matrices in the adaptive class projection."
    ),
    "RECONSTRUCTION_LOSS_WEIGHT": (
        "Scales masked RGB MAE when both heads train together."
    ),
    "OUTPUT_WEIGHT_MIXTURE_NUM_EXPERTS": (
        "Sets how many learned matrices the mixed image classifier combines for "
        "each image's dataset and class predictions."
    ),
    "OUTPUT_WEIGHT_MIXTURE_SCORER_NUM_LAYERS": (
        "Sets the depth of the mixed output head's matrix scorer. One layer "
        "scores linearly. Deeper scorers use normalized GELU hidden layers."
    ),
    "MIXED_IMAGE_HEAD_OPTION": (
        "Selects a linear or adaptive linear head for mixed-image classification. "
        "The head predicts the dataset and its local class from one image."
    ),
    "MIXED_IMAGE_HEAD_BANK_SIZE": (
        "Sets the number of learned matrices in the adaptive head. Leave unset "
        "to use OUTPUT_WEIGHT_MIXTURE_NUM_EXPERTS."
    ),
    "MIXED_IMAGE_HEAD_MATRIX_SCORER_DEPTH": (
        "Sets the number of layers in the scorer that produces the matrix mixing "
        "coefficients. The default uses the legacy scorer depth where supported."
    ),
    "MIXED_IMAGE_HEAD_BIAS_GENERATOR_DEPTH": (
        "Sets the number of layers in the generated bias network. Setting a depth "
        "enables generated bias when the bias option is unset."
    ),
    "MIXED_IMAGE_HEAD_RESIDUAL_OPTION": (
        "Sets the residual connections in the matrix scorer and bias generator. "
        "WEIGHTED learns one scalar weight per hidden layer."
    ),
    "MIXED_IMAGE_HEAD_BIAS_OPTION": (
        "Selects DISABLED, STATIC, or GENERATED bias for the adaptive head. "
        "With no bias override, the head uses the backbone's bias setting."
    ),
    "MIXED_IMAGE_HEAD_ADAPTIVE_CONFIG": (
        "Set the native AdaptiveParameterAugmentationConfig as JSON for the "
        "adaptive mixed-image head. Select and configure weight and bias "
        "generators, normalization, decay, grouping, diagonals, and masks here."
    ),
    "RECONSTRUCTION_HEAD_OPTION": (
        "Selects the linear or adaptive linear projection for masked RGB reconstruction."
    ),
    "RECONSTRUCTION_HEAD_BANK_SIZE": (
        "Sets the number of learned matrices in the adaptive reconstruction head. "
        "When unset, the class and reconstruction task uses its own default. "
        "Standalone masked pretraining can inherit the attention bank size."
    ),
    "RECONSTRUCTION_HEAD_MATRIX_SCORER_DEPTH": (
        "Sets how many layers score the matrices in the adaptive reconstruction head."
    ),
    "RECONSTRUCTION_HEAD_BIAS_GENERATOR_DEPTH": (
        "Sets the number of layers in the adaptive reconstruction head's bias generator."
    ),
    "RECONSTRUCTION_HEAD_RESIDUAL_OPTION": (
        "Sets the residual connections in the matrix scorer and bias generator. "
        "WEIGHTED learns one scalar weight per hidden layer."
    ),
    "RECONSTRUCTION_HEAD_BIAS_OPTION": (
        "Sets the adaptive reconstruction head's bias behavior. Choose DISABLED, STATIC, "
        "or GENERATED, or leave unset to retain the selected model's bias behavior "
        "when available."
    ),
    "RECONSTRUCTION_HEAD_ADAPTIVE_CONFIG": (
        "Set the native AdaptiveParameterAugmentationConfig as JSON for the "
        "adaptive reconstruction head. Select and configure weight and bias "
        "generators, normalization, decay, grouping, diagonals, and masks here."
    ),
    "RECURRENT_GRADIENT_TRANSITION_COUNT": (
        "Reserves an exact gradient suffix for valid inputs. "
        "This prevents ACT predictions. To enable them, leave this unset "
        "and choose a no-gradient prefix. A positive value with smooth growth "
        "selects the source/target branch handoff."
    ),
    "RECURRENT_NO_GRADIENT_TRANSITION_COUNT": (
        "Sets how many initial recurrent transitions run without gradients. "
        "ACT needs more tracked answers than its minimum. TRM and HRM default "
        "to tracking only the last answer. "
        "Explicit zero keeps every executed transition in one autograd chain and, "
        "with smooth growth and no gradient suffix, selects the nested handoff."
    ),
    "RECURRENT_SMOOTH_ITERATION_GROWTH_FLAG": (
        "Controls adjacent-depth interpolation while recurrent depth grows. A "
        "positive gradient suffix uses the source/target branch handoff. Explicit zero for "
        "the no-gradient prefix uses the full-gradient nested handoff."
    ),
    "RUN_TEST_AFTER_FIT": (
        "Controls whether the trainer runs the test loop after fitting finishes. "
        "Disable this for quick smoke tests when you only need to verify training "
        "and validation."
    ),
    "MIXED_IMAGE_SOURCES": (
        "Set a comma-separated list of sources for a mixed image dataset. "
        "Leave it unset to use every source in the selected bundle."
    ),
    "TRAINER_ACCELERATOR": (
        "Selects the hardware backend used by PyTorch Lightning, such as CPU, "
        "GPU, or auto-detection. Use this when forcing a run onto specific "
        "hardware."
    ),
    "TRAINER_DEVICES": (
        "Selects how many devices or which device IDs the trainer should use. "
        "Keep this aligned with the chosen accelerator and available hardware."
    ),
    "TRAINER_GRADIENT_CLIP_VAL": (
        "Sets the gradient clipping threshold used before optimizer steps. Use a "
        "positive value to reduce exploding gradients in unstable runs."
    ),
    "TRAINER_GRADIENT_CLIP_ALGORITHM": (
        "Chooses how gradient clipping is applied, such as clipping by norm or "
        "by value. This only matters when the gradient clipping value is active."
    ),
    "TRAINER_ACCUMULATE_GRAD_BATCHES": (
        "Accumulates gradients across this many batches before each optimizer "
        "step. Values above 1 simulate a larger effective batch size but make "
        "max steps consume more batches."
    ),
    "TRAINER_PRECISION": (
        "Controls numeric precision for training, such as full precision or "
        "mixed precision. Changing this can affect memory use, speed, and "
        "numerical stability."
    ),
    "TRAINER_DETERMINISTIC": (
        "Requests deterministic operations from the trainer where possible. "
        "Enable this for reproducibility checks, with the tradeoff that some "
        "operations may run slower."
    ),
    "TRAINER_BENCHMARK": (
        "Allows backend benchmarking to choose faster kernels for fixed input "
        "shapes. Disable this when deterministic behavior is more important "
        "than throughput."
    ),
    "TRAINER_MAX_STEPS": (
        "Stops training after this many optimizer steps. Use a positive value "
        "for smoke tests or bounded experiments; -1 lets training run according "
        "to the epoch limit."
    ),
    "TRAINER_MAX_TIME": (
        "Stops training after a wall-clock time budget accepted by PyTorch "
        "Lightning. Leave it unset when training should be bounded by epochs or "
        "steps instead."
    ),
    "TRAINER_VAL_CHECK_INTERVAL": (
        "Controls how often validation runs during training. Use 1.0 for once "
        "per epoch, a fraction for within-epoch checks, or a batch interval when "
        "supported by the trainer."
    ),
    "TRAINER_LIMIT_TRAIN_BATCHES": (
        "Limits how much training data is used in each epoch. Use a fraction "
        "such as 0.1 for quick smoke tests, or an integer batch count when you "
        "need a fixed small run."
    ),
    "TRAINER_LIMIT_VAL_BATCHES": (
        "Limits how much validation data is evaluated each validation pass. Use "
        "a fraction such as 0.1 for 10% of validation batches during quick "
        "checks."
    ),
    "TRAINER_OVERFIT_BATCHES": (
        "Forces training and validation to reuse a tiny batch subset. Use this "
        "to check whether the model can overfit before running a full training "
        "job."
    ),
    "TRAINER_NUM_SANITY_VAL_STEPS": (
        "Runs this many validation batches before training starts. These sanity "
        "checks catch validation-loop errors before spending time on fitting."
    ),
    "TRAINER_LOG_EVERY_N_STEPS": (
        "Controls how often trainer metrics are logged in training steps. Lower "
        "values give more granular logs but increase logging overhead."
    ),
    "MONITOR_LOG_EVERY_N_STEPS": (
        "Controls how often selected monitor callbacks emit TensorBoard data in "
        "training steps. Lower values make monitor charts denser but add logging "
        "overhead."
    ),
    "TRAINER_ENABLE_PROGRESS_BAR": (
        "Controls whether PyTorch Lightning renders a progress bar. Disable it "
        "for quieter logs in automated or background runs."
    ),
    "TRAINER_ENABLE_CHECKPOINTING": (
        "Controls Lightning's built-in checkpointing behavior. This is separate "
        "from explicit run or callback checkpoint settings."
    ),
    "TRAINER_ENABLE_MODEL_SUMMARY": (
        "Controls whether the trainer prints a model summary before training. "
        "Enable it when inspecting layer structure; disable it to keep logs "
        "compact."
    ),
    "TRAINER_PROFILER": (
        "Selects a PyTorch Lightning profiler to collect runtime performance "
        "details. Leave it unset for normal runs because profiling adds overhead."
    ),
    "DATA_NUM_WORKERS": (
        "Sets the number of worker processes used by supported data modules for "
        "loading batches. Increase it to improve input throughput, or use 0 for "
        "simpler debugging."
    ),
    "CALLBACK_EARLY_STOPPING_PATIENCE": (
        "Sets how many validation checks can pass without improvement before "
        "early stopping halts training. Use 0 to disable the early stopping "
        "callback."
    ),
    "CALLBACK_EARLY_STOPPING_METRIC": (
        "Selects the logged validation metric watched by early stopping and "
        "checkpoint callbacks. The metric name must be emitted during "
        "validation."
    ),
    "CALLBACK_EARLY_STOPPING_MODE": (
        "Sets the improvement direction for early stopping and checkpoint selection. "
        "Use min for a decreasing metric or max for an increasing metric. Leave unset "
        "to use the monitored metric's default direction."
    ),
    "CALLBACK_EARLY_STOPPING_MIN_DELTA": (
        "Sets the minimum metric change that counts as an improvement for early "
        "stopping. Increase it to ignore tiny fluctuations."
    ),
    "CALLBACK_EARLY_STOPPING_STRICT": (
        "Controls whether missing early-stopping metrics raise an error. Keep it "
        "enabled when a missing metric should fail the run loudly."
    ),
    "CALLBACK_EARLY_STOPPING_CHECK_FINITE": (
        "Controls whether early stopping aborts when the monitored metric "
        "becomes NaN or infinite. Keep it enabled to fail unstable runs quickly."
    ),
    "CALLBACK_CHECKPOINT_FLAG": (
        "Controls whether a model checkpoint callback is added for the selected "
        "run. When enabled, checkpoint selection follows the configured early "
        "stopping metric."
    ),
    "STACK_APPLY_OUTPUT_POSTPROCESSING_FLAG": (
        "Controls whether the main layer stack applies activation, dropout, layer "
        "normalization, and residual processing to its final layer."
    ),
    "HALTING_STACK_APPLY_OUTPUT_POSTPROCESSING_FLAG": (
        "Controls whether the dedicated halting stack applies activation, dropout, "
        "layer normalization, and residual processing to its final layer. Only "
        "matters when halting uses an independent stack; None lets the builder "
        "inherit the default stack behavior."
    ),
    "HALTING_STACK_BIAS_FLAG": (
        "Controls whether linear layers in the dedicated halting stack include "
        "bias terms. Only matters when halting uses its own stack; None lets the "
        "builder inherit the default stack behavior."
    ),
}

SECTION_CONTEXT = {
    "Layer Stack Options": "main layer stack",
    "Layer Stack Submodule Options": "shared layer-stack submodules",
    "Adaptive Generator Stack Options": "adaptive-parameter generator submodules",
    "Gate Options": "layer gating controller",
    "Gate Stack Options": "dedicated gate stack",
    "Halting Options": "halting controller",
    "Halting Stack Options": "dedicated halting stack",
    "Memory Options": "dynamic memory controller",
    "Memory Stack Options": "dedicated memory stack",
    "Recurrent Layer Options": "recurrent wrapper",
    "Recurrent Gate Options": "recurrent gate controller",
    "Recurrent Gate Stack Options": "dedicated recurrent gate stack",
    "Recurrent Halting Options": "recurrent halting controller",
    "Recurrent Halting Stack Options": "dedicated recurrent halting stack",
    "Feed-Forward Stack Options": "transformer feed-forward stack",
    "Feed-Forward Gate Options": "feed-forward gate controller",
    "Feed-Forward Gate Stack Options": "dedicated feed-forward gate stack",
    "Feed-Forward Halting Options": "feed-forward halting controller",
    "Feed-Forward Halting Stack Options": ("dedicated feed-forward halting stack"),
    "Feed-Forward Memory Options": "feed-forward dynamic memory controller",
    "Feed-Forward Memory Stack Options": ("dedicated feed-forward memory stack"),
    "Feed-Forward Recurrent Layer Options": "feed-forward recurrent wrapper",
    "Feed-Forward Recurrent Gate Options": ("feed-forward recurrent gate controller"),
    "Feed-Forward Recurrent Gate Stack Options": (
        "dedicated feed-forward recurrent gate stack"
    ),
    "Feed-Forward Recurrent Halting Options": (
        "feed-forward recurrent halting controller"
    ),
    "Feed-Forward Recurrent Halting Stack Options": (
        "dedicated feed-forward recurrent halting stack"
    ),
    "Attention Projection Stack Options": "attention projection stack",
    "Attention Projection Gate Options": "attention projection gate controller",
    "Attention Projection Gate Stack Options": (
        "dedicated attention projection gate stack"
    ),
    "Attention Projection Halting Options": ("attention projection halting controller"),
    "Attention Projection Halting Stack Options": (
        "dedicated attention projection halting stack"
    ),
    "Attention Projection Memory Options": (
        "attention projection dynamic memory controller"
    ),
    "Attention Projection Memory Stack Options": (
        "dedicated attention projection memory stack"
    ),
    "Attention Projection Recurrent Layer Options": (
        "attention projection recurrent wrapper"
    ),
    "Attention Projection Recurrent Gate Options": (
        "attention projection recurrent gate controller"
    ),
    "Attention Projection Recurrent Gate Stack Options": (
        "dedicated attention projection recurrent gate stack"
    ),
    "Attention Projection Recurrent Halting Options": (
        "attention projection recurrent halting controller"
    ),
    "Attention Projection Recurrent Halting Stack Options": (
        "dedicated attention projection recurrent halting stack"
    ),
    "Weight Generator Options": "dynamic weight generator",
    "Weight Generator Stack Options": "dedicated weight-generator stack",
    "Bias Generator Options": "dynamic bias generator",
    "Bias Generator Stack Options": "dedicated bias-generator stack",
    "Diagonal Generator Options": "dynamic diagonal generator",
    "Diagonal Generator Stack Options": "dedicated diagonal-generator stack",
    "Mask Options": "row or column mask controller",
    "Mask Stack Options": "dedicated mask-generator stack",
    "Input Boundary Model Options": "input boundary model",
    "Output Boundary Model Options": "output boundary model",
}

FLAG_DISABLED_PREFIXES = (
    "GATE_",
    "HALTING_",
    "MEMORY_",
    "RECURRENT_",
    "WEIGHT_",
    "BIAS_",
    "DIAGONAL_",
    "MASK_",
)

INHERITED_STACK_SECTIONS = {
    "Gate Stack Options",
    "Halting Stack Options",
    "Memory Stack Options",
    "Recurrent Gate Stack Options",
    "Recurrent Halting Stack Options",
    "Feed-Forward Gate Stack Options",
    "Feed-Forward Halting Stack Options",
    "Feed-Forward Memory Stack Options",
    "Feed-Forward Recurrent Gate Stack Options",
    "Feed-Forward Recurrent Halting Stack Options",
    "Attention Projection Gate Stack Options",
    "Attention Projection Halting Stack Options",
    "Attention Projection Memory Stack Options",
    "Attention Projection Recurrent Gate Stack Options",
    "Attention Projection Recurrent Halting Stack Options",
    "Weight Generator Stack Options",
    "Bias Generator Stack Options",
    "Diagonal Generator Stack Options",
    "Mask Stack Options",
}
