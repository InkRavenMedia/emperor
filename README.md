# Emperor

**A PyTorch research framework for small, adaptive neural networks.**

[![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](mise.toml)
[![PyTorch 2.12](https://img.shields.io/badge/PyTorch-2.12-EE4C2C?logo=pytorch&logoColor=white)](#environment-setup)
[![License: CC BY-NC 4.0](https://img.shields.io/badge/License-CC_BY--NC_4.0-4C566A)](LICENSE)

**Current package version:** `0.1.0`

Emperor is a personal machine learning research project for building experimental
models from reusable, inspectable components. Use the CLI to inspect
architectures, train models, compare variants, and review results.

The focus is repeatable experimentation: build small models, measure what
changes, and use the evidence to decide which ideas to explore next.

[Research mission](#research-mission) ·
[Emperor model example](#emperor-model-example) ·
[Installation](#environment-setup) · [Quick start](#quick-start) ·
[Experiment CLI](#running-experiments) ·
[Results and logs](#results-and-logs)

## Research mission

Emperor investigates how far architectural improvements can take small neural
networks. The long-term goal is to develop flexible models with capabilities
comparable to frontier AI systems, while keeping them practical to run on a
single GPU.

### The challenge

Increasing model size brings greater demands on memory and computation. This
project explores ways to improve capability through how a model processes
information, uses its parameters, and adapts to new inputs. The challenge is to
find improvements whose benefits hold up when their resource costs are taken
into account.

### How Emperor supports the research

The repository provides a shared foundation for testing those ideas. Reusable
PyTorch components and configurable model packages make it possible to build
variants and compare them with reference models. The CLI supports model
inspection, training, and reviewing results, so architectural choices can
be examined through repeatable experiments.

### Research directions

The work explores latent-space reasoning, adaptive computation, memory,
test-time training, mixture of experts, data-dependent parameters, and dynamic
neuron clusters. These ideas are investigated individually and in combination
to understand what they contribute to small, flexible models.

Progress toward the goal depends on evidence: what a change improves, what it
costs, and where it falls short. Emperor provides the tools to carry out that
investigation; developing the model remains the long-term research objective.

## Emperor model example

This example trains an [Emperor cluster](src/models/vit/expert_linear_adaptive_cluster/)
using the working paper's reference configuration.

### Model features

- **Grid of independent units.** The cluster places 49 units on a fixed
  7 × 7 grid. Each unit has its own encoder, outgoing router, and reasoning
  depth schedule. It reuses the same encoder parameters across reasoning cycles.
  The full cluster has about 96 million trainable parameters.
- **Whole-sequence routing.** The learned entry router scores all 49 units
  from the mean of each image's tokens. Subsequent routers score 27 local
  offsets, including a return to the same unit. Each round selects the two
  highest-scoring destinations and combines their outputs by routing weight.
- **Continuation and exits.** The highest-weight destination supplies the
  next router, and the full weighted mixture continues to the next round.
  A destination without a unit passes its share of the input through. Routing
  ends if that destination wins. One entry round and up to two continuation
  rounds allow at most six unit visits per image.
- **Unit compression and routing history.** A visit compresses the incoming
  101 tokens to 32 before the unit reasons, then reconstructs 101. Attention
  residuals combine the restored output with the original input and mixtures
  from earlier routing rounds.
- **Sequence-level halting.** A learned stick-breaking gate can finish
  routing for each image independently. The gate weights the round outputs
  for the final readout. Training penalizes extra routing rounds as well as
  extra reasoning cycles inside units.
- **Image tokens.** A linear projection embeds 100 overlapping patches.
  A learned class token and positional embeddings complete the input of
  101 tokens with 32 features each.
- **Data-dependent projections.** A token or token group supplies the
  context for a weighted sum over 24 learned backbone matrices. The base
  matrix's contribution decays after warmup, and a separate generator supplies
  the bias where enabled. Width-preserving matrices are 32 × 32.
- **Soft mixture of experts.** Each router has 12 experts with five slots
  per expert. Slots pool overlapping combinations of tokens. A second set
  of weights combines the expert outputs at each token position.
- **Separate attention and feed-forward experts.** Attention and each
  feed-forward stage have their own expert set. Four-head bidirectional
  attention uses separate query and output experts. The shared key and
  value projections are conditioned on groups of three working tokens.
- **Generated attention memory.** Each encoder pass sums groups of working
  tokens, up to five at a time, and projects the sums into three memory
  vectors. Attention reads those vectors alongside its ordinary keys and
  values.
- **Encoder compression and reconstruction.** Each encoder call performs
  the second level of compression, pooling the 32 unit tokens into
  12 working tokens and reconstructing 32 before the next state update.
- **Two-state latent-space reasoning.** Each cycle uses the same encoder
  twice to refine a working latent state, then once to update the candidate
  answer.
- **Attention residuals within a unit.** Each position can retrieve
  information from earlier candidate answers as the unit refines its output.
- **Adaptive reasoning depth.** A stick-breaking gate lets different
  positions finish at different cycles. Finished positions can still supply
  context for active ones. Each unit's cycle limit starts at two and rises
  gradually to ten as its training and validation invocations accumulate.

The package also supports coordinate-order traversal and configurable
three-dimensional grids. Other training configurations can grow units into
vacant coordinates, prune idle units outside the entry plane, and enable a
routing-balance loss that encourages traffic across occupied units.
Checkpoints preserve the current topology. The optional cluster monitor
shows unit utilization, routing depth, early exits, and topology changes.

### Training and validation

One cluster trains across **MNIST, Fashion-MNIST, CIFAR-10, CIFAR-100, and
SVHN**. A shared prediction head uses the class token to mix four learned
weight matrices and predict both the source dataset and the class within
that dataset. Validation counts an image as correct when both predictions
are right and gives each dataset equal weight in the aggregate.

For the design and equations, see
[*Emperor: A Routed Cluster for Adaptive Latent-Space Reasoning*](https://inkraven.de/en/blog/emperor-adaptive-latent-space-reasoning/).

### Run the example

After [CPU environment setup](#environment-setup), run this command from the
repository root. It uses the configuration from the
[paper’s reference revision](https://github.com/InkRavenMedia/emperor/tree/837e8a17b68b7d7b935a138d9d01add127b05202)
and starts training from fresh weights. Emperor downloads missing datasets on
first use. Training stops after 100 epochs or ten hours, whichever comes first.

```bash
mise run experiment -- \
  --model-type vit \
  --model expert_linear_adaptive_cluster \
  --experiment-task mixed-image-classification \
  --preset baseline \
  --datasets mixed-image-classification \
  --logdir emperor-mixed-image-cluster \
  --config \
  --adaptive-generator-stack-activation GELU --adaptive-generator-stack-hidden-dim 32 \
  --adaptive-generator-stack-last-layer-bias-option DISABLED \
  --adaptive-generator-stack-layer-norm-position BEFORE \
  --adaptive-generator-stack-normalization RMS_NORM --adaptive-generator-stack-num-layers 3 \
  --adaptive-generator-stack-residual-connection-option AdditiveResidualConfig \
  --attention-soft-moe-flag true --attn-bias-flag false --attn-chunk-size 3 --attn-group-count None \
  --attn-grouping-attention-hidden-dim None --attn-grouping-input-order SEQUENCE_FIRST \
  --attn-grouping-method SumGroupingConfig --attn-grouping-model-bias-flag None \
  --attn-grouping-model-config None --attn-grouping-model-option None \
  --attn-grouping-rms-norm-epsilon None --attn-grouping-scope SEQUENCE \
  --attn-grouping-sequence-length 30 --attn-grouping-summary-normalization None --attn-num-heads 4 \
  --attn-source-memory-chunk-size 5 --attn-source-memory-flag true \
  --attn-source-memory-grouping-method SumGroupingConfig \
  --attn-source-memory-model-option ADAPTIVE_LINEAR --attn-stack-activation DISABLED \
  --attn-stack-apply-output-postprocessing-flag false --batch-size 12 \
  --bias-option GeneratorDynamicBiasConfig --bias-option-flag true --callback-checkpoint-flag true \
  --callback-early-stopping-patience 0 --chunk-size None --cluster-adaptive-router-flag true \
  --cluster-attention-residual-flag true --cluster-growth-threshold None --cluster-halting-flag true \
  --cluster-halting-min-steps 1 --cluster-halting-ponder-cost-weight 1.0 \
  --cluster-halting-threshold 0.999 --cluster-initial-x-axis-total-neurons 7 \
  --cluster-initial-y-axis-total-neurons 7 --cluster-initial-z-axis-total-neurons 1 \
  --cluster-max-steps 2 --cluster-nucleus-compression-flag true --cluster-nucleus-compression-slots 32 \
  --cluster-pruning-threshold None --cluster-routing-mode LEARNED --cluster-terminal-top-k 2 \
  --cluster-x-axis-total-neurons 7 --cluster-y-axis-total-neurons 7 --cluster-z-axis-total-neurons 1 \
  --data-num-workers 4 --diagonal-option CombinedDynamicDiagonalConfig --diagonal-option-flag false \
  --expert-attention-use-kv-expert-models-flag false --expert-bias-flag true \
  --expert-stack-num-layers 1 --ff-chunk-size None --ff-group-count None \
  --ff-grouping-attention-hidden-dim None --ff-grouping-input-order None --ff-grouping-method None \
  --ff-grouping-model-bias-flag None --ff-grouping-model-config None --ff-grouping-model-option None \
  --ff-grouping-rms-norm-epsilon None --ff-grouping-scope None --ff-grouping-sequence-length None \
  --ff-grouping-summary-normalization None --ff-num-layers 1 \
  --ff-stack-apply-output-postprocessing-flag false --ff-stack-hidden-dim 32 \
  --ff-stack-layer-norm-position DISABLED --generator-depth 5 --group-count None \
  --grouping-attention-hidden-dim None --grouping-input-order None --grouping-method None \
  --grouping-model-bias-flag None --grouping-model-config None --grouping-model-option None \
  --grouping-rms-norm-epsilon None --grouping-scope None --grouping-sequence-length None \
  --grouping-summary-normalization None --hidden-dim 32 --image-height 32 \
  --image-patch-embedding LINEAR --image-patch-size 5 --image-patch-stride 3 --input-channels 3 \
  --layer-norm-position AFTER --learning-rate 0.0001 --mask-option-flag false \
  --monitor-log-every-n-steps 500 --num-epochs 100 --num-experts 12 \
  --output-weight-mixture-num-experts 4 --output-weight-mixture-scorer-num-layers 3 \
  --recurrent-answer-update-count 10 --recurrent-composition-option TinyRecursiveModelRecurrentConfig \
  --recurrent-compression-slots 12 --recurrent-flag true \
  --recurrent-forward-calls-before-iteration-increment 20000 \
  --recurrent-gradient-transition-count None --recurrent-halting-hidden-state-mode RAW \
  --recurrent-halting-option StickBreakingConfig --recurrent-halting-threshold 0.999 \
  --recurrent-initial-iterations 2 --recurrent-iteration-increment 1 \
  --recurrent-latent-updates-per-answer-update 2 --recurrent-min-steps 2 \
  --recurrent-no-gradient-transition-count 0 --recurrent-ponder-cost-weight 0.01 \
  --recurrent-residual-block-size 1 --recurrent-residual-connection-option AttentionResidualConfig \
  --recurrent-residual-rms-norm-epsilon 1e-06 --recurrent-smooth-iteration-growth-flag true \
  --recurrent-stack-halting-flag true --router-chunk-size None --router-diagonal-option-flag false \
  --router-group-count None --router-grouping-attention-hidden-dim None \
  --router-grouping-input-order None --router-grouping-method None \
  --router-grouping-model-bias-flag None --router-grouping-model-config None \
  --router-grouping-model-option None --router-grouping-rms-norm-epsilon None \
  --router-grouping-scope None --router-grouping-sequence-length None \
  --router-grouping-summary-normalization None --run-test-after-fit false \
  --sampler-switch-loss-weight 0.0 --sampler-zero-centred-loss-weight 0.0 \
  --sequence-expansion-flag false --soft-moe-flag true --soft-moe-scoring-hidden-dim 32 \
  --soft-moe-scoring-num-layers 2 --soft-moe-slots-per-expert 5 --stack-dropout-probability 0.1 \
  --stack-num-layers 1 --submodule-stack-layer-norm-position AFTER --trainer-accelerator cpu \
  --trainer-benchmark false --trainer-deterministic false --trainer-devices 1 \
  --trainer-enable-checkpointing true --trainer-enable-model-summary false \
  --trainer-enable-progress-bar false --trainer-gradient-clip-algorithm norm \
  --trainer-gradient-clip-val 1.0 --trainer-limit-train-batches 1.0 --trainer-limit-val-batches 1.0 \
  --trainer-log-every-n-steps 10 --trainer-max-time 00:10:00:00 --trainer-num-sanity-val-steps 0 \
  --trainer-precision 32-true --trainer-val-check-interval 1.0 \
  --weight-decay-option ExponentialDecayConfig --weight-decay-rate 0.0001 \
  --weight-decay-warmup-batches 5000 --weight-mixture-num-experts 24 \
  --weight-mixture-router-generator-stack-independent-flag true \
  --weight-mixture-router-generator-stack-num-layers 3 \
  --weight-normalization-learnable-scale-flag false \
  --weight-normalization-position-option DISABLED --weight-option MatrixWeightsMixtureConfig \
  --weight-option-flag true
```

## Environment setup

Install Git and [mise](https://mise.jdx.dev/), then clone the repository and set
up the CPU environment:

```text
git clone https://github.com/InkRavenMedia/emperor.git
cd emperor
mise run setup --profile cpu
```

Mise provisions the pinned toolchains and project dependencies. Setup creates
`./torchenv`; run the remaining commands from the repository root. Supported
CPU environments are Ubuntu 24.04 x64, WSL2 Ubuntu 24.04 x64, Windows 11 x64
with PowerShell, and macOS 15+ on Apple Silicon. Intel macOS is not supported
by the pinned PyTorch/Python combination.

For an NVIDIA GPU on Linux x86-64, choose one of these profiles instead:

```text
mise run setup --profile cuda
```

The `cuda` profile uses CUDA 13.0 wheels and requires an R580-or-newer driver.
For CUDA 12.6, including the GTX 1080 Ti, use:

```text
mise run setup --profile cuda-legacy
```

The wheels include the CUDA runtime, so a system CUDA toolkit is not required.
The legacy profile needs a compatible NVIDIA driver; see NVIDIA's
[CUDA compatibility requirements](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html).
Switching profiles recreates the project environment. Select GPU training
explicitly with `--config --trainer-accelerator gpu --trainer-devices 1`.

## Quick start

After setup, inspect a `linears/linear` baseline and run a short training job:

```bash
# 1. Confirm the model categories.
mise run experiment -- --list-model-types

# 2. Confirm the available linear models.
mise run experiment -- \
  --model-type linears \
  --list-models

# 3. Confirm the available linear presets.
mise run experiment -- \
  --model-type linears \
  --model linear \
  --list-presets

# 4. Inspect the baseline model without training.
mise run experiment -- \
  --model-type linears \
  --model linear \
  --preset baseline \
  --print-model

# 5. Check optional monitor callbacks for training runs.
mise run experiment -- \
  --model-type linears \
  --model linear \
  --list-monitors

# 6. Run a one-epoch training example.
mise run experiment -- \
  --model-type linears \
  --model linear \
  --preset baseline \
  --datasets mnist \
  --logdir quickstart \
  --config --num-epochs 1
```

This run builds the `baseline` preset, trains it on `mnist` for one epoch,
and may download the dataset on first use.

To train this baseline on MNIST, Fashion-MNIST, CIFAR-10, CIFAR-100, and SVHN
together, replace `--datasets mnist` with `--experiment-task mixed-image-classification`.
The clustered ViT package defaults to seven sources. To use a subset, pass
`--config --mixed-image-sources` followed by a comma-separated source list.

To train the decoder-only GPT baseline from scratch for one WikiText-2 epoch:

```bash
mise run experiment -- \
  --model-type gpt \
  --model linear \
  --preset baseline \
  --datasets wiki-text2 \
  --logdir gpt-wikitext2 \
  --config --num-epochs 1
```

### Continuing from a checkpoint

Continue a single Run with `--resume-checkpoint`:

```bash
mise run experiment -- \
  --model-type linears \
  --model linear \
  --preset baseline \
  --datasets mnist \
  --resume-checkpoint logs/quickstart/linears/linear/BASELINE/Mnist/<run>/version_0/checkpoints/last.ckpt \
  --config --num-epochs 30
```

`NUM_EPOCHS` is the total target, not the number of additional epochs.
Continuation requires one preset and one dataset. The mixed and joint image
tasks can select their default bundle automatically. Grid and random searches
start new runs.

Use a trusted local checkpoint with the same model, preset, dataset, and a
compatible configuration. When checkpointing is enabled, `last.ckpt` contains
the most recently completed epoch; the best monitored checkpoint may differ.
Continuation writes a new run and leaves the source checkpoint unchanged.

## Running experiments

Use the canonical `mise` task from the repository root:

```bash
mise run experiment -- \
  --model-type <type> \
  --model <name> \
  [options]
```

Run with no arguments to print the full flag list:

```bash
mise run experiment --
```

Run selected presets sequentially:

```bash
mise run experiment -- \
  --model-type linears \
  --model linear \
  --presets baseline gating memory \
  --datasets mnist \
  --config --num-epochs 1
```

Run every preset for a model:

```bash
mise run experiment -- \
  --model-type linears \
  --model linear \
  --all-presets
```

Use `--print-model-shapes` to inspect module input/output shapes, or
`--print-model-tensor-shapes` for a detailed method trace. Both use synthetic
input without downloading a dataset.

Monitor callbacks apply to training runs, not model inspection flags.

Run one preset with selected monitors:

```bash
mise run experiment -- \
  --model-type linears \
  --model linear \
  --preset baseline \
  --datasets mnist \
  --monitors linear halting
```

Use `--logdir comparison_run` to group runs under a custom log folder.

Important scaling rules:

- Without `--datasets`, a command uses the default dataset for the selected
  model and task.
- Without `--config --num-epochs 1`, a command uses the model's configured epoch
  count.
- `--config` marks the following flags as model-config overrides.
- Runs multiply by selected presets, selected datasets, and search samples.

For example:

```bash
mise run experiment -- \
  --model-type linears \
  --model linear \
  --presets baseline gating \
  --datasets mnist cifar10 \
  --random-search 10 \
  --logdir comparison \
  --config --num-epochs 1
```

That creates `2 x 2 x 10` planned training runs.

### Datasets

Available datasets depend on the selected model and task. BERT pretraining
uses `penn-treebank-bert-pretraining` or `wiki-text2-bert-pretraining`; GPT
supports `penn-treebank`, `wiki-text2`, `wiki-text103`, and `open-web-text`.
Datasets may be downloaded on first use and are cached locally.

The clustered ViT package accepts `image-net32` and `stl10` for classification.
For ImageNet-32, place the extracted `train_data_batch_1` through
`train_data_batch_10` files and `val_data` in `data/imagenet32/`.

List available datasets for a model:

```bash
mise run experiment -- \
  --model-type linears \
  --model linear \
  --list-datasets
```

Restrict a run to one or more datasets:

```bash
mise run experiment -- \
  --model-type linears \
  --model linear \
  --preset baseline \
  --datasets mnist fashion-mnist
```

### Config overrides

Use `--config` to override model config values without editing `config.py`:

```bash
mise run experiment -- \
  --model-type linears \
  --model linear \
  --preset baseline \
  --config --num-epochs 30 --callback-early-stopping-patience 0
```

More examples:

```bash
# Change optimization and batch size.
mise run experiment -- \
  --model-type linears \
  --model linear \
  --preset baseline \
  --datasets mnist \
  --config --batch-size 64 --learning-rate 0.0003

# Make the hidden stack smaller for fast iteration.
mise run experiment -- \
  --model-type linears \
  --model linear \
  --preset baseline \
  --datasets mnist \
  --config --hidden-dim 64 --stack-num-layers 2

# Try a different activation and dropout value.
mise run experiment -- \
  --model-type linears \
  --model linear \
  --preset baseline \
  --datasets mnist \
  --config --stack-activation RELU --stack-dropout-probability 0.1

# Override controller settings when the selected preset enables that controller.
mise run experiment -- \
  --model-type linears \
  --model linear \
  --preset recurrent-halting \
  --datasets mnist \
  --config --recurrent-max-steps 6 --recurrent-halting-threshold 0.95
```

Run a ViT classifier with up to three new latent tokens per block invocation:

```bash
mise run experiment -- \
  --model-type vit \
  --model linear \
  --preset baseline \
  --datasets mnist \
  --config \
  --sequence-expansion-flag true \
  --sequence-expansion-max-new-tokens 3 \
  --sequence-expansion-model-option LINEAR \
  --sequence-expansion-model-bias-flag true
```

For MLP-Mixer, use `--model-type mlp_mixer` with the same expansion flags.

List overridable fields:

```bash
mise run experiment -- \
  --model-type linears \
  --model linear \
  --list-config
```

### Search

Run a grid search:

```bash
mise run experiment -- \
  --model-type linears \
  --model linear \
  --preset baseline \
  --grid-search
```

Run a random search:

```bash
mise run experiment -- \
  --model-type linears \
  --model linear \
  --preset baseline \
  --random-search 10
```

Restrict a sweep to selected axes:

```bash
mise run experiment -- \
  --model-type linears \
  --model linear \
  --preset baseline \
  --grid-search \
  --search-keys HIDDEN_DIM STACK_NUM_LAYERS
```

Supply command-line search values:

```bash
mise run experiment -- \
  --model-type linears \
  --model linear \
  --preset baseline \
  --grid-search \
  --search-set hidden_dim=64,128
```

`--grid-search` and `--random-search` are mutually exclusive and can be combined
with `--preset`, `--presets`, or `--all-presets`.

## Results and logs

Training metrics are logged under `logs/`. Launch TensorBoard with:

```bash
mise exec -- python tools/emperor_dev.py python -- -m tensorboard.main --logdir logs/
```

Each training run writes a Lightning/TensorBoard run directory under:

```text
logs/quickstart/linears/linear/BASELINE/Mnist/<parameter-id>_<timestamp>/version_*/
```

That `version_*` folder contains TensorBoard event files such as
`events.out.tfevents.*`, Lightning metadata such as `hparams.yaml`, and
Emperor's `result.json` with the final parameters and metrics. Checkpoint files
appear there only when checkpointing is enabled.

Archive all logs, a named experiment, or choose an output path:

```text
mise run logs:archive
mise run logs:archive -- my_experiment
mise run logs:archive -- logs path/to/emperor_logs.zip
```

## Project structure

| Path                                       | Purpose                                                                                   |
| ------------------------------------------ | ----------------------------------------------------------------------------------------- |
| [`src/emperor/`](src/emperor/)             | Neural modules, controller primitives, datasets, training helpers, and monitor callbacks. |
| [`src/model_runtime/`](src/model_runtime/) | Shared model-package, inspection, run, and project-adapter interfaces for the CLI.        |
| [`src/models/`](src/models/)               | Reference experiment packages that compose the core modules into runnable architectures.  |

## License

Except where otherwise noted, the original source code, documentation, and
assets in this repository are licensed under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
See [LICENSE](LICENSE) for the complete terms and [NOTICE](NOTICE) for scope,
ownership, and third-party exclusions.
