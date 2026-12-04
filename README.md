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
[HyperFlex model example](#hyperflex-model-example) ·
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

## HyperFlex model example

HyperFlex investigates how a compact recurrent model can adapt its
transformations to its input and changing internal state while reusing the
same learned parameters. The working paper explains the design and equations.
[Hyperflex: An Input-Conditioned Recurrent Model](https://inkraven.de/en/blog/hyperflex-input-conditioned-recurrent-model/)

### Encoder configuration

- **Input-conditioned projections.** The context of a token or token group
  controls how each projection mixes 64 learned matrices. The mixture is added
  to a learned base matrix whose contribution decays after warmup. A separate
  generator supplies the bias. Projections between width-32 vectors use 32 × 32
  matrices.
  [HyperNetworks](https://arxiv.org/abs/1609.09106v4)
  · [Dynamic Convolution](https://arxiv.org/abs/1912.03458)
- **Soft mixture of experts.** Each expert receives five slots, each a weighted
  combination of the working sequence. A second set of weights combines the
  processed slots into an update for each working position. Multiple experts
  can draw on the same positions without capacity-based token dropping.
  [From Sparse to Soft Mixtures of Experts](https://arxiv.org/abs/2308.00951v2)
- **Generated attention memory.** On each encoder pass, the model sums groups
  of five working slots and transforms each sum with an input-conditioned
  projection. Attention reads the six resulting memory vectors as both keys
  and values alongside the individual working slots.
- **Separate attention and feed-forward experts.** The attention stage and each
  of the two feed-forward stages have their own set of 16 experts. In four-head
  attention, each expert forms its own queries and reads shared keys and values.
  The key and value projections each generate one map per group of three
  working slots.
  [Sparse Universal Transformer](https://aclanthology.org/2023.emnlp-main.12/)
- **Sequence compression and reconstruction.** Each encoder pass pools 101 token
  positions, from 100 image patches and one class token, into 30 working slots.
  The model recomputes the pooling weights from the current state on each pass
  and uses the processed slots to update all 101 positions.
- **Two-state recurrent refinement.** Each answer cycle calls the same encoder
  twice to refine a latent state while the answer stays fixed, then once to
  propose a revised answer.
  [Less is More: Recursive Reasoning with Tiny Networks](https://arxiv.org/abs/2510.04871v1)
- **Attention residuals across refinement steps.** Each position attends over
  its own current and earlier answer candidates so it can recover evidence from
  previous cycles.
  [Attention Residuals](https://arxiv.org/abs/2603.15031v1)
- **Adaptive recurrent depth.** A learned stick-breaking gate lets each position
  settle its answer at a different cycle. Settled positions remain available as
  context, and the loop can stop when the whole batch has halted. The cycle limit
  grows from two to ten as completed forward passes accumulate, including
  validation passes. A computation penalty encourages earlier halting.
  [Sparse Universal Transformer](https://aclanthology.org/2023.emnlp-main.12/)

The image classification example uses Emperor's
[`vit/expert_linear_adaptive` package](src/models/vit/expert_linear_adaptive/).
It has **5,789,469 trainable parameters**. One encoder learns from MNIST,
SVHN, Fashion-MNIST, CIFAR-10, and CIFAR-100. The dataset selects which of
five classification heads reads the shared encoder's class token.

### Run the example

After [CPU environment setup](#environment-setup), run this command from the
repository root. Emperor downloads missing datasets on first use and trains
one model on batches from all five sources. Training stops after 100 epochs
or ten hours, whichever comes first. Validation reports each dataset's
accuracy and the average across the five.

```bash
mise run experiment -- \
  --model-type vit \
  --model expert_linear_adaptive \
  --experiment-task joint-image-classification \
  --preset baseline \
  --datasets joint-image-classification-with-svhn \
  --logdir hyperflex-joint \
  --config \
  --adaptive-generator-stack-activation GELU \
  --adaptive-generator-stack-hidden-dim 32 \
  --adaptive-generator-stack-last-layer-bias-option DISABLED \
  --adaptive-generator-stack-layer-norm-position BEFORE \
  --adaptive-generator-stack-normalization RMS_NORM \
  --adaptive-generator-stack-num-layers 3 \
  --adaptive-generator-stack-residual-connection-option AdditiveResidualConfig \
  --attention-soft-moe-flag true \
  --attn-bias-flag false \
  --attn-chunk-size 3 \
  --attn-group-count None \
  --attn-grouping-attention-hidden-dim None \
  --attn-grouping-input-order SEQUENCE_FIRST \
  --attn-grouping-method SumGroupingConfig \
  --attn-grouping-model-bias-flag None \
  --attn-grouping-model-config None \
  --attn-grouping-model-option None \
  --attn-grouping-rms-norm-epsilon None \
  --attn-grouping-scope SEQUENCE \
  --attn-grouping-sequence-length 30 \
  --attn-grouping-summary-normalization None \
  --attn-num-heads 4 \
  --attn-source-memory-chunk-size 5 \
  --attn-source-memory-flag true \
  --attn-source-memory-grouping-method SumGroupingConfig \
  --attn-source-memory-model-option ADAPTIVE_LINEAR \
  --attn-stack-activation DISABLED \
  --attn-stack-apply-output-postprocessing-flag false \
  --batch-size 32 \
  --bias-option GeneratorDynamicBiasConfig \
  --bias-option-flag true \
  --callback-checkpoint-flag true \
  --callback-early-stopping-patience 0 \
  --chunk-size None \
  --data-num-workers 4 \
  --diagonal-option CombinedDynamicDiagonalConfig \
  --diagonal-option-flag false \
  --expert-attention-use-kv-expert-models-flag false \
  --expert-bias-flag true \
  --expert-stack-num-layers 1 \
  --ff-chunk-size None \
  --ff-group-count None \
  --ff-grouping-attention-hidden-dim None \
  --ff-grouping-input-order None \
  --ff-grouping-method None \
  --ff-grouping-model-bias-flag None \
  --ff-grouping-model-config None \
  --ff-grouping-model-option None \
  --ff-grouping-rms-norm-epsilon None \
  --ff-grouping-scope None \
  --ff-grouping-sequence-length None \
  --ff-grouping-summary-normalization None \
  --ff-num-layers 1 \
  --ff-stack-apply-output-postprocessing-flag false \
  --ff-stack-hidden-dim 32 \
  --ff-stack-layer-norm-position DISABLED \
  --generator-depth 5 \
  --group-count None \
  --grouping-attention-hidden-dim None \
  --grouping-input-order None \
  --grouping-method None \
  --grouping-model-bias-flag None \
  --grouping-model-config None \
  --grouping-model-option None \
  --grouping-rms-norm-epsilon None \
  --grouping-scope None \
  --grouping-sequence-length None \
  --grouping-summary-normalization None \
  --hidden-dim 32 \
  --image-height 32 \
  --image-patch-embedding LINEAR \
  --image-patch-size 5 \
  --image-patch-stride 3 \
  --input-channels 3 \
  --layer-norm-position AFTER \
  --learning-rate 0.0001 \
  --mask-option-flag false \
  --monitor-log-every-n-steps 500 \
  --num-epochs 100 \
  --num-experts 16 \
  --recurrent-answer-update-count 10 \
  --recurrent-composition-option TinyRecursiveModelRecurrentConfig \
  --recurrent-compression-slots 30 \
  --recurrent-flag true \
  --recurrent-forward-calls-before-iteration-increment 20000 \
  --recurrent-gradient-transition-count None \
  --recurrent-halting-hidden-state-mode RAW \
  --recurrent-halting-option StickBreakingConfig \
  --recurrent-halting-threshold 0.999 \
  --recurrent-initial-iterations 2 \
  --recurrent-iteration-increment 1 \
  --recurrent-latent-updates-per-answer-update 2 \
  --recurrent-min-steps 2 \
  --recurrent-no-gradient-transition-count 0 \
  --recurrent-ponder-cost-weight 0.01 \
  --recurrent-residual-block-size 1 \
  --recurrent-residual-connection-option AttentionResidualConfig \
  --recurrent-residual-rms-norm-epsilon 1e-06 \
  --recurrent-smooth-iteration-growth-flag true \
  --recurrent-stack-halting-flag true \
  --router-chunk-size None \
  --router-diagonal-option-flag false \
  --router-group-count None \
  --router-grouping-attention-hidden-dim None \
  --router-grouping-input-order None \
  --router-grouping-method None \
  --router-grouping-model-bias-flag None \
  --router-grouping-model-config None \
  --router-grouping-model-option None \
  --router-grouping-rms-norm-epsilon None \
  --router-grouping-scope None \
  --router-grouping-sequence-length None \
  --router-grouping-summary-normalization None \
  --run-test-after-fit false \
  --sampler-switch-loss-weight 0.0 \
  --sampler-zero-centred-loss-weight 0.0 \
  --sequence-expansion-flag false \
  --soft-moe-flag true \
  --soft-moe-scoring-hidden-dim 32 \
  --soft-moe-scoring-num-layers 2 \
  --soft-moe-slots-per-expert 5 \
  --stack-dropout-probability 0.1 \
  --stack-num-layers 1 \
  --submodule-stack-layer-norm-position AFTER \
  --trainer-accelerator cpu \
  --trainer-benchmark false \
  --trainer-deterministic false \
  --trainer-devices 1 \
  --trainer-enable-checkpointing true \
  --trainer-enable-model-summary false \
  --trainer-enable-progress-bar false \
  --trainer-gradient-clip-algorithm norm \
  --trainer-gradient-clip-val 1.0 \
  --trainer-limit-val-batches 1.0 \
  --trainer-log-every-n-steps 10 \
  --trainer-max-time 00:10:00:00 \
  --trainer-num-sanity-val-steps 0 \
  --trainer-precision 32-true \
  --trainer-val-check-interval 1.0 \
  --weight-decay-option ExponentialDecayConfig \
  --weight-decay-rate 0.0001 \
  --weight-decay-warmup-batches 5000 \
  --weight-mixture-num-experts 64 \
  --weight-mixture-router-generator-stack-independent-flag true \
  --weight-mixture-router-generator-stack-num-layers 3 \
  --weight-normalization-learnable-scale-flag false \
  --weight-normalization-option DISABLED \
  --weight-normalization-position-option DISABLED \
  --weight-option MatrixWeightsMixtureConfig \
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

To train on MNIST, Fashion-MNIST, CIFAR-10, CIFAR-100, and SVHN together,
replace `--datasets mnist` with `--experiment-task mixed-image-classification`.
All image-classification packages accept this task, including the linear, MLP-Mixer,
and ViT families. [Mixed-image experiment guide](src/emperor/experiments/classifier/mixed-image-classification.md)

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

- Without `--datasets`, a command trains once for every dataset listed by the
  model's `dataset_options.py`.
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
