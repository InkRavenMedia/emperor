# Emperor

**A personal research framework for rapid prototyping of machine learning algorithms in PyTorch.**

[![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](mise.toml)
[![PyTorch 2.12](https://img.shields.io/badge/PyTorch-2.12-EE4C2C?logo=pytorch&logoColor=white)](#environment-setup)
[![License: CC BY-NC 4.0](https://img.shields.io/badge/License-CC_BY--NC_4.0-4C566A)](LICENSE)

**Current package version:** `0.1.0`

Emperor investigates how architectural choices affect the performance and
computational cost of small, adaptive neural networks. Its modular design
lets researchers vary individual mechanisms, such as attention, memory, or
expert routing, while keeping the dataset and training procedure fixed.

[About the author](#about-the-author) · [Research mission](#research-mission) ·
[Installation](#environment-setup) · [Quick start](#quick-start) ·
[Experiments](#running-experiments) · [Emperor model example](#emperor-model-example) ·
[Workbench](#workbench) · [Results and logs](#results-and-logs)

## About the author

I develop Emperor as part of my machine learning research. I write about my
work in AI and web development at [InkRaven](https://inkraven.de/).

## Research mission

My long-term goal is to develop neural networks that approach the capabilities
of frontier AI systems and remain practical to run on a single GPU. As models
grow, so do their memory and compute requirements. Emperor explores how much
capability a smaller model can gain through changes in architecture.

I use Emperor to study how a model allocates computation, uses its parameters,
and adapts to new inputs. The research covers latent-space reasoning, adaptive
computation, memory, test-time training, mixtures of experts, data-dependent
parameters, and dynamic neuron clusters. I test these mechanisms individually
and in combination by comparing each variant with a reference model. The aim
is to identify which changes improve performance, what resources they require,
and under which conditions the improvements hold.

## Environment setup

Install Git and [mise](https://mise.jdx.dev/). From a terminal, clone the
repository and install the CPU profile.

```text
git clone https://github.com/InkRavenMedia/emperor.git
cd emperor
mise run setup --profile cpu
```

Mise provisions the pinned Python and Node versions. Setup installs the
project environment in `torchenv/`. Run the remaining commands from the
repository root. The CPU profile supports Ubuntu 24.04 x64, WSL2 with
Ubuntu 24.04 x64, Windows 11 x64 with PowerShell, and macOS 15 or later on
Apple Silicon.

On Linux x86-64 with an NVIDIA GPU, choose a profile that matches the driver.
Switching profiles recreates `torchenv/`.

| Profile       | Setup command                          | GPU support                                             |
| ------------- | -------------------------------------- | ------------------------------------------------------- |
| `cuda`        | `mise run setup --profile cuda`        | CUDA 13.0 wheels, NVIDIA R580 or newer                  |
| `cuda-legacy` | `mise run setup --profile cuda-legacy` | CUDA 12.6 wheels, including support for the GTX 1080 Ti |

The wheels include the CUDA runtime. To train on one GPU, pass
`--trainer-accelerator gpu --trainer-devices 1` after `--config`.
[NVIDIA driver compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html)

## Quick start

Start with the `linears/linear` model. A _preset_ is a named configuration
within a model package. These commands list the available model families,
models, and presets, then print the baseline architecture.

```bash
mise run experiment -- --list-model-types
mise run experiment -- --model-type linears --list-models
mise run experiment -- --model-type linears --model linear --list-presets
mise run experiment -- --model-type linears --model linear --preset baseline --print-model
```

Train the baseline on MNIST for one epoch and save a checkpoint. The first
run downloads MNIST if it is missing. Metrics and checkpoints for this
example appear under `logs/quickstart/`.

```bash
mise run experiment -- \
  --model-type linears --model linear --preset baseline \
  --datasets mnist --logdir quickstart \
  --config --num-epochs 1 \
  --trainer-enable-checkpointing true --callback-checkpoint-flag true
```

### Continuing from a checkpoint

Locate `checkpoints/last.ckpt` inside the run directory and substitute its
path for `<checkpoint-path>` below. This example continues the MNIST run to
a total of 30 epochs, including the completed epoch.

```bash
mise run experiment -- \
  --model-type linears --model linear --preset baseline \
  --datasets mnist --resume-checkpoint "<checkpoint-path>" \
  --config --num-epochs 30 \
  --trainer-enable-checkpointing true --callback-checkpoint-flag true
```

Use a trusted local checkpoint and the same model, preset, dataset, and
compatible configuration. Continuation writes to a new run directory and
preserves the source checkpoint. `last.ckpt` records the most recently
completed epoch. The checkpoint with the best monitored score may come from
an earlier epoch. Resume one preset and one dataset at a time. Mixed and joint
image tasks can select their default bundle automatically.

## Running experiments

Run `mise run experiment --` to display the CLI options. Set `--model-type`
and `--model` to select a package. A training run uses the selected task's
default dataset and the model's configured epoch count unless you override
them.

### Inspection and monitoring

`--print-model-shapes` reports module input and output shapes.
`--print-model-tensor-shapes` traces tensor shapes inside methods. Both use
synthetic inputs and can run before you download a dataset. To discover the
training monitors for a package and enable two of them for a run, use these
commands.

```bash
mise run experiment -- --model-type linears --model linear --list-monitors
mise run experiment -- \
  --model-type linears --model linear --preset baseline \
  --datasets mnist --monitors linear halting --config --num-epochs 1
```

### Datasets

List the datasets registered for a package, then select one or more with
`--datasets`. Each dataset in the second command gets its own run.

```bash
mise run experiment -- --model-type linears --model linear --list-datasets
mise run experiment -- \
  --model-type linears --model linear --preset baseline \
  --datasets mnist fashion-mnist --config --num-epochs 1
```

To train the linear baseline on five sources in a single run, replace the
`--datasets` argument with `--experiment-task mixed-image-classification`.
The bundle includes MNIST, Fashion-MNIST, CIFAR-10, CIFAR-100, and SVHN.
The clustered ViT also accepts `--datasets mixed-image-classification-extended`
for that task, adding ImageNet-32 and STL-10. To select a subset, pass
`--mixed-image-sources` after `--config` with a comma-separated list such as
`mnist,cifar10`. For ImageNet-32, place `train_data_batch_1` through
`train_data_batch_10` and `val_data` in `data/imagenet32/`. The ViT also
accepts `image-net32` and `stl10` as individual classification datasets.

For language modeling, GPT supports `penn-treebank`, `wiki-text2`,
`wiki-text103`, and `open-web-text`. BERT pretraining uses
`penn-treebank-bert-pretraining` or `wiki-text2-bert-pretraining`.
This command trains a decoder-only GPT baseline from scratch on WikiText-2
for one epoch.

```bash
mise run experiment -- \
  --model-type gpt --model linear --preset baseline \
  --datasets wiki-text2 --logdir gpt-wikitext2 --config --num-epochs 1
```

### Config overrides

Place model and training overrides after `--config`. They apply to the run
and leave the package configuration file intact. List the supported fields
before choosing an override.

```bash
mise run experiment -- --model-type linears --model linear --list-config
mise run experiment -- \
  --model-type linears --model linear --preset baseline --datasets mnist \
  --config --batch-size 64 --learning-rate 0.0003 --num-epochs 1
```

For the linear baseline, `--hidden-dim 64 --stack-num-layers 2` sets the
hidden width and depth. `--stack-activation RELU --stack-dropout-probability 0.1`
changes activation and dropout. Use `--num-epochs 30 --callback-early-stopping-patience 0`
for a 30-epoch target with early stopping disabled. Controller fields depend on
the preset. For example, `--preset recurrent-halting` accepts
`--recurrent-max-steps 6 --recurrent-halting-threshold 0.95` after `--config`.

The following ViT run enables sequence expansion with up to three new latent
tokens per block invocation. The `mlp_mixer/linear` package accepts the same
expansion settings.

```bash
mise run experiment -- \
  --model-type vit --model linear --preset baseline --datasets mnist \
  --config --num-epochs 1 --sequence-expansion-flag true \
  --sequence-expansion-max-new-tokens 3 --sequence-expansion-model-option LINEAR \
  --sequence-expansion-model-bias-flag true
```

### Search

Use `--presets` to run selected presets sequentially, or `--all-presets` for
every preset in the package. This example compares three presets on MNIST
using the same epoch budget.

```bash
mise run experiment -- \
  --model-type linears --model linear --presets baseline gating memory \
  --datasets mnist --config --num-epochs 1
```

A grid search runs every selected combination. The example below compares
two hidden widths. To sweep the package's predefined widths and depths, use
`--search-keys HIDDEN_DIM STACK_NUM_LAYERS` in place of `--search-set hidden_dim=64,128`.

```bash
mise run experiment -- \
  --model-type linears --model linear --preset baseline --datasets mnist \
  --grid-search --search-set hidden_dim=64,128 --config --num-epochs 1
```

For random sampling, use `--random-search` with a sample count. Search starts
new runs. This command schedules 40 one-epoch runs across two presets, two
datasets, and ten samples per combination. `--logdir comparison` groups the
outputs under `logs/comparison/`.

```bash
mise run experiment -- \
  --model-type linears --model linear --presets baseline gating \
  --datasets mnist cifar10 --random-search 10 --logdir comparison \
  --config --num-epochs 1
```

## Emperor model example

Improving neural network performance often comes at the cost of greater memory and
computation requirements during training and inference. We introduce Emperor, a
prototype hyper-sparse cluster of compact Neurons that grows during training. We use
Emperor to investigate whether a growing cluster with adaptive latent-space reasoning
can be trained end to end. Each Neuron’s nucleus reuses a two-layer transformer
encoder adapted from the [Sparse Universal Transformer][paper-sut]. The nucleus
follows the [Tiny Recursive Model (TRM)][paper-trm] for two-state latent-space
reasoning, maintaining a proposed solution and a latent reasoning feature. Emperor
uses [Attention Residuals][paper-depth] to combine solution proposals across cycles.
A learned stick-breaking halting gate, adapted from the
[Sparse Universal Transformer][paper-sut], determines when each position’s solution
stops changing. Each nucleus starts with a small budget of full recursion cycles for
refining its proposed solution. The budget gradually increases during training to a
preset maximum. Learned compression pools evidence from across the sequence into
fewer working vectors, giving the nucleus and its encoder compact summaries to
process. Learned reconstruction maps their outputs back to the corresponding input
positions. As the states evolve, the encoder processes different mixtures of evidence
through [soft mixtures of experts (Soft MoE)][paper-moe] in its attention and
feed-forward layers. Generated memory supplies additional attention sources, and the
context-conditioned projections draw on parameter generation from
[HyperNetworks][paper-hyper]. Model construction verified the two-layer encoder and
32-matrix adaptive weight banks. The planned training study uses masked RGB
reconstruction across seven image datasets to assess optimization progress and
held-out reconstruction error. A comparison with a one-layer growing-cluster baseline
at matched optimizer steps will assess the joint effect of encoder depth and
matrix-bank size.

Read [**Emperor: Growing Neuron Cluster of Adaptive Reasoning Models**](https://inkraven.de/en/blog/emperor-adaptive-latent-space-reasoning/) for the full methods and evaluation details.

### Run the example

From the repository root at the [paper’s reference revision](https://github.com/InkRavenMedia/emperor/tree/24dd38b2af6f00ce68851f9f2107f5bd2888f35e),
run `mise run setup --profile cpu`. This example trains the growing Neuron cluster from
fresh weights on MNIST, Fashion-MNIST, CIFAR-10, CIFAR-100, SVHN, ImageNet-32, and the
unlabeled STL-10 split. Place the ImageNet-32 files `train_data_batch_1` through
`train_data_batch_10` and `val_data` in `data/imagenet32/` before training.

The CPU run stops at 100 epochs or 11 hours, whichever comes first. The primary
validation metric is mean absolute error over the held-out masked RGB values.

```bash
mise run experiment -- \
  --model-type vit --model expert_linear_adaptive --preset baseline \
  --experiment-task masked-image-pretraining --datasets mixed-image-pretraining-extended \
  --logdir vit-016-c01 --monitors neuron_cluster --config \
  --adaptive-generator-stack-activation GELU --adaptive-generator-stack-hidden-dim 32 \
  --adaptive-generator-stack-last-layer-bias-option DISABLED \
  --adaptive-generator-stack-layer-norm-position BEFORE --adaptive-generator-stack-normalization \
  RMS_NORM --adaptive-generator-stack-num-layers 5 \
  --adaptive-generator-stack-residual-connection-option WeightedResidualConfig \
  --adaptive-generator-stack-residual-model-flag false --attention-head-experts-flag true \
  --attention-soft-moe-flag true --attention-soft-moe-num-experts 4 --attn-bias-flag false \
  --attn-chunk-size 3 --attn-group-count None --attn-grouping-attention-hidden-dim None \
  --attn-grouping-input-order SEQUENCE_FIRST --attn-grouping-method SumGroupingConfig \
  --attn-grouping-model-bias-flag None --attn-grouping-model-config None \
  --attn-grouping-model-option None --attn-grouping-rms-norm-epsilon None --attn-grouping-scope \
  SEQUENCE --attn-grouping-sequence-length 30 --attn-grouping-summary-normalization None \
  --attn-num-heads 4 --attn-source-memory-chunk-size 5 --attn-source-memory-flag true \
  --attn-source-memory-grouping-method SumGroupingConfig --attn-source-memory-model-option \
  ADAPTIVE_LINEAR --attn-stack-activation DISABLED --attn-stack-apply-output-postprocessing-flag \
  false --batch-size 64 --bias-option GeneratorDynamicBiasConfig --bias-option-flag true \
  --callback-checkpoint-flag true --callback-early-stopping-metric validation/reconstruction_loss \
  --callback-early-stopping-mode MIN --callback-early-stopping-patience 0 --chunk-size None \
  --cluster-adaptive-router-flag true --cluster-attention-residual-flag true --cluster-flag true \
  --cluster-growth-local-maturity-flag true --cluster-growth-threshold 100000 \
  --cluster-growth-warmup-steps 20000 --cluster-halting-flag true \
  --cluster-halting-hidden-state-mode RAW --cluster-halting-min-steps 1 --cluster-halting-option \
  StickBreakingConfig --cluster-halting-ponder-cost-weight 1.0 --cluster-halting-threshold 0.999 \
  --cluster-initial-x-axis-total-neurons 3 --cluster-initial-y-axis-total-neurons 3 \
  --cluster-initial-z-axis-total-neurons 1 --cluster-max-steps 2 \
  --cluster-nucleus-compression-flag true --cluster-nucleus-compression-slots 32 \
  --cluster-pruning-threshold None --cluster-routing-balance-loss-weight 0.01 \
  --cluster-routing-mode LEARNED --cluster-terminal-top-k 2 --cluster-x-axis-total-neurons 10 \
  --cluster-y-axis-total-neurons 10 --cluster-z-axis-total-neurons 1 --data-num-workers 4 \
  --diagonal-option CombinedDynamicDiagonalConfig --diagonal-option-flag false \
  --expert-attention-use-kv-expert-models-flag false --expert-bias-flag true \
  --expert-stack-num-layers 1 --ff-bias-flag true --ff-chunk-size None --ff-group-count None \
  --ff-grouping-attention-hidden-dim None --ff-grouping-input-order None --ff-grouping-method None \
  --ff-grouping-model-bias-flag None --ff-grouping-model-config None --ff-grouping-model-option \
  None --ff-grouping-rms-norm-epsilon None --ff-grouping-scope None --ff-grouping-sequence-length \
  None --ff-grouping-summary-normalization None --ff-num-layers 1 --ff-stack-activation GELU \
  --ff-stack-apply-output-postprocessing-flag false --ff-stack-hidden-dim 32 \
  --ff-stack-layer-norm-position DISABLED --generator-depth 5 --group-count None \
  --grouping-attention-hidden-dim None --grouping-input-order None --grouping-method None \
  --grouping-model-bias-flag None --grouping-model-config None --grouping-model-option None \
  --grouping-rms-norm-epsilon None --grouping-scope None --grouping-sequence-length None \
  --grouping-summary-normalization None --hidden-dim 32 --image-height 32 --image-patch-embedding \
  LINEAR --image-patch-size 5 --image-patch-stride 3 --input-channels 3 --layer-norm-position \
  AFTER --learning-rate 0.0001 --mask-block-size 4 --mask-option-flag false --mask-ratio 0.5 \
  --monitor-log-every-n-steps 25 --num-epochs 100 --num-experts 4 --reconstruction-head-option \
  ADAPTIVE_LINEAR --recurrent-answer-update-count 10 --recurrent-composition-option \
  TinyRecursiveModelRecurrentConfig --recurrent-compression-slots 12 --recurrent-flag true \
  --recurrent-forward-calls-before-iteration-increment 20000 --recurrent-gradient-transition-count \
  None --recurrent-halting-hidden-state-mode RAW --recurrent-halting-option StickBreakingConfig \
  --recurrent-halting-threshold 0.999 --recurrent-initial-iterations 2 \
  --recurrent-iteration-increment 1 --recurrent-latent-updates-per-answer-update 2 \
  --recurrent-min-steps 2 --recurrent-no-gradient-transition-count 0 \
  --recurrent-ponder-cost-weight 0.01 --recurrent-residual-block-size 1 \
  --recurrent-residual-connection-option AttentionResidualConfig \
  --recurrent-residual-rms-norm-epsilon 1e-06 --recurrent-smooth-iteration-growth-flag true \
  --recurrent-stack-halting-flag true --router-chunk-size None --router-diagonal-option-flag false \
  --router-group-count None --router-grouping-attention-hidden-dim None \
  --router-grouping-input-order None --router-grouping-method None \
  --router-grouping-model-bias-flag None --router-grouping-model-config None \
  --router-grouping-model-option None --router-grouping-rms-norm-epsilon None \
  --router-grouping-scope None --router-grouping-sequence-length None \
  --router-grouping-summary-normalization None --run-test-after-fit false \
  --sampler-switch-loss-weight 0.0 --sampler-zero-centred-loss-weight 0.0 \
  --sequence-expansion-flag false --soft-moe-flag true --soft-moe-num-experts 4 \
  --soft-moe-scoring-hidden-dim 32 --soft-moe-scoring-num-layers 2 --soft-moe-slots-per-expert 4 \
  --stack-dropout-probability 0.1 --stack-num-layers 2 --submodule-stack-layer-norm-position AFTER \
  --trainer-accelerator cpu --trainer-benchmark false --trainer-deterministic false \
  --trainer-devices 1 --trainer-enable-checkpointing true --trainer-enable-model-summary false \
  --trainer-enable-progress-bar false --trainer-gradient-clip-algorithm norm \
  --trainer-gradient-clip-val 1.0 --trainer-limit-val-batches 1.0 --trainer-log-every-n-steps 10 \
  --trainer-max-time 00:11:00:00 --trainer-num-sanity-val-steps 0 --trainer-precision 32-true \
  --trainer-val-check-interval 1.0 --weight-decay-option ExponentialDecayConfig \
  --weight-decay-rate 0.0001 --weight-decay-warmup-batches 5000 --weight-mixture-num-experts 32 \
  --weight-mixture-router-generator-stack-independent-flag true \
  --weight-mixture-router-generator-stack-num-layers 5 \
  --weight-mixture-router-generator-stack-residual-connection-option WeightedResidualConfig \
  --weight-mixture-router-generator-stack-residual-model-flag false \
  --weight-normalization-learnable-scale-flag false --weight-normalization-option None \
  --weight-normalization-position-option DISABLED --weight-option MatrixWeightsMixtureConfig \
  --weight-option-flag true
```

[paper-depth]: https://arxiv.org/abs/2603.15031v1
[paper-hyper]: https://arxiv.org/abs/1609.09106v4
[paper-moe]: https://arxiv.org/abs/2308.00951v2
[paper-sut]: https://aclanthology.org/2023.emnlp-main.12/
[paper-trm]: https://arxiv.org/abs/2510.04871v1

## Workbench

Start the local Workbench from the repository root after installing the
environment.

```text
mise run workbench:start
```

Open [localhost:9000](http://localhost:9000). The **Model** workspace displays
the architecture for a selected package and preset. In **Training**, select
the presets and datasets, review the run plan, and launch the job. Use **Logs**
to compare recorded metrics and inspect run artifacts. [Workbench guide](apps/workbench/README.md)

Use `mise run workbench:status` to check the services and
`mise run workbench:stop` to stop them.

## Results and logs

Each training run writes a directory under `logs/`. For the MNIST quick start,
the path has this form.

```text
logs/quickstart/linears/linear/BASELINE/Mnist/<parameter-id>_<timestamp>/version_*/
```

`result.json` records the final parameters and metrics. The same directory
contains TensorBoard events (`events.out.tfevents.*`), Lightning metadata
(`hparams.yaml`), and, when enabled, a `checkpoints/` directory. To compare
learning curves across runs, launch TensorBoard from the repository root.

```bash
mise exec -- python tools/emperor_dev.py python -- -m tensorboard.main --logdir logs/
```

Use `mise run logs:archive` to archive all logs. To archive just the quick
start, run `mise run logs:archive -- quickstart`. To specify the destination
for an archive of all logs, run `mise run logs:archive -- logs emperor_logs.zip`.

## Project structure

| Path                                       | Contents                                                                                 |
| ------------------------------------------ | ---------------------------------------------------------------------------------------- |
| [`src/emperor/`](src/emperor/)             | Reusable neural network components, datasets, training helpers, and monitoring callbacks |
| [`src/models/`](src/models/)               | Runnable model packages and experiment presets                                           |
| [`src/model_runtime/`](src/model_runtime/) | Shared interfaces for model inspection and experiment execution                          |
| [`apps/workbench/`](apps/workbench/)       | Browser interface and local API for inspecting models and managing runs                  |

## License

The original source code, documentation, and assets are licensed under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) except where
otherwise noted. See [LICENSE](LICENSE) for the full terms and [NOTICE](NOTICE)
for ownership, scope, and third-party exclusions.
