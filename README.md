# Emperor

**A modular PyTorch research framework for rapid prototyping and evaluation of machine learning algorithms.**

[![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](mise.toml)
[![PyTorch 2.12](https://img.shields.io/badge/PyTorch-2.12-EE4C2C?logo=pytorch&logoColor=white)](#environment-setup)
[![License: CC BY-NC 4.0](https://img.shields.io/badge/License-CC_BY--NC_4.0-4C566A)](LICENSE)

**Current package version:** `0.1.0`

Emperor lets you build compact, adaptive neural networks from reusable
components and compare their architectures under controlled conditions.
For example, you can change how a network routes inputs to experts while
keeping the dataset and training procedure fixed.

[About the author](#about-the-author) · [Research mission](#research-mission) ·
[Support our research](#support-our-research) ·
[Installation](#environment-setup) · [Quick start](#quick-start) ·
[Experiments](#running-experiments) ·
[Growing neuron cluster example](#growing-neuron-cluster-example) ·
[Workbench](#workbench) · [Results and logs](#results-and-logs)

## About the author

I develop Emperor as part of my [AI research](https://inkraven.de/en/blog/).
I write about my work in AI and web development at [InkRaven](https://inkraven.de/).

## Research mission

We research how compact neural networks can learn and reason with limited
computing resources. Our long-term goal is to develop a learning algorithm
that could enable **synthetic superintelligence on a single GPU**.

We investigate whether adding independently parameterized networks to a
growing cluster can improve its ability to reason while keeping the
dimensionality of its internal representations fixed. In the
[reference experiment](#growing-neuron-cluster-example), each internal vector
has 32 features. Each additional network increases the total parameter count
while leaving the vector width unchanged.

We use Emperor to study iterative reasoning in latent space, data-dependent
parameters, adaptive computation, and learned routing in dynamic neuron
clusters. Our research also covers memory, test-time training, and mixtures
of experts. We compare variants with a reference model to assess how these
mechanisms, individually and in combination, affect predictive performance,
memory use, and computational cost.

## Support our research

Additional GPU time would allow us to compare more architectures under
controlled conditions and assess how consistently each model performs
across independent training runs.

We welcome contributions of GPU time, cloud credits, or access to research
computing infrastructure. To discuss how you can support our experiments,
contact us at [hello@inkraven.de](mailto:hello@inkraven.de).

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

<a name="emperor-model-example"></a>

## Growing neuron cluster example

This example uses Emperor to build a cluster of compact adaptive reasoning
models. Each model, called a *Neuron*, combines iterative reasoning in latent
space with data-dependent parameters. The cluster learns to route each image
through a subset of its Neurons.

The experiment asks whether a shared representation with 32 features per
vector can support two tasks with different demands. Classifying a handwritten
digit may require little information about stroke width. Reconstructing a
missing part of the same digit may require preserving that detail.

The cluster starts with nine Neurons. During training, it can add Neurons at vacant
neighboring positions when the growth criteria are met, up to the grid’s capacity.
Each Neuron contains a nucleus that processes the sequence and a terminal router that
generates a probability distribution over nearby Neurons. The router sends the sequence
to the $k$ Neurons with the highest probabilities, allowing each sequence to take its
own route and revisit earlier Neurons. On each visit, the Neuron compresses the incoming
sequence before passing it to the nucleus. Following the dispatch rule from [*From
Sparse to Soft Mixtures of Experts*][paper-moe], it forms a shorter sequence whose
vectors are weighted sums of the input vectors. The corresponding combination rule maps
the nucleus output back to the original sequence positions. [Attention
Residuals][paper-depth] then combine the Neuron’s response with earlier sequence
representations in a learned weighted sum. After mixing the branch responses, the
cluster applies a sequence-level adaptation of the stick-breaking rule from the [*Sparse
Universal Transformer*][paper-sut] to decide separately for each sequence whether it
continues to another routing round.

The nucleus contains a latent-space reasoning model that follows the two-state procedure
of the [Tiny Recursive Model][paper-trm]. It reuses a two-layer transformer encoder
adapted from the [Sparse Universal Transformer][paper-sut] to refine a latent reasoning
feature and update a proposed solution. At the start of each recurrent step, learned
compression pools information across positions to form a shorter, more abstract
representation of the sequence. Both transformer layers operate on this compressed
representation. Decompression then maps their output back to the step’s original
sequence positions before the next step begins. Each encoder layer uses [Soft Mixture of
Experts][paper-moe] in its feed-forward branch. Its attention branch applies soft expert
routing to a design drawn from [*Mixture of Attention Heads*][paper-moa], with
expert-specific query and output projections and shared keys and values. Each encoder
layer has its own memory module, which pools information from the compressed sequence to
generate memory tokens. These tokens supply additional keys and values, allowing
attention to decide how much they contribute to the update at each position in the
compressed sequence. Attention residuals combine solution proposals across cycles. After
each reasoning cycle, a learned stick-breaking gate determines which positions continue
refining their proposed solutions, so positions within the same sequence can receive
different numbers of updates. During training, the cycle limit increases from a small
initial budget to a preset maximum.

Drawing on [*HyperNetworks*][paper-hyper], each adaptive projection splits its input
sequence into groups of tokens and sums the vectors within each group to form a context
vector. A weight generator uses that context vector to produce a probability
distribution over a learned bank of weight matrices. The weighted sum of the bank gives
the group its own projection matrix, and a separate generator uses the same context
vector to produce its bias. The resulting matrix and bias are applied to every token in
the group, so the same learned parameters can produce different transformations for
different groups.

The training protocol jointly optimizes image classification and masked RGB
reconstruction across six labeled datasets, with two adaptive heads sharing the features
from a single backbone pass over each masked image. Validation measures classification
on clean images and reconstruction on deterministically masked images in separate
passes.

The working paper [**Growing Neuron Cluster of Adaptive Reasoning Models**](https://inkraven.de/en/blog/emperor-adaptive-latent-space-reasoning/)
describes the architecture and reports preliminary results. The cluster
remained at nine Neurons throughout the reported run, so the effect of
cluster growth on performance remains an open question.

### Run the example

From the repository root of the current checkout, run `mise run setup --profile cpu`.
The [paper’s reference revision](https://github.com/InkRavenMedia/emperor/tree/17224c301f0bb2766ff719a62c62b276dcd5ba03)
contains the code used for the reported VIT-016-C03 run. That run used a
reconstruction-loss weight of 1.0. The example below trains the same cluster
architecture from fresh weights with a reconstruction-loss weight of 4.0.

The six labeled datasets are MNIST, Fashion-MNIST, CIFAR-10, CIFAR-100,
SVHN, and ImageNet-32.
Place the ImageNet-32 files `train_data_batch_1` through `train_data_batch_10` and
`val_data` in `data/imagenet32/` before training.

The CPU run stops at 100 epochs or 11 hours, whichever comes first.

```bash
mise run experiment -- \
  --model-type vit \
  --model expert_linear_adaptive \
  --preset baseline \
  --experiment-task image-classification-reconstruction \
  --datasets mixed-image-pretraining-extended \
  --logdir vit-016-reconstruction-weight-4 \
  --monitors neuron_cluster \
  --config \
  --adaptive-generator-stack-activation GELU \
  --adaptive-generator-stack-hidden-dim 32 \
  --adaptive-generator-stack-last-layer-bias-option DISABLED \
  --adaptive-generator-stack-layer-norm-position BEFORE \
  --adaptive-generator-stack-normalization RMS_NORM \
  --adaptive-generator-stack-num-layers 5 \
  --adaptive-generator-stack-residual-connection-option WeightedResidualConfig \
  --adaptive-generator-stack-residual-model-flag false \
  --attention-option SoftMixtureAttentionConfig \
  --attention-soft-moe-num-experts 4 \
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
  --batch-size 64 \
  --bias-option GeneratorDynamicBiasConfig \
  --bias-option-flag true \
  --callback-checkpoint-flag true \
  --callback-early-stopping-metric validation/reconstruction_loss \
  --callback-early-stopping-mode MIN \
  --callback-early-stopping-patience 0 \
  --chunk-size None \
  --cluster-adaptive-router-flag true \
  --cluster-attention-residual-flag true \
  --cluster-flag true \
  --cluster-growth-local-maturity-flag true \
  --cluster-growth-threshold 100000 \
  --cluster-growth-warmup-steps 20000 \
  --cluster-halting-flag true \
  --cluster-halting-hidden-state-mode RAW \
  --cluster-halting-min-steps 1 \
  --cluster-halting-option StickBreakingConfig \
  --cluster-halting-ponder-cost-weight 1.0 \
  --cluster-halting-threshold 0.999 \
  --cluster-initial-x-axis-total-neurons 3 \
  --cluster-initial-y-axis-total-neurons 3 \
  --cluster-initial-z-axis-total-neurons 1 \
  --cluster-max-steps 2 \
  --cluster-nucleus-compression-flag true \
  --cluster-nucleus-compression-slots 32 \
  --cluster-pruning-threshold None \
  --cluster-routing-balance-loss-weight 0.01 \
  --cluster-routing-mode LEARNED \
  --cluster-terminal-top-k 2 \
  --cluster-x-axis-total-neurons 11 \
  --cluster-y-axis-total-neurons 11 \
  --cluster-z-axis-total-neurons 1 \
  --data-num-workers 4 \
  --diagonal-option CombinedDynamicDiagonalConfig \
  --diagonal-option-flag false \
  --expert-attention-use-kv-expert-models-flag false \
  --expert-bias-flag true \
  --expert-stack-num-layers 1 \
  --ff-bias-flag true \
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
  --ff-stack-activation GELU \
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
  --mask-block-size 4 \
  --mask-option-flag false \
  --mask-ratio 0.5 \
  --monitor-log-every-n-steps 25 \
  --num-epochs 100 \
  --num-experts 4 \
  --reconstruction-head-option ADAPTIVE_LINEAR \
  --recurrent-answer-update-count 10 \
  --recurrent-composition-option TinyRecursiveModelRecurrentConfig \
  --recurrent-compression-slots 12 \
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
  --expert-option SoftMixtureOfExpertsConfig \
  --soft-moe-num-experts 4 \
  --soft-moe-scoring-hidden-dim 32 \
  --soft-moe-scoring-num-layers 2 \
  --soft-moe-slots-per-expert 4 \
  --stack-dropout-probability 0.1 \
  --stack-num-layers 2 \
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
  --trainer-max-time 00:11:00:00 \
  --trainer-num-sanity-val-steps 0 \
  --trainer-precision 32-true \
  --trainer-val-check-interval 1.0 \
  --weight-decay-option ExponentialDecayConfig \
  --weight-decay-rate 0.0001 \
  --weight-decay-warmup-batches 5000 \
  --weight-mixture-num-experts 32 \
  --weight-mixture-router-generator-stack-independent-flag true \
  --weight-mixture-router-generator-stack-num-layers 5 \
  --weight-mixture-router-generator-stack-residual-connection-option WeightedResidualConfig \
  --weight-mixture-router-generator-stack-residual-model-flag false \
  --weight-normalization-learnable-scale-flag false \
  --weight-normalization-option None \
  --weight-normalization-position-option DISABLED \
  --weight-option MatrixWeightsMixtureConfig \
  --weight-option-flag true \
  --classifier-head-option ADAPTIVE_LINEAR \
  --mixed-image-sources mnist,fashion-mnist,cifar10,cifar100,svhn,image-net32 \
  --objective both \
  --reconstruction-head-bank-size 32 \
  --reconstruction-loss-weight 4.0 \
  --classifier-head-bank-size 12
```

[paper-depth]: https://arxiv.org/abs/2603.15031v1
[paper-hyper]: https://arxiv.org/abs/1609.09106v4
[paper-moa]: https://aclanthology.org/2022.emnlp-main.278/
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
