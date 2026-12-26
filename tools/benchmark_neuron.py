"""Reproduce the synthetic Neuron benchmarks from the project root.

    PYTHONPATH=src:tests torchenv/bin/python tools/benchmark_neuron.py --help

Use the same script and test fixtures with a different source tree first on
PYTHONPATH to compare revisions. See src/emperor/neuron/EXECUTION.md.
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import statistics
import tempfile
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass
from itertools import accumulate
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import torch
from torch import Tensor
from torch.profiler import ProfilerActivity, profile

import emperor.neuron
from emperor.linears import LinearLayerConfig
from emperor.neuron import (
    FixedRoundsExitConfig,
    IndependentFeedbackConfig,
    LocalSequenceLearningConfig,
    NeuronCluster,
    NeuronClusterConfig,
    NeuronClusterMonitorCallback,
    NeuronFeedbackConfig,
    NeuronFeedbackOptions,
    NeuronSequenceRoutingOptions,
    PreviousVisitSumConfig,
    TerminalRoutingTreeConfig,
    TerminalRoutingTreeDepthOptions,
)
from emperor.transformer import TransformerEncoderLayerState
from unit.test_memory import make_memory_config
from unit.test_neuron import NeuronTestCase
from unit.test_neuron_cluster_monitor import FakeExperiment, FakeLightningModule
from unit.test_transformer import encoder_stack


@dataclass(frozen=True)
class Case:
    name: str
    batch: int
    width: int = 4
    tokens: int = 0
    side: int = 2
    top_k: int = 2
    hops: int = 1
    beam: int = 1
    route: str = "learned"
    train: bool = False
    tree: bool = False
    memory: bool = False
    local: bool = False
    growth: bool = False
    monitor: bool = False
    halt_threshold: float | None = None

    def configuration(self) -> NeuronClusterConfig:
        fixture = NeuronTestCase()
        fixture.input_dim = self.width
        neuron = fixture.neuron_config()
        neuron.terminal_config.sampler_config.top_k = self.top_k
        if self.tree:
            neuron.terminal_config.routing_tree_config = TerminalRoutingTreeConfig(
                depth=TerminalRoutingTreeDepthOptions.TWO,
                direction_branch_counts=(4,),
                direction_top_k=(2,),
            )
        if self.memory:
            neuron.axons_config.memory_config = make_memory_config(
                input_dim=self.width, output_dim=self.width
            )
        if self.tokens:
            processor = encoder_stack(embedding_dim=self.width, num_layers=1)
            attention = processor.layer_config.layer_model_config.attention_config
            # The old implementation also needs capacity for converging beams.
            attention.batch_size = self.batch * self.beam
            attention.source_sequence_length = self.tokens
            attention.target_sequence_length = self.tokens
            neuron.nucleus_config.model_config = processor
        else:
            neuron.nucleus_config.model_config.scale = 1 / self.width
        capacity = 64 if self.growth else self.side
        config = NeuronClusterConfig(
            neuron_config=neuron,
            x_axis_total_neurons=capacity,
            y_axis_total_neurons=capacity,
            z_axis_total_neurons=64 if self.growth else 1,
            initial_x_axis_total_neurons=self.side,
            initial_y_axis_total_neurons=self.side,
            initial_z_axis_total_neurons=1,
            growth_threshold=1_000_000 if self.growth else None,
            escape_driven_growth_flag=self.growth,
            max_steps=self.hops,
            beam_width=self.beam,
            sequence_routing_mode=(
                NeuronSequenceRoutingOptions.LEARNED if self.tokens else None
            ),
        )
        if self.halt_threshold is not None:
            config.halting_config = fixture.halting_config(
                self.width, self.halt_threshold
            )
        if self.local:
            config.learning_config = LocalSequenceLearningConfig(
                feedback=NeuronFeedbackConfig(
                    feedback_option=NeuronFeedbackOptions.MEMORY,
                    memory=PreviousVisitSumConfig(),
                    projections=IndependentFeedbackConfig(
                        memory=LinearLayerConfig(bias_flag=True)
                    ),
                ),
                exit=FixedRoundsExitConfig(rounds=self.hops + 1),
            )
        return config

    @torch.no_grad()
    def control_routes(self, cluster: NeuronCluster, inputs: Tensor) -> None:
        if self.route == "learned":
            return
        # Keep real routers and gradients. Control entry load, then revisit the
        # winner to guarantee the requested depth, including repeated memory reads.
        entry = cluster.entry_sampler.router.model.layers[0].model
        entry.weight_params.zero_()
        entry.bias_params.zero_()
        if self.route == "balanced":
            entry.weight_params.fill_diagonal_(1)
            inputs.zero_()
            rows = torch.arange(self.batch, device=inputs.device)
            inputs[rows, rows % len(cluster.cluster)] = 1
        else:
            entry.bias_params[0] = 4
        for name, site in cluster.cluster.items():
            coordinate = [int(value) for value in name.split("_")[1:]]
            index = site.terminal.neuron_connections.tolist().index(coordinate)
            router = site.terminal.sampler.router.model.layers[0].model
            router.weight_params.zero_()
            router.bias_params.zero_()
            router.bias_params[index] = 4
        if self.halt_threshold is not None:
            cluster.halting_model.halting_gate_model.layers[
                0
            ].model.weight_params.zero_()


CASES = (
    Case("single", 1),
    Case("small", 32),
    Case("medium", 256),
    Case("large", 1024),
    Case("wide", 256, width=128, top_k=4),
    Case("balanced", 256, top_k=1, hops=3, route="balanced"),
    Case("concentrated", 256, top_k=1, hops=3, route="concentrated"),
    Case("halt-early", 128, top_k=1, hops=4, route="balanced", halt_threshold=0.4),
    Case("halt-late", 128, top_k=1, hops=4, route="balanced", halt_threshold=0.999),
    Case("tensor-beam", 128, beam=2, hops=2),
    Case("axons", 256, memory=True),
    Case("tree", 256, tree=True),
    Case("encoder-small", 4, width=16, tokens=8),
    Case("encoder", 32, width=32, tokens=32),
    Case("encoder-long", 32, width=32, tokens=128),
    Case("encoder-dense", 64, width=16, tokens=32, side=4, top_k=4),
    Case("encoder-beam", 16, width=16, tokens=32, hops=2, beam=2),
    Case("encoder-train", 32, width=32, tokens=32, top_k=4, train=True),
    Case("train", 128, train=True),
    Case("growth", 128, train=True, growth=True),
    Case("monitor", 128, train=True, monitor=True),
    Case("local", 1024, top_k=1, hops=2, route="concentrated", local=True, train=True),
)


class Workload:
    def __init__(self, case: Case, config: NeuronClusterConfig, device: torch.device):
        self.case = case
        self.device = device
        self.model = config.build().to(device).train(case.train)
        shape = (
            (case.batch, case.tokens, case.width)
            if case.tokens
            else (case.batch, case.width)
        )
        self.hidden = torch.randn(shape).to(device)
        case.control_routes(self.model, self.hidden)
        self.inputs = self.hidden
        if case.tokens:
            padding = torch.zeros(shape[:2], dtype=torch.bool, device=device)
            padding[::3, -2:] = True
            self.inputs = TransformerEncoderLayerState(
                self.hidden, key_padding_mask=padding
            )
        self.monitor = None
        if case.monitor:
            self.experiment = FakeExperiment()
            self.host = FakeLightningModule(self.model, self.experiment)
            self.monitor = NeuronClusterMonitorCallback(log_every_n_steps=1)
            self.monitor.on_fit_start(None, self.host)

    def close(self) -> None:
        if self.monitor is not None:
            self.monitor.on_fit_end(None, self.host)

    def synchronize(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def clear(self) -> None:
        self.model.zero_grad(set_to_none=True)
        self.hidden.grad = None
        if self.monitor is not None:
            self.host.logged_scalars.clear()
            self.experiment.histograms.clear()
            self.experiment.images.clear()

    def forward(self) -> tuple[Tensor, Tensor, Tensor | None]:
        result = self.model(self.inputs)
        if self.case.tokens:
            return result.hidden, result.loss, result.key_padding_mask
        return result[0], result[1], None

    def observe(self) -> None:
        if self.monitor is not None:
            self.host.global_step += 1
            self.monitor.on_train_batch_end(None, self.host, None, None, 0)

    def verify(self, path: Path, save: bool) -> list[tuple[str, int]]:
        # Run the same gradient probe for eval and train, outside latency samples.
        initial = deepcopy(self.model.state_dict())
        if not save:
            reference = torch.load(path, map_location=self.device, weights_only=True)
            if tuple(initial) != tuple(reference["initial"]):
                raise ValueError(f"{self.case.name} changed checkpoint key order.")
            torch.testing.assert_close(initial, reference["initial"], rtol=0, atol=0)
            self.model.load_state_dict(reference["initial"], strict=True)
        self.hidden.requires_grad_(True)
        visits: list[tuple[str, int]] = []
        hooks = []
        for name, site in self.model.cluster.items():
            hooks.append(
                site.nucleus.register_forward_pre_hook(
                    lambda _, inputs, site=name: visits.append(
                        (site, len(getattr(inputs[0], "hidden", inputs[0])))
                    )
                )
            )
        try:
            hidden, loss, mask = self.forward()
        finally:
            for hook in hooks:
                hook.remove()
        (hidden.square().mean() + loss).backward()
        self.observe()
        actual = {
            "initial": initial,
            "parameters": tuple(name for name, _ in self.model.named_parameters()),
            "visits": visits,
            "inputs": self.hidden.detach(),
            "hidden": hidden.detach(),
            "loss": loss.detach(),
            "mask": mask,
            "input_gradient": self.hidden.grad,
            "parameter_gradients": {
                key: p.grad for key, p in self.model.named_parameters()
            },
            "buffers": dict(self.model.named_buffers()),
            "after": self.model.state_dict(),
        }
        if not self.case.train:
            with torch.inference_mode():
                actual["inference"] = self.forward()
        if save:
            torch.save(actual, path)
        else:
            for key in ("parameters", "visits"):
                if actual.pop(key) != reference.pop(key):
                    raise ValueError(f"{self.case.name} changed {key} or their order.")
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        return visits

    def step(self) -> tuple[float, float, float, float]:
        self.clear()
        self.synchronize()
        cpu_start = process_time_ns()
        start = perf_counter_ns()
        output, loss, _ = self.forward()
        self.synchronize()
        forward = perf_counter_ns()
        backward = forward
        if self.case.train:
            (output.square().mean() + loss).backward()
            self.synchronize()
            backward = perf_counter_ns()
        self.observe()
        self.synchronize()
        end = perf_counter_ns()
        cpu = process_time_ns() - cpu_start
        return (
            (forward - start) / 1e6,
            (backward - forward) / 1e6,
            (end - start) / 1e6,
            cpu / 1e6,
        )

    def allocations(self) -> dict[str, int]:
        """One separate profiled step. Sum allocation events once across nested ops."""
        self.clear()
        self.synchronize()
        activities = [ProfilerActivity.CPU]
        if self.device.type == "cuda":
            activities.append(ProfilerActivity.CUDA)
            torch.cuda.reset_peak_memory_stats(self.device)
            starting_bytes = torch.cuda.memory_allocated(self.device)
        with profile(activities=activities, profile_memory=True) as trace:
            self.step()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "trace.json"
            trace.export_chrome_trace(str(path))
            events = json.loads(path.read_text())["traceEvents"]
        # Total Allocated can include storage retained across profiles. Start
        # this step at zero and account for each allocation and free once.
        cpu = sorted(
            (
                event
                for event in events
                if event["name"] == "[memory]" and event["args"]["Device Type"] == 0
            ),
            key=lambda event: event["ts"],
        )
        changes = [event["args"]["Bytes"] for event in cpu]
        allocations = [size for size in changes if size > 0]
        metrics = {
            "cpu_allocations": len(allocations),
            "cpu_bytes_allocated": sum(allocations),
            "cpu_peak_live_bytes": max(accumulate(changes, initial=0)),
            "cpu_ops": sum(event.get("cat") == "cpu_op" for event in events),
        }
        if self.device.type == "cuda":
            metrics["gpu_peak_extra_bytes"] = (
                torch.cuda.max_memory_allocated(self.device) - starting_bytes
            )
        return metrics


def distribution(samples: list[float]) -> dict[str, float]:
    lower, _, upper = statistics.quantiles(samples, n=4, method="inclusive")
    return {"median_ms": statistics.median(samples), "q1_ms": lower, "q3_ms": upper}


SampleOrder = Callable[[int], Iterable[int]]


@contextmanager
def warmed_workload(
    case: Case, config: NeuronClusterConfig, args: argparse.Namespace
) -> Iterator[Workload]:
    gc.collect()
    torch.manual_seed(args.seed)
    workload = Workload(case, config, args.device)
    try:
        workload.hidden.requires_grad_(case.train)
        with torch.inference_mode(not case.train):
            for _ in range(args.warmup):
                workload.step()
            yield workload
    finally:
        workload.close()


def benchmark(
    case: Case, args: argparse.Namespace, samples: SampleOrder = range
) -> dict:
    config = case.configuration()
    result = {"case": asdict(case)}
    if args.save_reference or args.check_reference:
        directory = args.save_reference or args.check_reference
        torch.manual_seed(args.seed)
        probe = Workload(case, config, args.device)
        try:
            result["visits"] = probe.verify(
                directory / f"{case.name}.pt", save=bool(args.save_reference)
            )
        finally:
            probe.close()
        del probe
        result["reference"] = "saved" if args.save_reference else "exact"

    torch.manual_seed(args.seed)
    builds = []
    for iteration in samples(1 + args.builds):
        # Release cyclic module/delegate graphs outside the interval.
        gc.collect()
        start = perf_counter_ns()
        model = config.build()
        elapsed = (perf_counter_ns() - start) / 1e6
        if iteration:
            builds.append(elapsed)
        del model
    result["cpu_build"] = distribution(builds)
    with warmed_workload(case, config, args) as workload:
        timings = [workload.step() for _ in samples(args.repeat)]
    result["forward"] = distribution([t[0] for t in timings])
    if case.train:
        result["backward"] = distribution([t[1] for t in timings])
    result["step"] = distribution([t[2] for t in timings])
    result["cpu_time"] = distribution([t[3] for t in timings])
    result["samples_per_second"] = case.batch * 1000 / result["step"]["median_ms"]
    if args.samples:
        result["build_samples_ms"] = builds
        result["step_samples_ms"] = [t[2] for t in timings]
    return result


def main(argv: list[str] | None = None, samples: SampleOrder = range) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument(
        "--case",
        action="append",
        choices=[case.name for case in CASES],
        help="Select one or more workloads. Defaults to all.",
    )
    parser.add_argument(
        "--device",
        type=torch.device,
        default="cpu",
        choices=[torch.device("cpu"), torch.device("cuda")],
    )
    parser.add_argument("--seed", type=int, default=520)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--builds", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=25)
    parser.add_argument(
        "--samples",
        action="store_true",
        help="Include individual build and step times.",
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Trace a freshly warmed copy of each case after all timing is complete.",
    )
    reference = parser.add_mutually_exclusive_group()
    reference.add_argument(
        "--save-reference",
        type=Path,
        help="Save per-case states, outputs and gradients in this directory.",
    )
    reference.add_argument(
        "--check-reference",
        type=Path,
        help="Require exact agreement with a saved reference.",
    )
    args = parser.parse_args(argv)
    if min(args.builds, args.repeat) < 2 or min(args.threads, args.warmup) < 1:
        parser.error(
            "Use positive threads and warmups, and at least two builds and repetitions."
        )
    if args.device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this environment.")
    if args.save_reference:
        args.save_reference.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(args.threads)
    environment = {
        "torch": torch.__version__,
        "python": platform.python_version(),
        "device": str(args.device),
        "cpu": platform.processor() or platform.machine(),
        "gpu": torch.cuda.get_device_name() if args.device.type == "cuda" else None,
        "threads": args.threads,
        "warmup": args.warmup,
        "repeat": args.repeat,
        "builds": args.builds,
        "seed": args.seed,
        "profile_after_timing": args.profile,
        "source": emperor.neuron.__file__,
    }
    print(json.dumps({"environment": environment}), flush=True)
    # Earlier profiler traces change CPU allocator behavior for subsequent
    # cases. Finish every timed sample before collecting the first trace.
    pending = []
    for case in CASES:
        if args.case is not None and case.name not in args.case:
            continue
        result = benchmark(case, args, samples)
        if args.profile:
            pending.append((case, result))
        else:
            print(json.dumps(result), flush=True)
    for case, result in pending:
        with warmed_workload(case, case.configuration(), args) as workload:
            result["profile"] = workload.allocations()
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
