"""Time two Neuron source trees on the same host, alternating sample order.

    tools/benchmark_neuron_pairs.py BASE_SRC NEW_RESULTS_DIR [benchmark options]

Run the ordinary benchmark's exact reference checks separately. See
src/emperor/neuron/EXECUTION.md for the full comparison procedure.
"""

from __future__ import annotations

import argparse
import multiprocessing
import sys
from collections.abc import Iterator
from contextlib import redirect_stdout
from functools import partial
from pathlib import Path
from threading import Barrier

ROOT = Path(__file__).resolve().parents[1]


def alternating_samples(barrier: Barrier, side: int, count: int) -> Iterator[int]:
    # Neither worker starts a timed sample during its peer's setup or cleanup.
    barrier.wait()
    for index in range(count):
        first = index % 2 == side
        if not first:
            barrier.wait()
        yield index
        if first:
            barrier.wait()
        barrier.wait()


def run_worker(
    source: Path, output: Path, barrier: Barrier, side: int, options: list[str]
) -> None:
    try:
        # A fresh interpreter is essential. Both runs use the same test fixtures.
        sys.path[:0] = [str(source), str(ROOT / "tests")]
        import benchmark_neuron

        loaded = Path(benchmark_neuron.emperor.neuron.__file__).resolve()
        if not loaded.is_relative_to(source):
            raise RuntimeError(f"Expected Neuron from {source}, loaded {loaded}.")
        samples = partial(alternating_samples, barrier, side)
        with output.open("x", encoding="utf-8") as stream, redirect_stdout(stream):
            benchmark_neuron.main(["--samples", *options], samples)
    except BaseException:
        barrier.abort()
        raise


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("baseline_src", type=Path)
    parser.add_argument("results_dir", type=Path)
    args, options = parser.parse_known_args()
    if any(
        arg.split("=")[0] in ("--save-reference", "--check-reference")
        for arg in options
    ):
        parser.error("Use benchmark_neuron.py for reference checks.")
    baseline = args.baseline_src.resolve()
    if not (baseline / "emperor/neuron/__init__.py").is_file():
        parser.error("The baseline must contain the emperor/neuron package.")
    args.results_dir.mkdir(parents=True)
    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(2, timeout=300)
    workers = [
        ctx.Process(
            target=run_worker,
            args=(source, args.results_dir / name, barrier, side, options),
        )
        for side, (name, source) in enumerate(
            (("before.jsonl", baseline), ("after.jsonl", ROOT / "src"))
        )
    ]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    if any(worker.exitcode for worker in workers):
        raise SystemExit("Paired comparison failed. Discard partial results.")
    print(f"Paired results saved in {args.results_dir}")


if __name__ == "__main__":
    main()
