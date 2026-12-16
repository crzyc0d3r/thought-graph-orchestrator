"""CLI benchmark comparing IO, CoT, ToT, and GoT across decomposable reasoning tasks."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Callable, Optional, Sequence

from .controller import (
    Controller,
    build_cot_topology,
    build_got_topology,
    build_io_topology,
    build_tot_topology,
)
from .graph import GraphOfOperations
from .llm_adapter import (
    TaskBundle,
    build_language_model_backend,
    generate_set_intersection_instance,
    generate_sorting_instance,
    make_set_intersection_bundle,
    make_set_intersection_initial_state,
    make_sorting_bundle,
    make_sorting_initial_state,
    set_intersection_error_count,
    sorting_error_count,
)


def _evaluate_topology_on_task(
    topology_name: str,
    topology_factory: Callable[[], GraphOfOperations],
    bundle: TaskBundle,
    instance_factory: Callable[[int], dict[str, Any]],
    error_fn: Callable[[dict[str, Any]], int],
    trials: int,
    base_seed: int,
    noise_level: float,
    prefer_env_llm: bool,
) -> dict[str, Any]:
    errors: list[int] = []
    exact_hits: list[int] = []
    scores: list[float] = []
    volumes: list[int] = []
    latencies: list[int] = []
    ratios: list[float] = []
    vertex_counts: list[int] = []
    edge_counts: list[int] = []

    for trial_idx in range(trials):
        trial_seed = base_seed + trial_idx * 97
        initial_state = instance_factory(trial_seed)
        llm = build_language_model_backend(
            seed=trial_seed + 13,
            noise_level=noise_level,
            prefer_env_llm=prefer_env_llm,
        )
        goo = topology_factory()
        controller = Controller(
            graph_of_operations=goo,
            prompter=bundle.prompter,
            parser=bundle.parser,
            evaluator=bundle.evaluator,
            llm=llm,
        )
        execution = controller.run(initial_state)
        best = execution.best_thought
        err = error_fn(best.state)

        errors.append(err)
        exact_hits.append(1 if (err == 0 and best.valid) else 0)
        scores.append(float(best.score if best.score is not None else 0.0))
        volumes.append(execution.metrics.volume)
        latencies.append(execution.metrics.latency)
        ratios.append(execution.metrics.volume_per_latency)
        vertex_counts.append(execution.metrics.total_vertices)
        edge_counts.append(execution.metrics.total_edges)

    denom = float(max(1, trials))
    return {
        "topology": topology_name,
        "trials": trials,
        "mean_error": round(sum(errors) / denom, 3),
        "exact_accuracy": round(sum(exact_hits) / denom, 3),
        "mean_score": round(sum(scores) / denom, 4),
        "mean_volume": round(sum(volumes) / denom, 2),
        "mean_latency": round(sum(latencies) / denom, 2),
        "volume_latency_ratio": round(sum(ratios) / denom, 3),
        "mean_vertices": round(sum(vertex_counts) / denom, 1),
        "mean_edges": round(sum(edge_counts) / denom, 1),
    }


def run_benchmarks(
    task_filter: str = "all",
    trials: int = 5,
    seed: int = 42,
    noise_level: float = 0.35,
    prefer_env_llm: bool = False,
) -> dict[str, Any]:
    """Run IO, CoT, ToT, and GoT benchmarks across sorting and set intersection."""
    if trials < 1:
        raise ValueError("trials must be >= 1.")

    topologies: list[tuple[str, Callable[[], GraphOfOperations]]] = [
        ("IO", build_io_topology),
        ("CoT", lambda: build_cot_topology(num_steps=4)),
        ("ToT", lambda: build_tot_topology(depth=4, num_branches=4, keep_best=2)),
        (
            "GoT",
            lambda: build_got_topology(
                num_splits=4,
                branch_candidates=4,
                merge_candidates=3,
                max_refinements=3,
            ),
        ),
    ]

    report: dict[str, Any] = {
        "config": {
            "trials": trials,
            "seed": seed,
            "noise_level": noise_level,
            "prefer_env_llm": prefer_env_llm,
        },
        "tasks": {},
    }

    if task_filter in ("all", "sorting"):
        sorting_bundle = make_sorting_bundle()
        sorting_rows = [
            _evaluate_topology_on_task(
                topology_name=name,
                topology_factory=factory,
                bundle=sorting_bundle,
                instance_factory=lambda s: make_sorting_initial_state(
                    generate_sorting_instance(seed=s, length=32)
                ),
                error_fn=lambda st: sorting_error_count(st["original"], st["current"]),
                trials=trials,
                base_seed=seed,
                noise_level=noise_level,
                prefer_env_llm=prefer_env_llm,
            )
            for name, factory in topologies
        ]
        report["tasks"]["sorting_32"] = sorting_rows

    if task_filter in ("all", "intersection"):
        inter_bundle = make_set_intersection_bundle()
        inter_rows = [
            _evaluate_topology_on_task(
                topology_name=name,
                topology_factory=factory,
                bundle=inter_bundle,
                instance_factory=lambda s: make_set_intersection_initial_state(
                    generate_set_intersection_instance(
                        seed=s,
                        num_subsets=8,
                        subset_size=28,
                    )
                ),
                error_fn=lambda st: set_intersection_error_count(st["all_sets"], st["current"]),
                trials=trials,
                base_seed=seed + 500,
                noise_level=noise_level,
                prefer_env_llm=prefer_env_llm,
            )
            for name, factory in topologies
        ]
        report["tasks"]["set_intersection_8x28"] = inter_rows

    return report


def _format_table(task_title: str, rows: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    lines.append(f"=== {task_title} ===")
    header = (
        f"{'Scheme':<8} | {'Accuracy':>8} | {'MeanErr':>7} | {'Score':>6} | "
        f"{'Volume':>6} | {'Latency':>7} | {'Vol/Lat':>7} | {'|V|':>5} | {'|E|':>5}"
    )
    lines.append(header)
    lines.append("-" * len(header))
    for row in rows:
        lines.append(
            f"{row['topology']:<8} | "
            f"{row['exact_accuracy'] * 100.0:>7.1f}% | "
            f"{row['mean_error']:>7.2f} | "
            f"{row['mean_score']:>6.3f} | "
            f"{row['mean_volume']:>6.2f} | "
            f"{row['mean_latency']:>7.2f} | "
            f"{row['volume_latency_ratio']:>7.2f} | "
            f"{row['mean_vertices']:>5.1f} | "
            f"{row['mean_edges']:>5.1f}"
        )
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="thought_graph",
        description=(
            "Arbitrary Directed Graph-of-Thoughts (GoT) Reasoning Runtime benchmarking "
            "IO, CoT, ToT, and GoT on decomposable tasks."
        ),
    )
    parser.add_argument(
        "--task",
        choices=("all", "sorting", "intersection"),
        default="all",
        help="Benchmark task suite to execute (default: all).",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=5,
        help="Number of seeded problem instances per scheme (default: 5).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base random seed for deterministic benchmark generation (default: 42).",
    )
    parser.add_argument(
        "--noise",
        type=float,
        default=0.35,
        help="Simulated generation noise rate when running offline (default: 0.35).",
    )
    parser.add_argument(
        "--use-env-llm",
        action="store_true",
        help="Use OPENAI_API_KEY or ANTHROPIC_API_KEY urllib backend if set in environment.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit benchmark report as formatted JSON.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    report = run_benchmarks(
        task_filter=args.task,
        trials=args.trials,
        seed=args.seed,
        noise_level=args.noise,
        prefer_env_llm=args.use_env_llm,
    )

    if args.json:
        print(json.dumps(report, indent=2))
        return 0

    titles = {
        "sorting_32": "Task 1: 32-Element Split-Sort-Aggregate-Refine Sorting",
        "set_intersection_8x28": "Task 2: Multi-Subset Set-Intersection Decomposition (8 x 28)",
    }
    print(
        "Graph-of-Thoughts Orchestrator Benchmark "
        f"(trials={args.trials}, seed={args.seed}, noise={args.noise})"
    )
    print()
    sections = []
    for key, rows in report["tasks"].items():
        sections.append(_format_table(titles.get(key, key), rows))
    print("\n\n".join(sections))
    return 0


if __name__ == "__main__":
    sys.exit(main())
