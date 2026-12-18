"""Offline benchmark harness for Graph-of-Thoughts practical use cases.

Measures real wall-clock execution latency (``time.perf_counter``) with fixture
setup and validation excluded symmetrically from timed loops, isolated peak
memory (``tracemalloc``), fair multi-topology baseline comparisons (``GoT`` vs
``IO`` / ``CoT`` / ``CoT+Refine`` / ``ToT`` / ``GreedyLocal``), multi-scale
workload scaling (``small`` / ``medium`` / ``large``), and deterministic
algorithmic quality metrics.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import tracemalloc
from typing import Any, Callable, Optional, Sequence

from thought_graph import (
    build_cot_topology,
    build_got_topology,
    build_io_topology,
    build_tot_topology,
)
from use_cases import (
    INCIDENT_RCA_SLUG,
    POLICY_RECONCILIATION_SLUG,
    PlacementEvaluator,
    SERVICE_PLACEMENT_SLUG,
    build_cot_refine_topology,
    build_placement_cot_refine_topology,
    build_policy_cot_refine_topology,
    build_policy_got_topology,
    build_rca_got_topology,
    default_incident_scenario,
    default_placement_scenario,
    default_policy_scenario,
    evaluate_placement,
    greedy_first_fit_placement,
    run_placement_topology,
    run_policy_topology,
    run_rca_topology,
    validate_incident_scenario,
    validate_placement_scenario,
    validate_policy_scenario,
)


def _require_int(
    value: Any,
    name: str,
    *,
    min_value: Optional[int] = None,
    max_value: Optional[int] = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}.")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}.")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {value}.")
    return value


def _require_float(
    value: Any,
    name: str,
    *,
    min_value: Optional[float] = None,
    max_value: Optional[float] = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {type(value).__name__}.")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    if min_value is not None and fval < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {fval}.")
    if max_value is not None and fval > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {fval}.")
    return fval


def _percentile(sorted_values: list[float], pct: float) -> float:
    """Compute exact linear-interpolated percentile from a non-empty sorted list."""
    if not sorted_values:
        raise ValueError("Cannot compute percentile of an empty sequence.")
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = (pct / 100.0) * (len(sorted_values) - 1)
    lo = int(pos)
    hi = min(len(sorted_values) - 1, lo + 1)
    frac = pos - lo
    return float(sorted_values[lo] + frac * (sorted_values[hi] - sorted_values[lo]))


def _measure_peak_memory_kb(fn: Callable[[], Any]) -> float:
    """Measure peak Python heap allocation delta in KB inside an isolated tracemalloc window."""
    was_tracing = tracemalloc.is_tracing()
    if was_tracing:
        cur_before, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        fn()
        _, peak_after = tracemalloc.get_traced_memory()
        delta_bytes = max(peak_after - cur_before, 1)
    else:
        tracemalloc.start()
        try:
            tracemalloc.reset_peak()
            fn()
            _, delta_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
    return round(max(delta_bytes, 1) / 1024.0, 2)


def _measure_max_peak_memory_kb(callables: Sequence[Callable[[], Any]]) -> float:
    """Return the maximum isolated peak allocation KB across representative trials."""
    return max(_measure_peak_memory_kb(fn) for fn in callables)


def _summarize_timings(durations_ms: list[float]) -> dict[str, float]:
    ordered = sorted(max(1e-6, d) for d in durations_ms)
    mean_ms = sum(ordered) / float(len(ordered))
    p50_ms = _percentile(ordered, 50.0)
    p95_ms = max(p50_ms, _percentile(ordered, 95.0))
    ops_per_sec = 1000.0 / mean_ms
    return {
        "mean_ms": round(mean_ms, 4),
        "p50_ms": round(p50_ms, 4),
        "p95_ms": round(p95_ms, 4),
        "ops_per_sec": round(ops_per_sec, 2),
    }


def _bench_incident_rca(runs: int, seed: int, noise_level: float) -> dict[str, Any]:
    scenarios = [
        validate_incident_scenario(default_incident_scenario(seed=seed + idx, scale="medium"))
        for idx in range(runs)
    ]

    run_rca_topology(
        "GoT",
        build_rca_got_topology(max_refinements=4),
        scenarios[0],
        seed=seed + 17,
        noise_level=noise_level,
    )

    durations_ms: list[float] = []
    got_outputs: list[dict[str, Any]] = []
    for idx in range(runs):
        sc = scenarios[idx]
        t0 = time.perf_counter()
        out = run_rca_topology(
            "GoT",
            build_rca_got_topology(max_refinements=4),
            sc,
            seed=seed + idx + 17,
            noise_level=noise_level,
        )
        durations_ms.append((time.perf_counter() - t0) * 1000.0)
        got_outputs.append(out)

    timing = _summarize_timings(durations_ms)
    # Measure peak memory across both index 0 and the highest-refinement trial.
    max_ref_idx = max(range(runs), key=lambda i: (got_outputs[i]["graph"]["refinement_steps"], -i))
    mem_indices = sorted({0, max_ref_idx})
    peak_kb = _measure_max_peak_memory_kb(
        [
            (
                lambda i=i: run_rca_topology(
                    "GoT",
                    build_rca_got_topology(max_refinements=4),
                    scenarios[i],
                    seed=seed + i + 17,
                    noise_level=noise_level,
                )
            )
            for i in mem_indices
        ]
    )

    baseline_comparison: dict[str, dict[str, Any]] = {
        "GoT": {
            "trials": runs,
            "valid_rate": round(
                sum(1 for o in got_outputs if o["graph"]["valid"]) / float(runs),
                4,
            ),
            "root_accuracy": round(
                sum(1 for o in got_outputs if o["matches_top_observable_root"]) / float(runs),
                4,
            ),
            "mean_score": round(
                sum(o["graph"]["score"] for o in got_outputs) / float(runs),
                4,
            ),
            "mean_volume_per_latency": round(
                sum(o["graph"]["volume_per_latency"] for o in got_outputs) / float(runs),
                4,
            ),
            "mean_refinement_steps": round(
                sum(o["graph"]["refinement_steps"] for o in got_outputs) / float(runs),
                4,
            ),
            "mean_ms": timing["mean_ms"],
            "p50_ms": timing["p50_ms"],
            "p95_ms": timing["p95_ms"],
        }
    }

    for name, factory in (
        ("IO", build_io_topology),
        ("CoT", lambda: build_cot_topology(num_steps=4)),
        ("CoT+Refine", lambda: build_cot_refine_topology(num_steps=4, max_refinements=4)),
        ("ToT", lambda: build_tot_topology(depth=3, num_branches=3, keep_best=2)),
    ):
        run_rca_topology(
            name,
            factory(),
            scenarios[0],
            seed=seed + 17,
            noise_level=noise_level,
        )
        b_times: list[float] = []
        b_valid = 0
        b_root = 0
        b_scores: list[float] = []
        b_vpl: list[float] = []
        b_refs: list[int] = []
        for idx in range(runs):
            sc = scenarios[idx]
            t0 = time.perf_counter()
            b_out = run_rca_topology(
                name,
                factory(),
                sc,
                seed=seed + idx + 17,
                noise_level=noise_level,
            )
            b_times.append((time.perf_counter() - t0) * 1000.0)
            b_valid += 1 if b_out["graph"]["valid"] else 0
            b_root += 1 if b_out["matches_top_observable_root"] else 0
            b_scores.append(b_out["graph"]["score"])
            b_vpl.append(b_out["graph"]["volume_per_latency"])
            b_refs.append(b_out["graph"]["refinement_steps"])
        b_timing = _summarize_timings(b_times)
        baseline_comparison[name] = {
            "trials": runs,
            "valid_rate": round(b_valid / float(runs), 4),
            "root_accuracy": round(b_root / float(runs), 4),
            "mean_score": round(sum(b_scores) / float(runs), 4),
            "mean_volume_per_latency": round(sum(b_vpl) / float(runs), 4),
            "mean_refinement_steps": round(sum(b_refs) / float(runs), 4),
            "mean_ms": b_timing["mean_ms"],
            "p50_ms": b_timing["p50_ms"],
            "p95_ms": b_timing["p95_ms"],
        }

    scale_runs = max(1, min(4, runs))
    scaling: list[dict[str, Any]] = []
    for scale_name in ("small", "medium", "large"):
        sc_list = [
            validate_incident_scenario(default_incident_scenario(seed=seed + i, scale=scale_name))
            for i in range(scale_runs)
        ]
        run_rca_topology(
            "GoT",
            build_rca_got_topology(max_refinements=4),
            sc_list[0],
            seed=seed + 17,
            noise_level=noise_level,
        )
        s_times: list[float] = []
        s_outs: list[dict[str, Any]] = []
        for i, sc in enumerate(sc_list):
            t0 = time.perf_counter()
            out = run_rca_topology(
                "GoT",
                build_rca_got_topology(max_refinements=4),
                sc,
                seed=seed + i + 17,
                noise_level=noise_level,
            )
            s_times.append((time.perf_counter() - t0) * 1000.0)
            s_outs.append(out)
        s_timing = _summarize_timings(s_times)
        s_max_ref_idx = max(
            range(scale_runs),
            key=lambda i: (s_outs[i]["graph"]["refinement_steps"], -i),
        )
        s_mem_indices = sorted({0, s_max_ref_idx})
        s_peak = _measure_max_peak_memory_kb(
            [
                (
                    lambda sc_i=sc_list[i], idx_i=i: run_rca_topology(
                        "GoT",
                        build_rca_got_topology(max_refinements=4),
                        sc_i,
                        seed=seed + idx_i + 17,
                        noise_level=noise_level,
                    )
                )
                for i in s_mem_indices
            ]
        )
        scaling.append(
            {
                "scale": scale_name,
                "trials": scale_runs,
                "service_count": len(sc_list[0]["services"]),
                "mean_ms": s_timing["mean_ms"],
                "p50_ms": s_timing["p50_ms"],
                "p95_ms": s_timing["p95_ms"],
                "peak_memory_kb": s_peak,
                "valid_rate": round(
                    sum(1 for o in s_outs if o["graph"]["valid"]) / float(scale_runs),
                    4,
                ),
                "mean_volume_per_latency": round(
                    sum(o["graph"]["volume_per_latency"] for o in s_outs) / float(scale_runs),
                    4,
                ),
            }
        )

    quality_metrics = {
        "got_valid_rate": baseline_comparison["GoT"]["valid_rate"],
        "got_root_accuracy": baseline_comparison["GoT"]["root_accuracy"],
        "got_mean_score": baseline_comparison["GoT"]["mean_score"],
        "got_mean_volume_per_latency": baseline_comparison["GoT"]["mean_volume_per_latency"],
        "io_root_accuracy": baseline_comparison["IO"]["root_accuracy"],
        "cot_root_accuracy": baseline_comparison["CoT"]["root_accuracy"],
        "cot_valid_rate": baseline_comparison["CoT"]["valid_rate"],
        "cot_mean_score": baseline_comparison["CoT"]["mean_score"],
        "cot_refine_root_accuracy": baseline_comparison["CoT+Refine"]["root_accuracy"],
        "cot_refine_valid_rate": baseline_comparison["CoT+Refine"]["valid_rate"],
        "cot_refine_mean_score": baseline_comparison["CoT+Refine"]["mean_score"],
        "tot_root_accuracy": baseline_comparison["ToT"]["root_accuracy"],
        "tot_valid_rate": baseline_comparison["ToT"]["valid_rate"],
        "tot_mean_score": baseline_comparison["ToT"]["mean_score"],
        "valid_gain_vs_cot": round(
            baseline_comparison["GoT"]["valid_rate"] - baseline_comparison["CoT"]["valid_rate"],
            4,
        ),
        "root_accuracy_gain_vs_cot": round(
            baseline_comparison["GoT"]["root_accuracy"] - baseline_comparison["CoT"]["root_accuracy"],
            4,
        ),
        "mean_refinement_steps": baseline_comparison["GoT"]["mean_refinement_steps"],
    }

    return {
        "slug": INCIDENT_RCA_SLUG,
        "runs": runs,
        "mean_ms": timing["mean_ms"],
        "p50_ms": timing["p50_ms"],
        "p95_ms": timing["p95_ms"],
        "ops_per_sec": timing["ops_per_sec"],
        "peak_memory_kb": peak_kb,
        "quality_metrics": quality_metrics,
        "baseline_comparison": baseline_comparison,
        "scaling": scaling,
    }


def _bench_service_placement(runs: int, seed: int, noise_level: float) -> dict[str, Any]:
    scenarios = [
        validate_placement_scenario(default_placement_scenario(seed=seed + idx, scale="medium"))
        for idx in range(runs)
    ]

    def _got_factory() -> Any:
        return build_got_topology(
            num_splits=4,
            branch_candidates=4,
            merge_candidates=3,
            max_refinements=4,
            include_refine=True,
        )

    run_placement_topology(
        "GoT",
        _got_factory(),
        scenarios[0],
        seed=seed + 29,
        noise_level=noise_level,
    )

    durations_ms: list[float] = []
    got_outputs: list[dict[str, Any]] = []
    for idx in range(runs):
        sc = scenarios[idx]
        t0 = time.perf_counter()
        out = run_placement_topology(
            "GoT",
            _got_factory(),
            sc,
            seed=seed + idx + 29,
            noise_level=noise_level,
        )
        durations_ms.append((time.perf_counter() - t0) * 1000.0)
        got_outputs.append(out)

    timing = _summarize_timings(durations_ms)
    max_ref_idx = max(range(runs), key=lambda i: (got_outputs[i]["graph"]["refinement_steps"], -i))
    mem_indices = sorted({0, max_ref_idx})
    peak_kb = _measure_max_peak_memory_kb(
        [
            (
                lambda i=i: run_placement_topology(
                    "GoT",
                    _got_factory(),
                    scenarios[i],
                    seed=seed + i + 29,
                    noise_level=noise_level,
                )
            )
            for i in mem_indices
        ]
    )

    baseline_comparison: dict[str, dict[str, Any]] = {
        "GoT": {
            "trials": runs,
            "feasible_rate": round(
                sum(1 for o in got_outputs if o["evaluation"]["feasible"]) / float(runs),
                4,
            ),
            "mean_score": round(
                sum(o["graph"]["score"] for o in got_outputs) / float(runs),
                4,
            ),
            "mean_cost_usd": round(
                sum(o["evaluation"]["total_monthly_cost_usd"] for o in got_outputs) / float(runs),
                2,
            ),
            "mean_volume_per_latency": round(
                sum(o["graph"]["volume_per_latency"] for o in got_outputs) / float(runs),
                4,
            ),
            "mean_refinement_steps": round(
                sum(o["graph"]["refinement_steps"] for o in got_outputs) / float(runs),
                4,
            ),
            "mean_ms": timing["mean_ms"],
            "p50_ms": timing["p50_ms"],
            "p95_ms": timing["p95_ms"],
        }
    }

    evaluate_placement(scenarios[0], greedy_first_fit_placement(scenarios[0]))
    g_times: list[float] = []
    g_feas = 0
    g_costs: list[float] = []
    g_scores: list[float] = []
    for idx in range(runs):
        sc = scenarios[idx]
        t0 = time.perf_counter()
        g_assign = greedy_first_fit_placement(sc)
        g_eval = evaluate_placement(sc, g_assign)
        g_times.append((time.perf_counter() - t0) * 1000.0)
        g_feas += 1 if g_eval["feasible"] else 0
        g_costs.append(g_eval["total_monthly_cost_usd"])
        g_scores.append(PlacementEvaluator.score_from_evaluation(sc, g_eval))
    g_timing = _summarize_timings(g_times)
    baseline_comparison["GreedyLocal"] = {
        "trials": runs,
        "feasible_rate": round(g_feas / float(runs), 4),
        "mean_score": round(sum(g_scores) / float(runs), 4),
        "mean_cost_usd": round(sum(g_costs) / float(runs), 2),
        "mean_volume_per_latency": 0.0,
        "mean_refinement_steps": 0.0,
        "mean_ms": g_timing["mean_ms"],
        "p50_ms": g_timing["p50_ms"],
        "p95_ms": g_timing["p95_ms"],
    }

    for name, factory in (
        ("IO", build_io_topology),
        ("CoT", lambda: build_cot_topology(num_steps=4)),
        ("CoT+Refine", lambda: build_placement_cot_refine_topology(num_steps=4, max_refinements=4)),
        ("ToT", lambda: build_tot_topology(depth=4, num_branches=4, keep_best=2)),
    ):
        run_placement_topology(
            name,
            factory(),
            scenarios[0],
            seed=seed + 29,
            noise_level=noise_level,
        )
        b_times: list[float] = []
        b_feas = 0
        b_scores: list[float] = []
        b_costs: list[float] = []
        b_vpl: list[float] = []
        b_refs: list[int] = []
        for idx in range(runs):
            sc = scenarios[idx]
            t0 = time.perf_counter()
            b_out = run_placement_topology(
                name,
                factory(),
                sc,
                seed=seed + idx + 29,
                noise_level=noise_level,
            )
            b_times.append((time.perf_counter() - t0) * 1000.0)
            b_feas += 1 if b_out["evaluation"]["feasible"] else 0
            b_scores.append(b_out["graph"]["score"])
            b_costs.append(b_out["evaluation"]["total_monthly_cost_usd"])
            b_vpl.append(b_out["graph"]["volume_per_latency"])
            b_refs.append(b_out["graph"]["refinement_steps"])
        b_timing = _summarize_timings(b_times)
        baseline_comparison[name] = {
            "trials": runs,
            "feasible_rate": round(b_feas / float(runs), 4),
            "mean_score": round(sum(b_scores) / float(runs), 4),
            "mean_cost_usd": round(sum(b_costs) / float(runs), 2),
            "mean_volume_per_latency": round(sum(b_vpl) / float(runs), 4),
            "mean_refinement_steps": round(sum(b_refs) / float(runs), 4),
            "mean_ms": b_timing["mean_ms"],
            "p50_ms": b_timing["p50_ms"],
            "p95_ms": b_timing["p95_ms"],
        }

    scale_runs = max(1, min(4, runs))
    scaling: list[dict[str, Any]] = []
    for scale_name in ("small", "medium", "large"):
        sc_list = [
            validate_placement_scenario(default_placement_scenario(seed=seed + i, scale=scale_name))
            for i in range(scale_runs)
        ]
        run_placement_topology(
            "GoT",
            _got_factory(),
            sc_list[0],
            seed=seed + 29,
            noise_level=noise_level,
        )
        s_times: list[float] = []
        s_outs: list[dict[str, Any]] = []
        for i, sc in enumerate(sc_list):
            t0 = time.perf_counter()
            out = run_placement_topology(
                "GoT",
                _got_factory(),
                sc,
                seed=seed + i + 29,
                noise_level=noise_level,
            )
            s_times.append((time.perf_counter() - t0) * 1000.0)
            s_outs.append(out)
        s_timing = _summarize_timings(s_times)
        s_max_ref_idx = max(
            range(scale_runs),
            key=lambda i: (s_outs[i]["graph"]["refinement_steps"], -i),
        )
        s_mem_indices = sorted({0, s_max_ref_idx})
        s_peak = _measure_max_peak_memory_kb(
            [
                (
                    lambda sc_i=sc_list[i], idx_i=i: run_placement_topology(
                        "GoT",
                        _got_factory(),
                        sc_i,
                        seed=seed + idx_i + 29,
                        noise_level=noise_level,
                    )
                )
                for i in s_mem_indices
            ]
        )
        scaling.append(
            {
                "scale": scale_name,
                "trials": scale_runs,
                "service_count": len(sc_list[0]["services"]),
                "mean_ms": s_timing["mean_ms"],
                "p50_ms": s_timing["p50_ms"],
                "p95_ms": s_timing["p95_ms"],
                "peak_memory_kb": s_peak,
                "feasible_rate": round(
                    sum(1 for o in s_outs if o["evaluation"]["feasible"]) / float(scale_runs),
                    4,
                ),
                "mean_cost_usd": round(
                    sum(o["evaluation"]["total_monthly_cost_usd"] for o in s_outs) / float(scale_runs),
                    2,
                ),
                "mean_volume_per_latency": round(
                    sum(o["graph"]["volume_per_latency"] for o in s_outs) / float(scale_runs),
                    4,
                ),
            }
        )

    quality_metrics = {
        "got_feasible_rate": baseline_comparison["GoT"]["feasible_rate"],
        "got_mean_score": baseline_comparison["GoT"]["mean_score"],
        "got_mean_cost_usd": baseline_comparison["GoT"]["mean_cost_usd"],
        "got_mean_volume_per_latency": baseline_comparison["GoT"]["mean_volume_per_latency"],
        "greedy_feasible_rate": baseline_comparison["GreedyLocal"]["feasible_rate"],
        "greedy_mean_cost_usd": baseline_comparison["GreedyLocal"]["mean_cost_usd"],
        "cot_feasible_rate": baseline_comparison["CoT"]["feasible_rate"],
        "cot_mean_score": baseline_comparison["CoT"]["mean_score"],
        "cot_refine_feasible_rate": baseline_comparison["CoT+Refine"]["feasible_rate"],
        "cot_refine_mean_cost_usd": baseline_comparison["CoT+Refine"]["mean_cost_usd"],
        "tot_feasible_rate": baseline_comparison["ToT"]["feasible_rate"],
        "tot_mean_score": baseline_comparison["ToT"]["mean_score"],
        "mean_savings_vs_greedy_usd": round(
            baseline_comparison["GreedyLocal"]["mean_cost_usd"]
            - baseline_comparison["GoT"]["mean_cost_usd"],
            2,
        ),
        "mean_savings_vs_cot_refine_usd": round(
            baseline_comparison["CoT+Refine"]["mean_cost_usd"]
            - baseline_comparison["GoT"]["mean_cost_usd"],
            2,
        ),
        "mean_refinement_steps": baseline_comparison["GoT"]["mean_refinement_steps"],
    }

    return {
        "slug": SERVICE_PLACEMENT_SLUG,
        "runs": runs,
        "mean_ms": timing["mean_ms"],
        "p50_ms": timing["p50_ms"],
        "p95_ms": timing["p95_ms"],
        "ops_per_sec": timing["ops_per_sec"],
        "peak_memory_kb": peak_kb,
        "quality_metrics": quality_metrics,
        "baseline_comparison": baseline_comparison,
        "scaling": scaling,
    }


def _bench_policy_reconciliation(runs: int, seed: int, noise_level: float) -> dict[str, Any]:
    scenarios = [
        validate_policy_scenario(
            default_policy_scenario(
                seed=seed + idx,
                scale="medium",
                include_hard_conflict=(idx % 2 == 1),
            )
        )
        for idx in range(runs)
    ]

    num_teams = len(scenarios[0]["team_policies"])
    run_policy_topology(
        "GoT",
        build_policy_got_topology(num_teams=num_teams, max_refinements=4),
        scenarios[0],
        seed=seed + 41,
        noise_level=noise_level,
    )

    durations_ms: list[float] = []
    got_outputs: list[dict[str, Any]] = []
    for idx in range(runs):
        sc = scenarios[idx]
        t0 = time.perf_counter()
        out = run_policy_topology(
            "GoT",
            build_policy_got_topology(num_teams=len(sc["team_policies"]), max_refinements=4),
            sc,
            seed=seed + idx + 41,
            noise_level=noise_level,
        )
        durations_ms.append((time.perf_counter() - t0) * 1000.0)
        got_outputs.append(out)

    timing = _summarize_timings(durations_ms)
    # Capture worst-case peak memory across conflict-free, hard-conflict, and highest-refinement trials.
    max_ref_idx = max(range(runs), key=lambda i: (got_outputs[i]["graph"]["refinement_steps"], -i))
    mem_indices = sorted({0, min(1, runs - 1), max_ref_idx})
    peak_kb = _measure_max_peak_memory_kb(
        [
            (
                lambda i=i: run_policy_topology(
                    "GoT",
                    build_policy_got_topology(
                        num_teams=len(scenarios[i]["team_policies"]),
                        max_refinements=4,
                    ),
                    scenarios[i],
                    seed=seed + i + 41,
                    noise_level=noise_level,
                )
            )
            for i in mem_indices
        ]
    )

    expected_conflicts_total = sum(
        o["evaluation"]["hard_conflicts_expected"] for o in got_outputs
    )
    detected_conflicts_total = sum(
        o["evaluation"]["hard_conflicts_detected"] for o in got_outputs
    )

    baseline_comparison: dict[str, dict[str, Any]] = {
        "GoT": {
            "trials": runs,
            "valid_rate": round(
                sum(1 for o in got_outputs if o["evaluation"]["valid"]) / float(runs),
                4,
            ),
            "mean_score": round(
                sum(o["graph"]["score"] for o in got_outputs) / float(runs),
                4,
            ),
            "mean_mandatory_coverage": round(
                sum(o["evaluation"]["mandatory_coverage_rate"] for o in got_outputs) / float(runs),
                4,
            ),
            "conflict_recall": (
                round(detected_conflicts_total / float(expected_conflicts_total), 4)
                if expected_conflicts_total > 0
                else 1.0
            ),
            "mean_volume_per_latency": round(
                sum(o["graph"]["volume_per_latency"] for o in got_outputs) / float(runs),
                4,
            ),
            "mean_refinement_steps": round(
                sum(o["graph"]["refinement_steps"] for o in got_outputs) / float(runs),
                4,
            ),
            "mean_ms": timing["mean_ms"],
            "p50_ms": timing["p50_ms"],
            "p95_ms": timing["p95_ms"],
        }
    }

    for name, factory in (
        ("IO", build_io_topology),
        ("CoT", lambda: build_cot_topology(num_steps=4)),
        ("CoT+Refine", lambda: build_policy_cot_refine_topology(num_steps=4, max_refinements=4)),
        ("ToT", lambda: build_tot_topology(depth=3, num_branches=3, keep_best=2)),
    ):
        run_policy_topology(
            name,
            factory(),
            scenarios[0],
            seed=seed + 41,
            noise_level=noise_level,
        )
        b_times: list[float] = []
        b_valid = 0
        b_scores: list[float] = []
        b_cov: list[float] = []
        b_vpl: list[float] = []
        b_refs: list[int] = []
        b_conf_det = 0
        for idx in range(runs):
            sc = scenarios[idx]
            t0 = time.perf_counter()
            b_out = run_policy_topology(
                name,
                factory(),
                sc,
                seed=seed + idx + 41,
                noise_level=noise_level,
            )
            b_times.append((time.perf_counter() - t0) * 1000.0)
            b_valid += 1 if b_out["evaluation"]["valid"] else 0
            b_scores.append(b_out["graph"]["score"])
            b_cov.append(b_out["evaluation"]["mandatory_coverage_rate"])
            b_vpl.append(b_out["graph"]["volume_per_latency"])
            b_refs.append(b_out["graph"]["refinement_steps"])
            b_conf_det += b_out["evaluation"]["hard_conflicts_detected"]
        b_timing = _summarize_timings(b_times)
        baseline_comparison[name] = {
            "trials": runs,
            "valid_rate": round(b_valid / float(runs), 4),
            "mean_score": round(sum(b_scores) / float(runs), 4),
            "mean_mandatory_coverage": round(sum(b_cov) / float(runs), 4),
            "conflict_recall": (
                round(b_conf_det / float(expected_conflicts_total), 4)
                if expected_conflicts_total > 0
                else 1.0
            ),
            "mean_volume_per_latency": round(sum(b_vpl) / float(runs), 4),
            "mean_refinement_steps": round(sum(b_refs) / float(runs), 4),
            "mean_ms": b_timing["mean_ms"],
            "p50_ms": b_timing["p50_ms"],
            "p95_ms": b_timing["p95_ms"],
        }

    scale_runs = max(1, min(4, runs))
    scaling: list[dict[str, Any]] = []
    for scale_name in ("small", "medium", "large"):
        sc_list = [
            validate_policy_scenario(
                default_policy_scenario(
                    seed=seed + i,
                    scale=scale_name,
                    include_hard_conflict=(i % 2 == 1),
                )
            )
            for i in range(scale_runs)
        ]
        n_t = len(sc_list[0]["team_policies"])
        run_policy_topology(
            "GoT",
            build_policy_got_topology(num_teams=n_t, max_refinements=4),
            sc_list[0],
            seed=seed + 41,
            noise_level=noise_level,
        )
        s_times: list[float] = []
        s_outs: list[dict[str, Any]] = []
        for i, sc in enumerate(sc_list):
            t0 = time.perf_counter()
            out = run_policy_topology(
                "GoT",
                build_policy_got_topology(num_teams=len(sc["team_policies"]), max_refinements=4),
                sc,
                seed=seed + i + 41,
                noise_level=noise_level,
            )
            s_times.append((time.perf_counter() - t0) * 1000.0)
            s_outs.append(out)
        s_timing = _summarize_timings(s_times)
        s_max_ref_idx = max(
            range(scale_runs),
            key=lambda i: (s_outs[i]["graph"]["refinement_steps"], -i),
        )
        s_mem_indices = sorted({0, min(1, scale_runs - 1), s_max_ref_idx})
        s_peak = _measure_max_peak_memory_kb(
            [
                (
                    lambda sc_i=sc_list[i], idx_i=i, nt=n_t: run_policy_topology(
                        "GoT",
                        build_policy_got_topology(num_teams=nt, max_refinements=4),
                        sc_i,
                        seed=seed + idx_i + 41,
                        noise_level=noise_level,
                    )
                )
                for i in s_mem_indices
            ]
        )
        scaling.append(
            {
                "scale": scale_name,
                "trials": scale_runs,
                "team_count": n_t,
                "mean_ms": s_timing["mean_ms"],
                "p50_ms": s_timing["p50_ms"],
                "p95_ms": s_timing["p95_ms"],
                "peak_memory_kb": s_peak,
                "valid_rate": round(
                    sum(1 for o in s_outs if o["evaluation"]["valid"]) / float(scale_runs),
                    4,
                ),
                "mean_volume_per_latency": round(
                    sum(o["graph"]["volume_per_latency"] for o in s_outs) / float(scale_runs),
                    4,
                ),
            }
        )

    quality_metrics = {
        "got_valid_rate": baseline_comparison["GoT"]["valid_rate"],
        "got_mean_score": baseline_comparison["GoT"]["mean_score"],
        "got_mandatory_coverage": baseline_comparison["GoT"]["mean_mandatory_coverage"],
        "got_conflict_recall": baseline_comparison["GoT"]["conflict_recall"],
        "hard_conflicts_expected_total": expected_conflicts_total,
        "hard_conflicts_detected_total": detected_conflicts_total,
        "got_mean_volume_per_latency": baseline_comparison["GoT"]["mean_volume_per_latency"],
        "cot_valid_rate": baseline_comparison["CoT"]["valid_rate"],
        "cot_mean_score": baseline_comparison["CoT"]["mean_score"],
        "cot_refine_valid_rate": baseline_comparison["CoT+Refine"]["valid_rate"],
        "cot_refine_mean_score": baseline_comparison["CoT+Refine"]["mean_score"],
        "tot_valid_rate": baseline_comparison["ToT"]["valid_rate"],
        "tot_mean_score": baseline_comparison["ToT"]["mean_score"],
        "valid_gain_vs_cot": round(
            baseline_comparison["GoT"]["valid_rate"] - baseline_comparison["CoT"]["valid_rate"],
            4,
        ),
        "valid_gain_vs_tot": round(
            baseline_comparison["GoT"]["valid_rate"] - baseline_comparison["ToT"]["valid_rate"],
            4,
        ),
        "mean_refinement_steps": baseline_comparison["GoT"]["mean_refinement_steps"],
    }

    return {
        "slug": POLICY_RECONCILIATION_SLUG,
        "runs": runs,
        "mean_ms": timing["mean_ms"],
        "p50_ms": timing["p50_ms"],
        "p95_ms": timing["p95_ms"],
        "ops_per_sec": timing["ops_per_sec"],
        "peak_memory_kb": peak_kb,
        "quality_metrics": quality_metrics,
        "baseline_comparison": baseline_comparison,
        "scaling": scaling,
    }


BENCHMARK_RUNNERS: tuple[tuple[str, Callable[[int, int, float], dict[str, Any]]], ...] = (
    (INCIDENT_RCA_SLUG, _bench_incident_rca),
    (SERVICE_PLACEMENT_SLUG, _bench_service_placement),
    (POLICY_RECONCILIATION_SLUG, _bench_policy_reconciliation),
)


def run_all_benchmarks(
    *,
    runs: int = 10,
    seed: int = 42,
    noise_level: float = 0.35,
    use_case: str = "all",
) -> dict[str, Any]:
    """Run all (or one selected) practical use-case benchmarks deterministically offline."""
    n_runs = _require_int(runs, "runs", min_value=1, max_value=200)
    s_val = _require_int(seed, "seed")
    noise = _require_float(noise_level, "noise_level", min_value=0.0, max_value=1.0)
    valid_slugs = {slug for slug, _ in BENCHMARK_RUNNERS}
    if use_case != "all" and use_case not in valid_slugs:
        raise ValueError(f"Unknown use_case '{use_case}'. Choose 'all' or one of {sorted(valid_slugs)}.")

    results = [
        runner(n_runs, s_val, noise)
        for slug, runner in BENCHMARK_RUNNERS
        if use_case == "all" or slug == use_case
    ]
    return {
        "config": {
            "runs": n_runs,
            "seed": s_val,
            "noise_level": noise,
        },
        "benchmarks": results,
    }


def _format_table(report: dict[str, Any]) -> str:
    cfg = report["config"]
    lines = [
        f"Graph-of-Thoughts Use-Case Benchmarks (runs={cfg['runs']}, seed={cfg['seed']}, noise={cfg['noise_level']})",
        "=" * 106,
        (
            f"{'Use Case':<30} | {'Mean(ms)':>8} | {'p50(ms)':>8} | {'p95(ms)':>8} | "
            f"{'Ops/s':>7} | {'Peak(KB)':>8} | {'GoT/CoT/ToT Valid':>17}"
        ),
        "-" * 106,
    ]
    for entry in report["benchmarks"]:
        qm = entry["quality_metrics"]
        got_v = qm.get("got_valid_rate", qm.get("got_feasible_rate", 0.0)) * 100.0
        cot_v = qm.get("cot_valid_rate", qm.get("cot_feasible_rate", 0.0)) * 100.0
        tot_v = qm.get("tot_valid_rate", qm.get("tot_feasible_rate", 0.0)) * 100.0
        valid_str = f"{got_v:>4.0f}%/{cot_v:>4.0f}%/{tot_v:>4.0f}%"
        lines.append(
            f"{entry['slug']:<30} | "
            f"{entry['mean_ms']:>8.2f} | "
            f"{entry['p50_ms']:>8.2f} | "
            f"{entry['p95_ms']:>8.2f} | "
            f"{entry['ops_per_sec']:>7.1f} | "
            f"{entry['peak_memory_kb']:>8.1f} | "
            f"{valid_str:>17}"
        )
    lines.append("=" * 106)
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    slugs = [slug for slug, _ in BENCHMARK_RUNNERS]
    parser = argparse.ArgumentParser(
        prog="benchmarks.bench_use_cases",
        description="Run offline latency, memory, scaling, and quality benchmarks for use cases.",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=10,
        help="Timed iterations per use case and baseline (default: 10).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic base random seed (default: 42).",
    )
    parser.add_argument(
        "--noise",
        type=float,
        default=0.35,
        help="Simulated offline generation noise level in [0.0, 1.0] (default: 0.35).",
    )
    parser.add_argument(
        "--use-case",
        choices=("all", *slugs),
        default="all",
        help="Benchmark one use case or all use cases (default: all).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit benchmark report as JSON.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        report = run_all_benchmarks(
            runs=args.runs,
            seed=args.seed,
            noise_level=args.noise,
            use_case=args.use_case,
        )
    except ValueError as exc:
        parser.error(str(exc))

    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(_format_table(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
