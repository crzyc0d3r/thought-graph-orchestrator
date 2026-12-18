"""CLI entrypoint for executing practical Graph-of-Thoughts use cases."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Optional, Sequence

from ._common import require_float, require_int
from . import USE_CASE_REGISTRY


def build_arg_parser() -> argparse.ArgumentParser:
    slugs = [entry["slug"] for entry in USE_CASE_REGISTRY]
    parser = argparse.ArgumentParser(
        prog="use_cases",
        description="Execute practical Graph-of-Thoughts use cases offline.",
    )
    parser.add_argument(
        "--use-case",
        choices=("all", *slugs),
        default="all",
        help="Run a single use case by slug or all use cases (default: all).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed (default: 42).",
    )
    parser.add_argument(
        "--noise",
        type=float,
        default=0.35,
        help="Simulated offline generation noise level in [0.0, 1.0] (default: 0.35).",
    )
    parser.add_argument(
        "--scale",
        choices=("small", "medium", "large"),
        default="medium",
        help="Scenario scale preset (default: medium).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON output.",
    )
    return parser


def _format_summary_table(entries: list[dict[str, object]]) -> str:
    lines = [
        "Practical Graph-of-Thoughts Use Cases",
        "=" * 78,
    ]
    for item in entries:
        metrics = item["metrics"]
        assert isinstance(metrics, dict)
        lines.append(f"[{item['slug']}] {item['title']}")
        lines.append(f"  Summary : {item['summary']}")
        lines.append(
            "  Graph   : "
            f"score={metrics['score']:.4f} | "
            f"volume={metrics['thought_volume']} | "
            f"latency={metrics['thought_latency']} | "
            f"vol/lat={metrics['volume_per_latency']:.2f}x | "
            f"multi_parent={metrics['multi_parent_vertices']} | "
            f"refinements={metrics['refinement_steps']}"
        )
        if item["slug"] == "incident_rca_synthesis":
            lines.append(
                "  Domain  : "
                f"root={metrics['root_service']} | "
                f"valid={metrics['valid_remediation_plan']} | "
                f"sla={metrics['remediation_minutes']:.1f}/{metrics['sla_budget_minutes']:.1f}m | "
                f"cot_score={metrics.get('cot_score', 0.0):.4f} | "
                f"tot_score={metrics.get('tot_score', 0.0):.4f}"
            )
        elif item["slug"] == "service_placement_synthesis":
            lines.append(
                "  Domain  : "
                f"feasible={metrics['feasible']} | "
                f"cost=${metrics['total_monthly_cost_usd']:.2f}/${metrics['monthly_budget_usd']:.2f} | "
                f"egress=${metrics['egress_cost_usd']:.2f} | "
                f"max_cpu={metrics['max_cpu_utilization'] * 100.0:.1f}% | "
                f"greedy_feasible={metrics.get('greedy_feasible')}"
            )
        elif item["slug"] == "policy_spec_reconciliation":
            lines.append(
                "  Domain  : "
                f"valid={metrics['valid_policy']} | "
                f"params={metrics['resolved_param_count']} | "
                f"mandatory_cov={metrics['mandatory_coverage_rate'] * 100.0:.1f}% | "
                f"soft_sat={metrics['soft_satisfaction_rate'] * 100.0:.1f}% | "
                f"cot_valid={metrics.get('cot_valid')}"
            )
        lines.append("-" * 78)
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        seed = require_int(args.seed, "seed")
        noise = require_float(args.noise, "noise", min_value=0.0, max_value=1.0)
    except ValueError as exc:
        parser.error(str(exc))

    selected = [
        entry
        for entry in USE_CASE_REGISTRY
        if args.use_case == "all" or entry["slug"] == args.use_case
    ]
    results = [
        entry["runner"](seed=seed, noise_level=noise, scale=args.scale)
        for entry in selected
    ]

    if args.json:
        print(json.dumps({"use_cases": results}, indent=2, sort_keys=True))
    else:
        print(_format_summary_table(results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
