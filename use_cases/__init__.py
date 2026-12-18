"""Practical Graph-of-Thoughts use cases built on thought_graph."""

from __future__ import annotations

from typing import Any

from .incident_rca_synthesis import (
    SLUG as INCIDENT_RCA_SLUG,
    SUMMARY as INCIDENT_RCA_SUMMARY,
    TITLE as INCIDENT_RCA_TITLE,
    build_cot_refine_topology,
    build_rca_got_topology,
    default_incident_scenario,
    run_incident_rca_synthesis,
    run_rca_topology,
    select_best_observable_root,
    validate_incident_scenario,
)
from .policy_spec_reconciliation import (
    SLUG as POLICY_RECONCILIATION_SLUG,
    SUMMARY as POLICY_RECONCILIATION_SUMMARY,
    TITLE as POLICY_RECONCILIATION_TITLE,
    build_policy_cot_refine_topology,
    build_policy_got_topology,
    compute_exact_policy_reconciliation,
    default_policy_scenario,
    evaluate_policy_candidate,
    merge_policy_sub_specs,
    run_policy_spec_reconciliation,
    run_policy_topology,
    validate_policy_scenario,
)
from .service_placement_synthesis import (
    SLUG as SERVICE_PLACEMENT_SLUG,
    SUMMARY as SERVICE_PLACEMENT_SUMMARY,
    TITLE as SERVICE_PLACEMENT_TITLE,
    PlacementEvaluator,
    build_placement_cot_refine_topology,
    default_placement_scenario,
    evaluate_placement,
    greedy_first_fit_placement,
    run_placement_topology,
    run_service_placement_synthesis,
    validate_placement_scenario,
)

USE_CASE_REGISTRY: tuple[dict[str, Any], ...] = (
    {
        "slug": INCIDENT_RCA_SLUG,
        "title": INCIDENT_RCA_TITLE,
        "summary": INCIDENT_RCA_SUMMARY,
        "module": f"use_cases/{INCIDENT_RCA_SLUG}.py",
        "runner": run_incident_rca_synthesis,
    },
    {
        "slug": SERVICE_PLACEMENT_SLUG,
        "title": SERVICE_PLACEMENT_TITLE,
        "summary": SERVICE_PLACEMENT_SUMMARY,
        "module": f"use_cases/{SERVICE_PLACEMENT_SLUG}.py",
        "runner": run_service_placement_synthesis,
    },
    {
        "slug": POLICY_RECONCILIATION_SLUG,
        "title": POLICY_RECONCILIATION_TITLE,
        "summary": POLICY_RECONCILIATION_SUMMARY,
        "module": f"use_cases/{POLICY_RECONCILIATION_SLUG}.py",
        "runner": run_policy_spec_reconciliation,
    },
)


def run_all_use_cases(
    *,
    seed: int = 42,
    noise_level: float = 0.35,
    scale: str = "medium",
) -> list[dict[str, Any]]:
    """Execute all registered practical use cases deterministically offline."""
    return [
        entry["runner"](seed=seed, noise_level=noise_level, scale=scale)
        for entry in USE_CASE_REGISTRY
    ]


__all__ = [
    "INCIDENT_RCA_SLUG",
    "POLICY_RECONCILIATION_SLUG",
    "PlacementEvaluator",
    "SERVICE_PLACEMENT_SLUG",
    "USE_CASE_REGISTRY",
    "build_cot_refine_topology",
    "build_placement_cot_refine_topology",
    "build_policy_cot_refine_topology",
    "build_policy_got_topology",
    "build_rca_got_topology",
    "compute_exact_policy_reconciliation",
    "default_incident_scenario",
    "default_placement_scenario",
    "default_policy_scenario",
    "evaluate_placement",
    "evaluate_policy_candidate",
    "greedy_first_fit_placement",
    "merge_policy_sub_specs",
    "run_all_use_cases",
    "run_incident_rca_synthesis",
    "run_placement_topology",
    "run_policy_spec_reconciliation",
    "run_policy_topology",
    "run_rca_topology",
    "run_service_placement_synthesis",
    "select_best_observable_root",
    "validate_incident_scenario",
    "validate_placement_scenario",
    "validate_policy_scenario",
]
