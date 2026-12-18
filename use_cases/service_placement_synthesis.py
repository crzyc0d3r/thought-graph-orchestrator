"""Use Case 2: Hierarchical Multi-Region Cloud Service Placement Synthesis.

Demonstrates topology-domain decoupling by plugging custom cloud-placement
Prompter, Parser, Evaluator, and offline reasoning backend adapters directly
into ``build_got_topology`` (and fair ``IO``/``CoT``/``ToT`` baselines) via
``Controller``. Partitions a microservice fleet into connected call-graph cells,
merges sub-fleet placements through a 2-level binary ``Aggregate`` tree, and
resolves global regional CPU/RAM contention, data residency, cross-region
egress/latency, and monthly cost budget violations through ``Validate`` +
``Refine`` with coupled-cell rebalancing.
"""

from __future__ import annotations

import json
from typing import Any, Optional

from thought_graph import (
    Controller,
    Generate,
    GraphOfOperations,
    KeepBestN,
    Refine,
    Score,
    Validate,
    build_cot_topology,
    build_got_topology,
    build_io_topology,
    build_tot_topology,
)

from ._common import (
    deep_copy_json,
    deterministic_rng,
    encode_payload,
    extract_payload,
    require_float,
    require_int,
    require_mapping,
    require_non_empty_str,
    require_sequence,
    summarize_execution,
)

SLUG = "service_placement_synthesis"
TITLE = "Hierarchical Multi-Region Cloud Service Placement Synthesis"
SUMMARY = (
    "Places multi-tier cloud microservices across regions using 4-way GoT call-graph "
    "workload partitioning, 2-level binary Aggregate synthesis, and Validate-Refine "
    "rebalancing to satisfy CPU/RAM headroom, residency, latency, and cost budgets."
)


def validate_placement_scenario(scenario: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize a cloud service placement scenario."""
    raw = require_mapping(scenario, "scenario")
    scenario_id = require_non_empty_str(raw.get("scenario_id"), "scenario_id")
    monthly_budget = require_float(
        raw.get("monthly_budget_usd"),
        "monthly_budget_usd",
        strictly_positive=True,
    )
    egress_rate = require_float(
        raw.get("egress_cost_per_gb_usd"),
        "egress_cost_per_gb_usd",
        min_value=0.0,
    )
    max_cpu_util = require_float(
        raw.get("max_cpu_utilization", 0.85),
        "max_cpu_utilization",
        min_value=0.0,
        max_value=1.0,
        strictly_positive=True,
    )

    raw_regions = require_sequence(raw.get("regions"), "regions", min_len=1)
    regions: list[dict[str, Any]] = []
    seen_regions: set[str] = set()
    raw_latencies: dict[str, dict[str, Any]] = {}

    for idx, entry in enumerate(raw_regions):
        reg = require_mapping(entry, f"regions[{idx}]")
        rid = require_non_empty_str(reg.get("id"), f"regions[{idx}].id")
        if rid in seen_regions:
            raise ValueError(f"Duplicate region id '{rid}'.")
        seen_regions.add(rid)
        jurisdiction = require_non_empty_str(
            reg.get("jurisdiction"),
            f"regions[{idx}].jurisdiction",
        )
        cpu_cap = require_float(
            reg.get("cpu_capacity"),
            f"regions[{idx}].cpu_capacity",
            strictly_positive=True,
        )
        mem_cap = require_float(
            reg.get("mem_gb_capacity"),
            f"regions[{idx}].mem_gb_capacity",
            strictly_positive=True,
        )
        cpu_cost = require_float(
            reg.get("cost_per_cpu_usd"),
            f"regions[{idx}].cost_per_cpu_usd",
            strictly_positive=True,
        )
        mem_cost = require_float(
            reg.get("cost_per_mem_gb_usd"),
            f"regions[{idx}].cost_per_mem_gb_usd",
            strictly_positive=True,
        )
        lat_map = require_mapping(reg.get("latencies_ms"), f"regions[{idx}].latencies_ms")
        raw_latencies[rid] = lat_map
        regions.append(
            {
                "id": rid,
                "jurisdiction": jurisdiction,
                "cpu_capacity": cpu_cap,
                "mem_gb_capacity": mem_cap,
                "cost_per_cpu_usd": cpu_cost,
                "cost_per_mem_gb_usd": mem_cost,
                "latencies_ms": {},
            }
        )

    for reg in regions:
        rid = reg["id"]
        lat_map = raw_latencies[rid]
        clean_lat: dict[str, float] = {}
        for target_rid in sorted(seen_regions):
            if target_rid not in lat_map:
                raise ValueError(
                    f"Region '{rid}' latencies_ms missing target region '{target_rid}'."
                )
            val = require_float(
                lat_map[target_rid],
                f"regions[{rid}].latencies_ms[{target_rid}]",
                min_value=0.0,
            )
            if target_rid == rid and val > 1e-9:
                raise ValueError(
                    f"Region '{rid}' self latency must be 0.0, got {val}."
                )
            clean_lat[target_rid] = val
        reg["latencies_ms"] = clean_lat

    raw_services = require_sequence(raw.get("services"), "services", min_len=1)
    services: list[dict[str, Any]] = []
    seen_services: set[str] = set()
    staged_calls: list[tuple[str, list[Any]]] = []

    for idx, entry in enumerate(raw_services):
        svc = require_mapping(entry, f"services[{idx}]")
        sid = require_non_empty_str(svc.get("id"), f"services[{idx}].id")
        if sid in seen_services:
            raise ValueError(f"Duplicate service id '{sid}'.")
        seen_services.add(sid)

        tier = require_non_empty_str(svc.get("tier"), f"services[{idx}].tier")
        cpu_req = require_float(
            svc.get("cpu_req"),
            f"services[{idx}].cpu_req",
            strictly_positive=True,
        )
        mem_req = require_float(
            svc.get("mem_gb_req"),
            f"services[{idx}].mem_gb_req",
            strictly_positive=True,
        )
        jur_raw = require_sequence(
            svc.get("allowed_jurisdictions"),
            f"services[{idx}].allowed_jurisdictions",
            min_len=1,
        )
        jur_clean = list(
            dict.fromkeys(
                require_non_empty_str(j, f"services[{idx}].allowed_jurisdictions[{j_i}]")
                for j_i, j in enumerate(jur_raw)
            )
        )
        calls_raw = require_sequence(
            svc.get("calls", []),
            f"services[{idx}].calls",
            min_len=0,
        )
        staged_calls.append((sid, calls_raw))
        services.append(
            {
                "id": sid,
                "tier": tier,
                "cpu_req": cpu_req,
                "mem_gb_req": mem_req,
                "allowed_jurisdictions": jur_clean,
                "calls": [],
            }
        )

    svc_by_id = {s["id"]: s for s in services}
    for sid, calls_raw in staged_calls:
        clean_calls: list[dict[str, Any]] = []
        seen_targets: set[str] = set()
        for c_idx, call_entry in enumerate(calls_raw):
            c_map = require_mapping(call_entry, f"services[{sid}].calls[{c_idx}]")
            target = require_non_empty_str(
                c_map.get("target"),
                f"services[{sid}].calls[{c_idx}].target",
            )
            if target == sid:
                raise ValueError(f"Service '{sid}' cannot declare a self-call.")
            if target not in seen_services:
                raise ValueError(
                    f"Service '{sid}' calls unknown target service '{target}'."
                )
            if target in seen_targets:
                raise ValueError(
                    f"Service '{sid}' declares duplicate call to target '{target}'."
                )
            seen_targets.add(target)
            egress_gb = require_float(
                c_map.get("egress_gb_month"),
                f"services[{sid}].calls[{c_idx}].egress_gb_month",
                min_value=0.0,
            )
            max_lat = require_float(
                c_map.get("max_latency_ms"),
                f"services[{sid}].calls[{c_idx}].max_latency_ms",
                strictly_positive=True,
            )
            clean_calls.append(
                {
                    "target": target,
                    "egress_gb_month": egress_gb,
                    "max_latency_ms": max_lat,
                }
            )
        svc_by_id[sid]["calls"] = clean_calls

    return {
        "scenario_id": scenario_id,
        "regions": regions,
        "services": services,
        "monthly_budget_usd": monthly_budget,
        "egress_cost_per_gb_usd": egress_rate,
        "max_cpu_utilization": max_cpu_util,
    }


def evaluate_placement(
    scenario: dict[str, Any],
    assignment: dict[str, str],
    active_service_ids: Optional[list[str]] = None,
) -> dict[str, Any]:
    """Independently compute exact cost, utilization, and hard-constraint violations."""
    regions_by_id = {r["id"]: r for r in scenario["regions"]}
    services_by_id = {s["id"]: s for s in scenario["services"]}
    active_ids = (
        list(active_service_ids)
        if active_service_ids is not None
        else [s["id"] for s in scenario["services"]]
    )
    active_set = set(active_ids)

    missing_services: list[str] = []
    unknown_services: list[str] = []
    unknown_regions: list[str] = []
    residency_violations: list[str] = []
    cpu_used: dict[str, float] = {rid: 0.0 for rid in regions_by_id}
    mem_used: dict[str, float] = {rid: 0.0 for rid in regions_by_id}
    compute_cost = 0.0
    safe_assignment: dict[str, Any] = assignment if isinstance(assignment, dict) else {}

    for raw_k in safe_assignment:
        if not isinstance(raw_k, str) or raw_k not in services_by_id:
            unknown_services.append(str(raw_k))
    unknown_services.sort()

    for sid in active_ids:
        rid = safe_assignment.get(sid)
        if not isinstance(rid, str) or not rid:
            missing_services.append(sid)
            continue
        if rid not in regions_by_id:
            unknown_regions.append(f"{sid}->{rid}")
            continue
        svc = services_by_id[sid]
        reg = regions_by_id[rid]
        if reg["jurisdiction"] not in svc["allowed_jurisdictions"]:
            residency_violations.append(f"{sid}@{rid}({reg['jurisdiction']})")
        cpu_used[rid] += svc["cpu_req"]
        mem_used[rid] += svc["mem_gb_req"]
        compute_cost += (
            svc["cpu_req"] * reg["cost_per_cpu_usd"]
            + svc["mem_gb_req"] * reg["cost_per_mem_gb_usd"]
        )

    egress_cost = 0.0
    latency_violations: list[str] = []
    max_observed_latency = 0.0
    for sid in active_ids:
        src_rid = safe_assignment.get(sid)
        if not isinstance(src_rid, str) or src_rid not in regions_by_id:
            continue
        svc = services_by_id[sid]
        for call in svc["calls"]:
            dst_sid = call["target"]
            if dst_sid not in active_set:
                continue
            dst_rid = safe_assignment.get(dst_sid)
            if not isinstance(dst_rid, str) or dst_rid not in regions_by_id:
                continue
            lat = regions_by_id[src_rid]["latencies_ms"][dst_rid]
            if lat > max_observed_latency:
                max_observed_latency = lat
            if src_rid != dst_rid:
                egress_cost += call["egress_gb_month"] * scenario["egress_cost_per_gb_usd"]
            if lat > call["max_latency_ms"] + 1e-9:
                latency_violations.append(
                    f"{sid}->{dst_sid}({lat:.1f}ms>{call['max_latency_ms']:.1f}ms)"
                )

    max_cpu_cap = scenario["max_cpu_utilization"]
    cpu_overloads: dict[str, float] = {}
    mem_overloads: dict[str, float] = {}
    max_cpu_util = 0.0
    max_mem_util = 0.0
    for rid in sorted(regions_by_id):
        reg = regions_by_id[rid]
        c_util = cpu_used[rid] / reg["cpu_capacity"]
        m_util = mem_used[rid] / reg["mem_gb_capacity"]
        if c_util > max_cpu_util:
            max_cpu_util = c_util
        if m_util > max_mem_util:
            max_mem_util = m_util
        if c_util > max_cpu_cap + 1e-9:
            cpu_overloads[rid] = round(c_util, 4)
        if mem_used[rid] > reg["mem_gb_capacity"] + 1e-9:
            mem_overloads[rid] = round(m_util, 4)

    total_cost = compute_cost + egress_cost
    budget_overrun = max(0.0, total_cost - scenario["monthly_budget_usd"])
    budget_exceeded = budget_overrun > 1e-9

    violation_count = (
        len(missing_services)
        + len(unknown_services)
        + len(unknown_regions)
        + len(residency_violations)
        + len(latency_violations)
        + len(cpu_overloads)
        + len(mem_overloads)
        + (1 if budget_exceeded else 0)
    )
    feasible = violation_count == 0

    return {
        "feasible": feasible,
        "violation_count": violation_count,
        "compute_cost_usd": round(compute_cost, 2),
        "egress_cost_usd": round(egress_cost, 2),
        "total_monthly_cost_usd": round(total_cost, 2),
        "budget_utilization": round(total_cost / scenario["monthly_budget_usd"], 4),
        "budget_exceeded": budget_exceeded,
        "budget_overrun_usd": round(budget_overrun, 6),
        "max_cpu_utilization": round(max_cpu_util, 4),
        "max_mem_utilization": round(max_mem_util, 4),
        "max_call_latency_ms": round(max_observed_latency, 2),
        "missing_services": missing_services,
        "unknown_services": unknown_services,
        "unknown_regions": unknown_regions,
        "residency_violations": residency_violations,
        "latency_violations": latency_violations,
        "cpu_overloads": cpu_overloads,
        "mem_overloads": mem_overloads,
        "region_cpu_used": {rid: round(cpu_used[rid], 3) for rid in sorted(cpu_used)},
        "region_mem_used": {rid: round(mem_used[rid], 3) for rid in sorted(mem_used)},
    }


def _service_compute_cost(svc: dict[str, Any], reg: dict[str, Any]) -> float:
    return (
        svc["cpu_req"] * reg["cost_per_cpu_usd"]
        + svc["mem_gb_req"] * reg["cost_per_mem_gb_usd"]
    )


def greedy_first_fit_placement(scenario: dict[str, Any]) -> dict[str, str]:
    """Deterministic local greedy baseline: cheapest locally compliant region per service."""
    cpu_used = {r["id"]: 0.0 for r in scenario["regions"]}
    mem_used = {r["id"]: 0.0 for r in scenario["regions"]}
    max_cpu_cap = scenario["max_cpu_utilization"]
    assignment: dict[str, str] = {}

    for svc in scenario["services"]:
        compliant = [
            r
            for r in scenario["regions"]
            if r["jurisdiction"] in svc["allowed_jurisdictions"]
        ]
        pool = compliant if compliant else list(scenario["regions"])
        fitting = [
            r
            for r in pool
            if (cpu_used[r["id"]] + svc["cpu_req"]) <= r["cpu_capacity"] * max_cpu_cap + 1e-9
            and (mem_used[r["id"]] + svc["mem_gb_req"]) <= r["mem_gb_capacity"] + 1e-9
        ]
        candidates = fitting if fitting else pool
        chosen = min(
            candidates,
            key=lambda r: (_service_compute_cost(svc, r), r["id"]),
        )
        rid = chosen["id"]
        assignment[svc["id"]] = rid
        cpu_used[rid] += svc["cpu_req"]
        mem_used[rid] += svc["mem_gb_req"]
    return assignment


class PlacementPrompter:
    """Domain Prompter for hierarchical service placement under build_got_topology."""

    def generate_prompt(
        self,
        state: dict[str, Any],
        num_branches: int = 1,
        phase: Optional[str] = None,
    ) -> str:
        del num_branches
        scenario = state["scenario"]
        active_ids = list(state["active_service_ids"])
        if phase == "solve_subproblem":
            active_set = set(active_ids)
            scoped_services = [
                {
                    **svc,
                    "calls": [c for c in svc["calls"] if c["target"] in active_set],
                }
                for svc in scenario["services"]
                if svc["id"] in active_set
            ]
            scoped_scenario = {
                **scenario,
                "services": scoped_services,
            }
        else:
            scoped_scenario = scenario
        raw_assign = state.get("assignment")
        payload = {
            "op": "generate",
            "phase": phase or "direct",
            "scenario": scoped_scenario,
            "active_service_ids": active_ids,
            "assignment": dict(raw_assign) if isinstance(raw_assign, dict) else {},
        }
        return (
            "Partition or place active cloud services onto regions respecting residency, "
            "capacity, latency, and cost constraints.\n"
            f"{encode_payload(payload)}"
        )

    def aggregate_prompt(
        self,
        states: list[dict[str, Any]],
        phase: Optional[str] = None,
    ) -> str:
        payload = {
            "op": "aggregate",
            "phase": phase or "merge",
            "scenario": states[0]["scenario"],
            "sub_placements": [
                {
                    "active_service_ids": list(st["active_service_ids"]),
                    "assignment": dict(st.get("assignment", {})),
                }
                for st in states
            ],
        }
        return (
            "Merge partial regional service placements and resolve newly coupled "
            "capacity and cross-region egress contention.\n"
            f"{encode_payload(payload)}"
        )

    def refine_prompt(
        self,
        state: dict[str, Any],
        feedback: str = "",
        step: int = 1,
        phase: Optional[str] = None,
    ) -> str:
        payload = {
            "op": "refine",
            "phase": phase or "refine",
            "step": step,
            "feedback": feedback,
            "scenario": state["scenario"],
            "active_service_ids": list(state["active_service_ids"]),
            "assignment": dict(state.get("assignment", {})),
        }
        return (
            f"Repair cloud placement constraint violations ({feedback}).\n"
            f"{encode_payload(payload)}"
        )


class PlacementParser:
    """Domain Parser converting placement JSON responses into Thought states."""

    def parse_generate_answer(
        self,
        state: dict[str, Any],
        responses: list[str],
        phase: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        if (phase or "").startswith("split"):
            parsed = json.loads(responses[0])
            parts = parsed.get("partitions", [])
            out: list[dict[str, Any]] = []
            for idx, part in enumerate(parts):
                out.append(
                    {
                        "scenario": deep_copy_json(state["scenario"]),
                        "active_service_ids": [str(sid) for sid in part],
                        "assignment": {},
                        "part_index": idx,
                    }
                )
            return out

        out = []
        for resp in responses:
            parsed = json.loads(resp)
            out.append(
                {
                    "scenario": deep_copy_json(state["scenario"]),
                    "active_service_ids": list(state["active_service_ids"]),
                    "assignment": {
                        str(k): str(v) for k, v in parsed.get("assignment", {}).items()
                    },
                    "part_index": state.get("part_index", 0),
                }
            )
        return out

    def parse_aggregate_answer(
        self,
        states: list[dict[str, Any]],
        responses: list[str],
        phase: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        del phase
        combined_ids: list[str] = []
        for st in states:
            for sid in st["active_service_ids"]:
                if sid not in combined_ids:
                    combined_ids.append(sid)
        scenario = deep_copy_json(states[0]["scenario"])
        out: list[dict[str, Any]] = []
        for resp in responses:
            parsed = json.loads(resp)
            out.append(
                {
                    "scenario": deep_copy_json(scenario),
                    "active_service_ids": list(combined_ids),
                    "assignment": {
                        str(k): str(v) for k, v in parsed.get("assignment", {}).items()
                    },
                    "part_index": 0,
                }
            )
        return out

    def parse_refine_answer(
        self,
        state: dict[str, Any],
        responses: list[str],
        feedback: str = "",
        step: int = 1,
        phase: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        del feedback, step, phase
        out: list[dict[str, Any]] = []
        for resp in responses:
            parsed = json.loads(resp)
            out.append(
                {
                    "scenario": deep_copy_json(state["scenario"]),
                    "active_service_ids": list(state["active_service_ids"]),
                    "assignment": {
                        str(k): str(v) for k, v in parsed.get("assignment", {}).items()
                    },
                    "part_index": state.get("part_index", 0),
                }
            )
        return out


class PlacementEvaluator:
    """Objective constraint and cost-efficiency evaluator for cloud placements."""

    @staticmethod
    def score_from_evaluation(scenario: dict[str, Any], ev: dict[str, Any]) -> float:
        """Compute scalar placement objective score from an evaluate_placement dict."""
        violation_penalty = 0.0
        violation_penalty += 0.30 * len(ev["missing_services"])
        violation_penalty += 0.30 * len(ev.get("unknown_services", []))
        violation_penalty += 0.30 * len(ev["unknown_regions"])
        violation_penalty += 0.25 * len(ev["residency_violations"])
        violation_penalty += 0.18 * len(ev["latency_violations"])
        cpu_limit = float(scenario["max_cpu_utilization"])
        cpu_excess = sum(max(0.0, float(u) - cpu_limit) for u in ev["cpu_overloads"].values())
        mem_excess = sum(max(0.0, float(u) - 1.0) for u in ev["mem_overloads"].values())
        violation_penalty += 0.22 * len(ev["cpu_overloads"]) + 0.65 * cpu_excess
        violation_penalty += 0.22 * len(ev["mem_overloads"]) + 0.65 * mem_excess
        if ev.get("budget_exceeded", ev["budget_overrun_usd"] > 1e-9):
            overrun_frac = ev["budget_overrun_usd"] / scenario["monthly_budget_usd"]
            violation_penalty += 0.20 + min(0.35, overrun_frac)

        cost_ratio = max(
            0.0,
            ev["total_monthly_cost_usd"] / max(1.0, scenario["monthly_budget_usd"]),
        )
        # Strictly decreasing smooth cost factor prevents saturation on leaf subproblems.
        cost_factor = 1.0 / (1.0 + cost_ratio)
        base = 1.0 / (1.0 + 3.0 * violation_penalty)
        raw = 0.78 * base + 0.22 * cost_factor
        return round(max(0.0, min(1.0, raw)), 6)

    def score(self, state: dict[str, Any]) -> float:
        scenario = state["scenario"]
        active_ids = list(state["active_service_ids"])
        raw_assign = state.get("assignment")
        if not isinstance(raw_assign, dict) or not raw_assign:
            return 0.0
        ev = evaluate_placement(scenario, raw_assign, active_service_ids=active_ids)
        return self.score_from_evaluation(scenario, ev)

    def validate(self, state: dict[str, Any]) -> tuple[bool, str]:
        scenario = state["scenario"]
        active_ids = list(state["active_service_ids"])
        raw_assign = state.get("assignment")
        assignment = dict(raw_assign) if isinstance(raw_assign, dict) else {}
        ev = evaluate_placement(scenario, assignment, active_service_ids=active_ids)
        if ev["feasible"]:
            return True, "valid_cloud_placement"

        issues: list[str] = []
        if ev["missing_services"]:
            issues.append(f"missing_services={ev['missing_services']}")
        if ev.get("unknown_services"):
            issues.append(f"unknown_services={ev['unknown_services']}")
        if ev["unknown_regions"]:
            issues.append(f"unknown_regions={ev['unknown_regions']}")
        if ev["residency_violations"]:
            issues.append(f"residency_violations={ev['residency_violations']}")
        if ev["cpu_overloads"]:
            issues.append(f"cpu_overloads={ev['cpu_overloads']}")
        if ev["mem_overloads"]:
            issues.append(f"mem_overloads={ev['mem_overloads']}")
        if ev["latency_violations"]:
            issues.append(f"latency_violations={ev['latency_violations']}")
        if ev.get("budget_exceeded", ev["budget_overrun_usd"] > 1e-9):
            issues.append(f"budget_overrun_usd={ev['budget_overrun_usd']:.6f}")
        return False, "; ".join(issues)


class OfflinePlacementBackend:
    """Deterministic seeded placement optimizer modeling fleet-scale combinatorial noise."""

    def __init__(self, seed: int = 42, noise_level: float = 0.35) -> None:
        self.seed = require_int(seed, "seed")
        self.noise_level = require_float(
            noise_level,
            "noise_level",
            min_value=0.0,
            max_value=1.0,
        )
        self._call_counter = 0
        self._evaluator = PlacementEvaluator()

    def query(self, prompt: str, num_responses: int = 1) -> list[str]:
        n = require_int(num_responses, "num_responses", min_value=1)
        payload = extract_payload(prompt)
        op = str(payload["op"])
        outputs: list[str] = []
        seen_refine_sigs: set[tuple[tuple[str, str], ...]] = set()
        for idx in range(n):
            self._call_counter += 1
            rng = deterministic_rng(
                self.seed,
                "placement",
                self._call_counter,
                idx,
                op,
                payload.get("phase"),
            )
            if op == "generate":
                obj = self._handle_generate(payload, rng)
            elif op == "aggregate":
                obj = self._handle_aggregate(payload, rng)
            elif op == "refine":
                obj = self._handle_refine(
                    payload,
                    rng,
                    branch_idx=idx,
                    seen_sigs=seen_refine_sigs,
                )
                sig = tuple(sorted(obj["assignment"].items()))
                if idx > 0 and sig in seen_refine_sigs:
                    # Skip emitting duplicate sibling vertices when only one distinct
                    # improving refinement sequence exists.
                    continue
                seen_refine_sigs.add(sig)
            else:
                raise ValueError(f"Unsupported placement operation '{op}'.")
            outputs.append(json.dumps(obj, sort_keys=True))
        return outputs

    def _candidate_score_for_service(
        self,
        scenario: dict[str, Any],
        svc: dict[str, Any],
        reg: dict[str, Any],
        assignment: dict[str, str],
        cpu_used: dict[str, float],
        mem_used: dict[str, float],
        reverse_calls: dict[str, list[tuple[str, dict[str, Any]]]],
    ) -> float:
        regions_by_id = {r["id"]: r for r in scenario["regions"]}
        rid = reg["id"]
        cost = _service_compute_cost(svc, reg)
        penalty = 0.0
        if reg["jurisdiction"] not in svc["allowed_jurisdictions"]:
            penalty += 50000.0
        next_cpu = cpu_used[rid] + svc["cpu_req"]
        next_mem = mem_used[rid] + svc["mem_gb_req"]
        cpu_cap_limit = reg["cpu_capacity"] * scenario["max_cpu_utilization"]
        if next_cpu > cpu_cap_limit + 1e-9:
            penalty += 15000.0 * (next_cpu - cpu_cap_limit) / max(1.0, reg["cpu_capacity"])
        if next_mem > reg["mem_gb_capacity"] + 1e-9:
            penalty += 15000.0 * (next_mem - reg["mem_gb_capacity"]) / max(1.0, reg["mem_gb_capacity"])

        # Outgoing calls to already-placed services.
        for call in svc["calls"]:
            dst_rid = assignment.get(call["target"])
            if dst_rid is None:
                continue
            lat = reg["latencies_ms"][dst_rid]
            if rid != dst_rid:
                cost += call["egress_gb_month"] * scenario["egress_cost_per_gb_usd"]
            if lat > call["max_latency_ms"] + 1e-9:
                penalty += 8000.0 * (lat - call["max_latency_ms"]) / call["max_latency_ms"]

        # Incoming calls from already-placed callers.
        for caller_sid, call in reverse_calls.get(svc["id"], []):
            src_rid = assignment.get(caller_sid)
            if src_rid is None:
                continue
            lat = regions_by_id[src_rid]["latencies_ms"][rid]
            if src_rid != rid:
                cost += call["egress_gb_month"] * scenario["egress_cost_per_gb_usd"]
            if lat > call["max_latency_ms"] + 1e-9:
                penalty += 8000.0 * (lat - call["max_latency_ms"]) / call["max_latency_ms"]

        # Mild headroom balancing bias prevents packing every partition into one hotspot.
        util_bias = 18.0 * (next_cpu / reg["cpu_capacity"])
        return cost + penalty + util_bias

    def _build_placement(
        self,
        scenario: dict[str, Any],
        active_ids: list[str],
        rng: Any,
        *,
        slip_scale: float,
        seed_assignment: Optional[dict[str, str]] = None,
    ) -> dict[str, str]:
        services_by_id = {s["id"]: s for s in scenario["services"]}
        regions = scenario["regions"]
        reverse_calls: dict[str, list[tuple[str, dict[str, Any]]]] = {
            s["id"]: [] for s in scenario["services"]
        }
        for svc in scenario["services"]:
            for call in svc["calls"]:
                reverse_calls[call["target"]].append((svc["id"], call))

        assignment: dict[str, str] = (
            {sid: seed_assignment[sid] for sid in active_ids if sid in seed_assignment}
            if seed_assignment
            else {}
        )
        cpu_used = {r["id"]: 0.0 for r in regions}
        mem_used = {r["id"]: 0.0 for r in regions}
        for sid, rid in assignment.items():
            if rid in cpu_used and sid in services_by_id:
                cpu_used[rid] += services_by_id[sid]["cpu_req"]
                mem_used[rid] += services_by_id[sid]["mem_gb_req"]

        # Place services with stricter residency and higher call coupling first.
        remaining = [sid for sid in active_ids if sid not in assignment]
        remaining.sort(
            key=lambda sid: (
                len(services_by_id[sid]["allowed_jurisdictions"]),
                -(len(services_by_id[sid]["calls"]) + len(reverse_calls[sid])),
                -services_by_id[sid]["cpu_req"],
                sid,
            )
        )

        # Length-dependent combinatorial slip rate: tiny subproblems (<=4 services)
        # suffer little noise; monolithic 16-service fleets suffer realistic bin-packing slips.
        size_factor = (max(1.0, float(len(active_ids))) / 4.0) ** 1.35
        slip_prob = min(0.65, 0.09 * self.noise_level * slip_scale * size_factor)

        for sid in remaining:
            svc = services_by_id[sid]
            scored_regions = sorted(
                regions,
                key=lambda r: (
                    self._candidate_score_for_service(
                        scenario, svc, r, assignment, cpu_used, mem_used, reverse_calls
                    )
                    * (1.0 + rng.uniform(-0.08 * self.noise_level, 0.08 * self.noise_level)),
                    r["id"],
                ),
            )
            chosen_reg = scored_regions[0]
            if len(scored_regions) >= 2 and rng.random() < slip_prob:
                alt_cap = min(len(scored_regions) - 1, 2 if size_factor >= 2.0 else 1)
                chosen_reg = scored_regions[rng.randint(1, alt_cap)]
            rid = chosen_reg["id"]
            assignment[sid] = rid
            cpu_used[rid] += svc["cpu_req"]
            mem_used[rid] += svc["mem_gb_req"]

        return assignment

    def _local_rebalance_step(
        self,
        scenario: dict[str, Any],
        active_ids: list[str],
        assignment: dict[str, str],
        max_moves: int = 2,
        *,
        allow_cell_moves: bool = True,
        rank_offset: int = 0,
        second_move_offset: int = 0,
    ) -> dict[str, str]:
        """Apply up to max_moves single-service or coupled-cell migrations improving score."""
        current = dict(assignment)
        regions = scenario["regions"]
        active_set = set(active_ids)

        components: list[list[str]] = []
        if allow_cell_moves:
            adj: dict[str, set[str]] = {sid: set() for sid in active_ids}
            for svc in scenario["services"]:
                sid = svc["id"]
                if sid not in active_set:
                    continue
                for call in svc["calls"]:
                    dst = call["target"]
                    if dst in active_set:
                        adj[sid].add(dst)
                        adj[dst].add(sid)
            visited: set[str] = set()
            for sid in sorted(active_ids):
                if sid in visited:
                    continue
                comp: list[str] = []
                stack = [sid]
                visited.add(sid)
                while stack:
                    cur = stack.pop()
                    comp.append(cur)
                    for nb in sorted(adj[cur]):
                        if nb not in visited:
                            visited.add(nb)
                            stack.append(nb)
                if len(comp) >= 2:
                    components.append(sorted(comp))

        cur_eval = evaluate_placement(scenario, current, active_service_ids=active_ids)
        cur_score = self._evaluator.score_from_evaluation(scenario, cur_eval)

        for move_idx in range(max_moves):
            cur_key = (
                1 if cur_eval["feasible"] else 0,
                -cur_eval["violation_count"],
                cur_score,
                -cur_eval["total_monthly_cost_usd"],
            )
            improving: list[tuple[tuple[Any, ...], dict[str, str], dict[str, Any], float]] = []

            # 1. Single-service migration candidates.
            for sid in sorted(active_ids):
                orig_rid = current.get(sid)
                for reg in regions:
                    rid = reg["id"]
                    if rid == orig_rid:
                        continue
                    trial = dict(current)
                    trial[sid] = rid
                    t_eval = evaluate_placement(scenario, trial, active_service_ids=active_ids)
                    t_score = self._evaluator.score_from_evaluation(scenario, t_eval)
                    t_key = (
                        1 if t_eval["feasible"] else 0,
                        -t_eval["violation_count"],
                        t_score,
                        -t_eval["total_monthly_cost_usd"],
                    )
                    if t_key > cur_key:
                        improving.append((t_key, trial, t_eval, t_score))

            # 2. Coupled-cell migration candidates strictly for already-assigned cells
            #    when regional capacity is overloaded or latency/budget constraints fail.
            if allow_cell_moves and not cur_eval["feasible"] and components:
                for comp in components:
                    if not all(sid in current for sid in comp):
                        continue
                    for reg in regions:
                        rid = reg["id"]
                        if all(current.get(sid) == rid for sid in comp):
                            continue
                        trial = dict(current)
                        for sid in comp:
                            trial[sid] = rid
                        t_eval = evaluate_placement(scenario, trial, active_service_ids=active_ids)
                        t_score = self._evaluator.score_from_evaluation(scenario, t_eval)
                        t_key = (
                            1 if t_eval["feasible"] else 0,
                            -t_eval["violation_count"],
                            t_score,
                            -t_eval["total_monthly_cost_usd"],
                        )
                        if t_key > cur_key:
                            improving.append((t_key, trial, t_eval, t_score))

            if not improving:
                break
            improving.sort(key=lambda item: item[0], reverse=True)
            offset_now = rank_offset if move_idx == 0 else second_move_offset
            pick_idx = min(offset_now, len(improving) - 1) if offset_now > 0 else 0
            _, current, cur_eval, cur_score = improving[pick_idx]
        return current

    @staticmethod
    def _compliant_alt_regions(
        scenario: dict[str, Any],
        service_id: str,
        current_region: Optional[str],
    ) -> list[str]:
        svc = next(s for s in scenario["services"] if s["id"] == service_id)
        return sorted(
            r["id"]
            for r in scenario["regions"]
            if r["jurisdiction"] in svc["allowed_jurisdictions"]
            and r["id"] != current_region
        )

    def _handle_generate(self, payload: dict[str, Any], rng: Any) -> dict[str, Any]:
        scenario = payload["scenario"]
        phase = str(payload.get("phase") or "direct")
        active_ids = list(payload["active_service_ids"])

        if phase.startswith("split"):
            parts_spec = phase.split(":")
            k = int(parts_spec[1]) if len(parts_spec) > 1 else 4
            k = max(1, min(k, len(active_ids)))
            active_set = set(active_ids)
            # Build undirected call-affinity adjacency to keep tightly coupled
            # cross-tier service cells together inside each partition.
            adj: dict[str, set[str]] = {sid: set() for sid in active_ids}
            for svc in scenario["services"]:
                sid = svc["id"]
                if sid not in active_set:
                    continue
                for call in svc["calls"]:
                    dst = call["target"]
                    if dst in active_set:
                        adj[sid].add(dst)
                        adj[dst].add(sid)

            visited: set[str] = set()
            components: list[list[str]] = []
            for sid in sorted(active_ids):
                if sid in visited:
                    continue
                comp: list[str] = []
                stack = [sid]
                visited.add(sid)
                while stack:
                    cur = stack.pop()
                    comp.append(cur)
                    for nb in sorted(adj[cur]):
                        if nb not in visited:
                            visited.add(nb)
                            stack.append(nb)
                components.append(sorted(comp))

            if len(components) >= k:
                # Pack connected service cells into k balanced partitions (largest first).
                components.sort(key=lambda c: (-len(c), c[0]))
                buckets: list[list[str]] = [[] for _ in range(k)]
                for comp in components:
                    target_idx = min(range(k), key=lambda i: (len(buckets[i]), i))
                    buckets[target_idx].extend(comp)
                partitions = [sorted(b) for b in buckets if b]
            else:
                ordered = [sid for comp in components for sid in comp]
                partitions = []
                total = len(ordered)
                for idx in range(k):
                    start = (idx * total) // k
                    end = ((idx + 1) * total) // k
                    if start < end:
                        partitions.append(ordered[start:end])
            return {"partitions": partitions}

        if phase == "solve_subproblem":
            # Uniform slip_scale=1.0; structural scaling comes solely from len(active_ids).
            assignment = self._build_placement(scenario, active_ids, rng, slip_scale=1.0)
            return {"assignment": assignment}

        if phase.startswith("cot_step"):
            current = dict(payload.get("assignment", {}))
            if not current:
                assignment = self._build_placement(scenario, active_ids, rng, slip_scale=1.0)
            else:
                assignment = self._local_rebalance_step(
                    scenario,
                    active_ids,
                    current,
                    max_moves=1,
                    allow_cell_moves=True,
                )
                if self.noise_level > 0.0 and len(scenario["regions"]) >= 2 and rng.random() < min(0.45, self.noise_level * 0.85):
                    victim = rng.choice(sorted(active_ids))
                    compliant = self._compliant_alt_regions(scenario, victim, assignment.get(victim))
                    if compliant:
                        assignment[victim] = rng.choice(compliant)
            return {"assignment": assignment}

        if phase.startswith("tot_step"):
            current = dict(payload.get("assignment", {}))
            if not current:
                assignment = self._build_placement(scenario, active_ids, rng, slip_scale=1.0)
            else:
                assignment = self._local_rebalance_step(
                    scenario,
                    active_ids,
                    current,
                    max_moves=1,
                    allow_cell_moves=True,
                )
                if self.noise_level > 0.0 and len(scenario["regions"]) >= 2 and rng.random() < min(0.45, self.noise_level * 0.85):
                    victim = rng.choice(sorted(active_ids))
                    compliant = self._compliant_alt_regions(scenario, victim, assignment.get(victim))
                    if compliant:
                        assignment[victim] = rng.choice(compliant)
            return {"assignment": assignment}

        # Direct IO single-shot placement over entire fleet (uniform slip_scale=1.0).
        assignment = self._build_placement(scenario, active_ids, rng, slip_scale=1.0)
        return {"assignment": assignment}

    def _handle_aggregate(self, payload: dict[str, Any], rng: Any) -> dict[str, Any]:
        scenario = payload["scenario"]
        merged_ids: list[str] = []
        merged_assignment: dict[str, str] = {}
        for sub in payload["sub_placements"]:
            for sid in sub["active_service_ids"]:
                if sid not in merged_ids:
                    merged_ids.append(sid)
            for sid, rid in sub["assignment"].items():
                merged_assignment[sid] = rid

        # Single-service local adjustment during merge (symmetric max_moves=1); global
        # cross-cell regional contention is resolved downstream by Validate + Refine.
        rebalanced = self._local_rebalance_step(
            scenario,
            merged_ids,
            merged_assignment,
            max_moves=1,
            allow_cell_moves=False,
        )
        if (
            self.noise_level > 0.0
            and len(scenario["regions"]) >= 2
            and len(merged_ids) >= 4
            and rng.random() < min(0.45, 0.85 * self.noise_level)
        ):
            victim = rng.choice(sorted(merged_ids))
            compliant = self._compliant_alt_regions(scenario, victim, rebalanced.get(victim))
            if compliant:
                rebalanced[victim] = rng.choice(compliant)
        return {"assignment": rebalanced}

    def _handle_refine(
        self,
        payload: dict[str, Any],
        rng: Any,
        *,
        branch_idx: int = 0,
        seen_sigs: Optional[set[tuple[tuple[str, str], ...]]] = None,
    ) -> dict[str, Any]:
        scenario = payload["scenario"]
        active_ids = list(payload["active_service_ids"])
        valid_service_ids = {s["id"] for s in scenario["services"]}
        raw_assignment = payload.get("assignment", {})
        current = (
            {
                k: v
                for k, v in raw_assignment.items()
                if isinstance(k, str) and k in valid_service_ids
            }
            if isinstance(raw_assignment, dict)
            else {}
        )
        if branch_idx == 0:
            improved = self._local_rebalance_step(
                scenario,
                active_ids,
                current,
                max_moves=2,
                allow_cell_moves=True,
                rank_offset=0,
                second_move_offset=0,
            )
            return {"assignment": improved}

        # Explore distinct move rankings when branch_idx > 0 so commuting 2-step moves
        # do not collapse into duplicate sibling Thought vertices.
        candidates_to_try = [
            (branch_idx, 1),
            (branch_idx + 1, 0),
            (0, branch_idx),
            (branch_idx + int(rng.randint(1, 2)), 1),
        ]
        best_alt = current
        for r1, r2 in candidates_to_try:
            trial = self._local_rebalance_step(
                scenario,
                active_ids,
                current,
                max_moves=2,
                allow_cell_moves=True,
                rank_offset=r1,
                second_move_offset=r2,
            )
            best_alt = trial
            sig = tuple(sorted(trial.items()))
            if seen_sigs is None or sig not in seen_sigs:
                break
        return {"assignment": best_alt}


def _build_single_service_goo(max_refinements: int) -> GraphOfOperations:
    goo = GraphOfOperations()
    goo.append_operation(Generate(num_branches=4, phase="solve_subproblem", op_id="single_solve"))
    goo.append_operation(Score(op_id="single_score"))
    goo.append_operation(KeepBestN(n=1, op_id="single_best"))
    goo.append_operation(Validate(op_id="single_pre_validate"))
    goo.append_operation(
        Refine(max_refinements=max_refinements, num_branches=1, stop_when_valid=True, op_id="single_refine")
    )
    goo.append_operation(Score(op_id="single_final_score"))
    goo.append_operation(Validate(op_id="single_final_validate"))
    return goo


def default_placement_scenario(seed: int = 42, scale: str = "medium") -> dict[str, Any]:
    """Generate a realistic multi-region cloud fleet placement scenario."""
    s_val = require_int(seed, "seed")
    scale_clean = require_non_empty_str(scale, "scale").lower()
    if scale_clean not in ("small", "medium", "large"):
        raise ValueError("scale must be one of 'small', 'medium', or 'large'.")

    rng = deterministic_rng(s_val, "default_placement_scenario", scale_clean)
    fleet_size = {"small": 8, "medium": 16, "large": 24}[scale_clean]
    cap_mult = {"small": 0.65, "medium": 1.0, "large": 1.50}[scale_clean]

    regions: list[dict[str, Any]] = [
        {
            "id": "us-east-1",
            "jurisdiction": "US",
            "cpu_capacity": round(32.0 * cap_mult, 1),
            "mem_gb_capacity": round(128.0 * cap_mult, 1),
            "cost_per_cpu_usd": 28.0,
            "cost_per_mem_gb_usd": 4.2,
            "latencies_ms": {
                "us-east-1": 0.0,
                "us-west-2": 62.0,
                "eu-central-1": 98.0,
                "eu-west-1": 84.0,
            },
        },
        {
            "id": "us-west-2",
            "jurisdiction": "US",
            "cpu_capacity": round(28.0 * cap_mult, 1),
            "mem_gb_capacity": round(112.0 * cap_mult, 1),
            "cost_per_cpu_usd": 31.5,
            "cost_per_mem_gb_usd": 4.6,
            "latencies_ms": {
                "us-east-1": 62.0,
                "us-west-2": 0.0,
                "eu-central-1": 148.0,
                "eu-west-1": 135.0,
            },
        },
        {
            "id": "eu-central-1",
            "jurisdiction": "EU",
            "cpu_capacity": round(28.0 * cap_mult, 1),
            "mem_gb_capacity": round(112.0 * cap_mult, 1),
            "cost_per_cpu_usd": 32.0,
            "cost_per_mem_gb_usd": 4.8,
            "latencies_ms": {
                "us-east-1": 98.0,
                "us-west-2": 148.0,
                "eu-central-1": 0.0,
                "eu-west-1": 24.0,
            },
        },
        {
            "id": "eu-west-1",
            "jurisdiction": "EU",
            "cpu_capacity": round(26.0 * cap_mult, 1),
            "mem_gb_capacity": round(104.0 * cap_mult, 1),
            "cost_per_cpu_usd": 30.0,
            "cost_per_mem_gb_usd": 4.5,
            "latencies_ms": {
                "us-east-1": 84.0,
                "us-west-2": 135.0,
                "eu-central-1": 24.0,
                "eu-west-1": 0.0,
            },
        },
    ]

    tiers = ("edge", "core_api", "data_plane", "batch_ml")
    per_tier = fleet_size // 4
    services: list[dict[str, Any]] = []

    for tier in tiers:
        for slot in range(per_tier):
            sid = f"{tier}-{slot + 1:02d}"
            # Half the data_plane & core_api services require EU residency;
            # half require US or allow both, creating realistic regional balance pressure.
            if tier in ("data_plane", "core_api") and slot % 2 == 0:
                allowed = ["EU"]
            elif tier == "edge" and slot % 2 == 1:
                allowed = ["US"]
            else:
                allowed = ["US", "EU"]

            base_cpu = {"edge": 2.5, "core_api": 4.0, "data_plane": 5.5, "batch_ml": 5.0}[tier]
            base_mem = {"edge": 8.0, "core_api": 14.0, "data_plane": 24.0, "batch_ml": 20.0}[tier]
            cpu_req = round(base_cpu + rng.uniform(-0.4, 0.6), 2)
            mem_req = round(base_mem + rng.uniform(-1.5, 2.5), 2)
            services.append(
                {
                    "id": sid,
                    "tier": tier,
                    "cpu_req": cpu_req,
                    "mem_gb_req": mem_req,
                    "allowed_jurisdictions": allowed,
                    "calls": [],
                }
            )

    # Wire tight cross-tier latency & egress dependencies:
    # edge-k -> core_api-k -> data_plane-k, plus batch_ml-k -> data_plane-k.
    svc_by_id = {s["id"]: s for s in services}
    for slot in range(per_tier):
        suffix = f"{slot + 1:02d}"
        edge_id = f"edge-{suffix}"
        api_id = f"core_api-{suffix}"
        data_id = f"data_plane-{suffix}"
        ml_id = f"batch_ml-{suffix}"
        svc_by_id[edge_id]["calls"].append(
            {
                "target": api_id,
                "egress_gb_month": round(420.0 + rng.uniform(0.0, 120.0), 1),
                "max_latency_ms": 95.0 if slot % 2 == 1 else 45.0,
            }
        )
        svc_by_id[api_id]["calls"].append(
            {
                "target": data_id,
                "egress_gb_month": round(680.0 + rng.uniform(0.0, 180.0), 1),
                "max_latency_ms": 35.0,
            }
        )
        svc_by_id[ml_id]["calls"].append(
            {
                "target": data_id,
                "egress_gb_month": round(900.0 + rng.uniform(0.0, 220.0), 1),
                "max_latency_ms": 75.0,
            }
        )

    # Calibrate budget cleanly from minimum compute cost + realistic 18% headroom so
    # poor cross-region egress placements breach the budget while co-located placements fit.
    min_compute = sum(
        min(
            _service_compute_cost(svc, r)
            for r in regions
            if r["jurisdiction"] in svc["allowed_jurisdictions"]
        )
        for svc in services
    )
    monthly_budget = round(min_compute * 1.16, 2)

    return {
        "scenario_id": f"CLOUD-{scale_clean.upper()}-{s_val}",
        "regions": regions,
        "services": services,
        "monthly_budget_usd": monthly_budget,
        "egress_cost_per_gb_usd": 0.08,
        "max_cpu_utilization": 0.85,
    }


def build_placement_cot_refine_topology(
    num_steps: int = 4,
    max_refinements: int = 4,
) -> GraphOfOperations:
    """Build CoT + Refine ablation topology for cloud service placement."""
    goo = build_cot_topology(num_steps=num_steps)
    goo.append_operation(
        Refine(
            max_refinements=require_int(max_refinements, "max_refinements", min_value=1),
            num_branches=2,
            stop_when_valid=True,
            phase="refine",
            op_id="placement_cot_refine",
        )
    )
    goo.append_operation(Score(op_id="placement_cot_refine_score"))
    goo.append_operation(Validate(op_id="placement_cot_refine_validate"))
    return goo


def run_placement_topology(
    topology_name: str,
    goo: GraphOfOperations,
    scenario: dict[str, Any],
    *,
    seed: int,
    noise_level: float,
) -> dict[str, Any]:
    """Execute a specific GraphOfOperations topology on a pre-validated placement scenario."""
    controller = Controller(
        graph_of_operations=goo,
        prompter=PlacementPrompter(),
        parser=PlacementParser(),
        evaluator=PlacementEvaluator(),
        llm=OfflinePlacementBackend(seed=seed, noise_level=noise_level),
    )
    initial_state = {
        "scenario": scenario,
        "active_service_ids": [s["id"] for s in scenario["services"]],
        "assignment": {},
        "part_index": 0,
    }
    execution = controller.run(initial_state)
    best = execution.best_thought
    assignment = dict(best.state.get("assignment", {}))
    evaluation = evaluate_placement(scenario, assignment)
    return {
        "topology": topology_name,
        "assignment": assignment,
        "evaluation": evaluation,
        "validation_feedback": str(best.metadata.get("validation_feedback", "")),
        "graph": summarize_execution(execution),
    }


def run_service_placement_synthesis(
    scenario: Optional[dict[str, Any]] = None,
    *,
    seed: int = 42,
    noise_level: float = 0.35,
    max_refinements: int = 4,
    include_baselines: bool = True,
    scale: str = "medium",
) -> dict[str, Any]:
    """Run hierarchical GoT cloud service placement synthesis (and baselines)."""
    s_val = require_int(seed, "seed")
    noise = require_float(noise_level, "noise_level", min_value=0.0, max_value=1.0)
    max_ref = require_int(max_refinements, "max_refinements", min_value=1, max_value=12)
    if not isinstance(include_baselines, bool):
        raise ValueError("include_baselines must be a bool.")
    scale_clean = require_non_empty_str(scale, "scale").lower()
    if scale_clean not in ("small", "medium", "large"):
        raise ValueError("scale must be one of 'small', 'medium', or 'large'.")

    clean_scenario = validate_placement_scenario(
        default_placement_scenario(seed=s_val, scale=scale_clean)
        if scenario is None
        else scenario
    )

    num_services = len(clean_scenario["services"])
    if num_services >= 2:
        got_goo = build_got_topology(
            num_splits=min(4, num_services),
            branch_candidates=4,
            merge_candidates=3,
            max_refinements=max_ref,
            include_refine=True,
        )
    else:
        got_goo = _build_single_service_goo(max_refinements=max_ref)

    got_out = run_placement_topology(
        "GoT",
        got_goo,
        clean_scenario,
        seed=s_val + 29,
        noise_level=noise,
    )

    baselines: dict[str, Any] = {}
    if include_baselines:
        greedy_assign = greedy_first_fit_placement(clean_scenario)
        greedy_eval = evaluate_placement(clean_scenario, greedy_assign)
        baselines["GreedyLocal"] = {
            "topology": "GreedyLocal",
            "assignment": greedy_assign,
            "evaluation": greedy_eval,
            "score": PlacementEvaluator.score_from_evaluation(clean_scenario, greedy_eval),
        }
        baselines["IO"] = run_placement_topology(
            "IO",
            build_io_topology(),
            clean_scenario,
            seed=s_val + 29,
            noise_level=noise,
        )
        baselines["CoT"] = run_placement_topology(
            "CoT",
            build_cot_topology(num_steps=4),
            clean_scenario,
            seed=s_val + 29,
            noise_level=noise,
        )
        baselines["CoT+Refine"] = run_placement_topology(
            "CoT+Refine",
            build_placement_cot_refine_topology(num_steps=4, max_refinements=max_ref),
            clean_scenario,
            seed=s_val + 29,
            noise_level=noise,
        )
        baselines["ToT"] = run_placement_topology(
            "ToT",
            build_tot_topology(depth=4, num_branches=4, keep_best=2),
            clean_scenario,
            seed=s_val + 29,
            noise_level=noise,
        )

    got_eval = got_out["evaluation"]
    metrics: dict[str, Any] = {
        "service_count": num_services,
        "feasible": got_eval["feasible"],
        "violation_count": got_eval["violation_count"],
        "total_monthly_cost_usd": got_eval["total_monthly_cost_usd"],
        "monthly_budget_usd": clean_scenario["monthly_budget_usd"],
        "egress_cost_usd": got_eval["egress_cost_usd"],
        "max_cpu_utilization": got_eval["max_cpu_utilization"],
        "score": got_out["graph"]["score"],
        "thought_volume": got_out["graph"]["volume"],
        "thought_latency": got_out["graph"]["latency"],
        "volume_per_latency": got_out["graph"]["volume_per_latency"],
        "multi_parent_vertices": got_out["graph"]["multi_parent_vertices"],
        "refinement_steps": got_out["graph"]["refinement_steps"],
    }
    if include_baselines:
        metrics["greedy_feasible"] = baselines["GreedyLocal"]["evaluation"]["feasible"]
        metrics["greedy_cost_usd"] = baselines["GreedyLocal"]["evaluation"]["total_monthly_cost_usd"]
        metrics["cot_feasible"] = baselines["CoT"]["evaluation"]["feasible"]
        metrics["cot_score"] = baselines["CoT"]["graph"]["score"]
        metrics["tot_feasible"] = baselines["ToT"]["evaluation"]["feasible"]
        metrics["tot_score"] = baselines["ToT"]["graph"]["score"]
        metrics["cost_savings_vs_greedy_usd"] = round(
            baselines["GreedyLocal"]["evaluation"]["total_monthly_cost_usd"]
            - got_eval["total_monthly_cost_usd"],
            2,
        )

    return {
        "slug": SLUG,
        "title": TITLE,
        "summary": SUMMARY,
        "metrics": metrics,
        "result": {
            "scenario_id": clean_scenario["scenario_id"],
            "got": got_out,
            "baselines": baselines,
        },
    }
