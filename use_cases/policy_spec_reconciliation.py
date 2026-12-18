"""Use Case 3: Multi-Team Release Policy Reconciliation & Conflict Synthesis.

Reconciles overlapping numeric compliance thresholds and mandatory controls
published by multiple engineering/governance teams (Security, Privacy, SRE,
FinOps, Platform, Compliance). Uses ``Selector`` team fan-out, chunked pairwise
``Aggregate(group_size=2)`` that genuinely merges upstream Thought states,
validity-preferring ``KeepBestN(prefer_valid=True)``, and feedback-driven
``Refine`` loops to synthesize a conflict-free unified release specification
(and explicitly escalate irreconcilable hard contradictions with team
provenance).
"""

from __future__ import annotations

import json
import math
from typing import Any, Optional

from thought_graph import (
    Aggregate,
    Controller,
    Generate,
    GraphOfOperations,
    KeepBestN,
    Refine,
    Score,
    Selector,
    Thought,
    Validate,
    build_cot_topology,
    build_io_topology,
    build_tot_topology,
)

from ._common import (
    deep_copy_json,
    deterministic_rng,
    encode_payload,
    extract_payload,
    require_bool,
    require_float,
    require_int,
    require_mapping,
    require_non_empty_str,
    require_sequence,
    summarize_execution,
)

SLUG = "policy_spec_reconciliation"
TITLE = "Multi-Team Release Policy Reconciliation & Conflict Synthesis"
SUMMARY = (
    "Synthesizes multi-team release policies via chunked pairwise Aggregate(group_size=2), "
    "validity-preferring KeepBestN, and Validate-Refine loops to enforce hard numeric "
    "threshold intersections, mandatory control provenance, and contradiction escalation."
)


def _is_finite_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


def _extract_string_list(value: Any) -> Optional[list[str]]:
    if isinstance(value, (list, tuple, set, frozenset)):
        if all(isinstance(x, str) and x.strip() for x in value):
            return sorted({x.strip() for x in value})
    return None


def validate_policy_scenario(scenario: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize a multi-team policy reconciliation scenario."""
    raw = require_mapping(scenario, "scenario")
    release_id = require_non_empty_str(raw.get("release_id"), "release_id")
    raw_teams = require_sequence(raw.get("team_policies"), "team_policies", min_len=1)

    team_policies: list[dict[str, Any]] = []
    seen_teams: set[str] = set()
    total_clauses = 0

    for idx, entry in enumerate(raw_teams):
        pol = require_mapping(entry, f"team_policies[{idx}]")
        team = require_non_empty_str(pol.get("team"), f"team_policies[{idx}].team")
        if team in seen_teams:
            raise ValueError(f"Duplicate team policy '{team}'.")
        seen_teams.add(team)
        priority = require_int(
            pol.get("priority"),
            f"team_policies[{idx}].priority",
            min_value=1,
        )

        raw_rules = require_sequence(
            pol.get("numeric_rules", []),
            f"team_policies[{idx}].numeric_rules",
            min_len=0,
        )
        numeric_rules: list[dict[str, Any]] = []
        seen_rule_keys: set[tuple[str, str, bool]] = set()
        for r_idx, r_entry in enumerate(raw_rules):
            rule = require_mapping(r_entry, f"team_policies[{idx}].numeric_rules[{r_idx}]")
            param = require_non_empty_str(
                rule.get("param"),
                f"team_policies[{idx}].numeric_rules[{r_idx}].param",
            )
            operator = require_non_empty_str(
                rule.get("operator"),
                f"team_policies[{idx}].numeric_rules[{r_idx}].operator",
            )
            if operator not in ("<=", ">="):
                raise ValueError(
                    f"Rule operator for '{team}.{param}' must be '<=' or '>=', got '{operator}'."
                )
            value = require_float(
                rule.get("value"),
                f"team_policies[{idx}].numeric_rules[{r_idx}].value",
            )
            mandatory = require_bool(
                rule.get("mandatory"),
                f"team_policies[{idx}].numeric_rules[{r_idx}].mandatory",
            )
            rkey = (param, operator, mandatory)
            if rkey in seen_rule_keys:
                raise ValueError(
                    f"Duplicate numeric rule ({param}, {operator}, mandatory={mandatory}) in team '{team}'."
                )
            seen_rule_keys.add(rkey)
            numeric_rules.append(
                {
                    "param": param,
                    "operator": operator,
                    "value": value,
                    "mandatory": mandatory,
                }
            )
            total_clauses += 1

        raw_controls = require_sequence(
            pol.get("controls", []),
            f"team_policies[{idx}].controls",
            min_len=0,
        )
        controls: list[dict[str, Any]] = []
        seen_ctrl_ids: set[str] = set()
        for c_idx, c_entry in enumerate(raw_controls):
            ctrl = require_mapping(c_entry, f"team_policies[{idx}].controls[{c_idx}]")
            cid = require_non_empty_str(
                ctrl.get("control_id"),
                f"team_policies[{idx}].controls[{c_idx}].control_id",
            )
            if cid in seen_ctrl_ids:
                raise ValueError(f"Duplicate control_id '{cid}' in team '{team}'.")
            seen_ctrl_ids.add(cid)
            mandatory = require_bool(
                ctrl.get("mandatory"),
                f"team_policies[{idx}].controls[{c_idx}].mandatory",
            )
            rationale = require_non_empty_str(
                ctrl.get("rationale"),
                f"team_policies[{idx}].controls[{c_idx}].rationale",
            )
            controls.append(
                {
                    "control_id": cid,
                    "mandatory": mandatory,
                    "rationale": rationale,
                }
            )
            total_clauses += 1

        team_policies.append(
            {
                "team": team,
                "priority": priority,
                "numeric_rules": numeric_rules,
                "controls": controls,
            }
        )

    if total_clauses == 0:
        raise ValueError("Policy scenario must contain at least one numeric rule or control.")

    return {
        "release_id": release_id,
        "team_policies": team_policies,
    }


def _solve_param_interval(
    hard_lo: Optional[float],
    hard_hi: Optional[float],
    soft_entries: list[dict[str, Any]],
) -> tuple[Optional[float], Optional[float], float, int]:
    """Tighten [hard_lo, hard_hi] with priority-ordered soft rules without rounding loss."""
    cur_lo = hard_lo
    cur_hi = hard_hi
    ordered_soft = sorted(
        soft_entries,
        key=lambda e: (-int(e["priority"]), str(e["team"]), str(e["operator"]), float(e["value"])),
    )
    satisfied = 0
    for se in ordered_soft:
        val = float(se["value"])
        if se["operator"] == ">=":
            next_lo = val if cur_lo is None else max(cur_lo, val)
            if cur_hi is None or next_lo <= cur_hi + 1e-12:
                cur_lo = next_lo
                satisfied += 1
        else:
            next_hi = val if cur_hi is None else min(cur_hi, val)
            if cur_lo is None or cur_lo <= next_hi + 1e-12:
                cur_hi = next_hi
                satisfied += 1

    if cur_lo is not None and cur_hi is not None:
        # Overflow-safe midpoint for extreme finite floats (e.g. 1e308..1.2e308).
        target = 0.5 * cur_lo + 0.5 * cur_hi
    elif cur_lo is not None:
        target = cur_lo
    elif cur_hi is not None:
        target = cur_hi
    else:
        target = 0.0
    return cur_lo, cur_hi, float(target), satisfied


def compute_exact_policy_reconciliation(
    scenario: dict[str, Any],
    active_teams: Optional[list[str]] = None,
) -> dict[str, Any]:
    """Compute exact full-precision bound intersection, control union, and hard conflicts."""
    active_set = (
        set(active_teams)
        if active_teams is not None
        else {p["team"] for p in scenario["team_policies"]}
    )
    selected = [p for p in scenario["team_policies"] if p["team"] in active_set]

    rules_by_param: dict[str, list[dict[str, Any]]] = {}
    controls_by_id: dict[str, dict[str, Any]] = {}

    for pol in selected:
        team = pol["team"]
        prio = pol["priority"]
        for r in pol["numeric_rules"]:
            rules_by_param.setdefault(r["param"], []).append(
                {
                    "team": team,
                    "priority": prio,
                    "operator": r["operator"],
                    "value": float(r["value"]),
                    "mandatory": bool(r["mandatory"]),
                }
            )
        for c in pol["controls"]:
            cid = c["control_id"]
            if cid not in controls_by_id:
                controls_by_id[cid] = {
                    "control_id": cid,
                    "mandatory": bool(c["mandatory"]),
                    "source_teams": [team],
                }
            else:
                controls_by_id[cid]["mandatory"] = bool(
                    controls_by_id[cid]["mandatory"] or c["mandatory"]
                )
                if team not in controls_by_id[cid]["source_teams"]:
                    controls_by_id[cid]["source_teams"].append(team)

    resolved_params: dict[str, dict[str, Any]] = {}
    escalated_conflicts: dict[str, dict[str, Any]] = {}
    total_soft_rules = 0
    satisfied_soft_rules = 0

    for param in sorted(rules_by_param):
        entries = rules_by_param[param]
        hard_ge = [e for e in entries if e["mandatory"] and e["operator"] == ">="]
        hard_le = [e for e in entries if e["mandatory"] and e["operator"] == "<="]
        hard_lo = max((e["value"] for e in hard_ge), default=None)
        hard_hi = min((e["value"] for e in hard_le), default=None)
        hard_teams = sorted({e["team"] for e in hard_ge + hard_le})
        contributing_teams = sorted({e["team"] for e in entries})

        if hard_lo is not None and hard_hi is not None and hard_lo > hard_hi + 1e-12:
            escalated_conflicts[param] = {
                "param": param,
                "min_required": float(hard_lo),
                "max_allowed": float(hard_hi),
                "conflicting_teams": hard_teams,
            }
            continue

        soft_entries = sorted(
            (
                {
                    "team": e["team"],
                    "priority": e["priority"],
                    "operator": e["operator"],
                    "value": e["value"],
                }
                for e in entries
                if not e["mandatory"]
            ),
            key=lambda e: (-int(e["priority"]), str(e["team"]), str(e["operator"]), float(e["value"])),
        )
        total_soft_rules += len(soft_entries)
        cur_lo, cur_hi, target, sat = _solve_param_interval(hard_lo, hard_hi, soft_entries)
        satisfied_soft_rules += sat

        resolved_params[param] = {
            "hard_min": float(hard_lo) if hard_lo is not None else None,
            "hard_max": float(hard_hi) if hard_hi is not None else None,
            "hard_teams": hard_teams,
            "effective_min": float(cur_lo) if cur_lo is not None else None,
            "effective_max": float(cur_hi) if cur_hi is not None else None,
            "target_value": target,
            "source_teams": contributing_teams,
            "soft_rules": soft_entries,
        }

    unified_controls: dict[str, dict[str, Any]] = {}
    for cid in sorted(controls_by_id):
        entry = controls_by_id[cid]
        unified_controls[cid] = {
            "control_id": cid,
            "mandatory": entry["mandatory"],
            "source_teams": sorted(entry["source_teams"]),
        }

    return {
        "active_teams": sorted(active_set),
        "resolved_params": resolved_params,
        "escalated_conflicts": escalated_conflicts,
        "unified_controls": unified_controls,
        "soft_rules_total": total_soft_rules,
        "soft_rules_satisfied": satisfied_soft_rules,
    }


def merge_policy_sub_specs(sub_specs: list[dict[str, Any]]) -> dict[str, Any]:
    """Genuinely merge upstream partial policy Thought states without touching raw scenario."""
    merged_conflicts: dict[str, dict[str, Any]] = {}
    merged_controls: dict[str, dict[str, Any]] = {}
    param_buckets: dict[str, list[dict[str, Any]]] = {}

    for sub in sub_specs:
        if not isinstance(sub, dict):
            continue

        sub_conflicts = sub.get("escalated_conflicts")
        if isinstance(sub_conflicts, dict):
            for param, c_info in sorted(
                ((k, v) for k, v in sub_conflicts.items() if isinstance(k, str)),
                key=lambda kv: kv[0],
            ):
                if not isinstance(c_info, dict):
                    continue
                min_req = c_info.get("min_required")
                max_all = c_info.get("max_allowed")
                teams = _extract_string_list(c_info.get("conflicting_teams")) or []
                if param not in merged_conflicts:
                    merged_conflicts[param] = {
                        "param": param,
                        "min_required": float(min_req) if _is_finite_number(min_req) else None,
                        "max_allowed": float(max_all) if _is_finite_number(max_all) else None,
                        "conflicting_teams": list(teams),
                    }
                else:
                    existing = merged_conflicts[param]
                    if _is_finite_number(min_req):
                        existing["min_required"] = (
                            float(min_req)
                            if existing["min_required"] is None
                            else max(existing["min_required"], float(min_req))
                        )
                    if _is_finite_number(max_all):
                        existing["max_allowed"] = (
                            float(max_all)
                            if existing["max_allowed"] is None
                            else min(existing["max_allowed"], float(max_all))
                        )
                    existing["conflicting_teams"] = sorted(
                        set(existing["conflicting_teams"]) | set(teams)
                    )

        sub_params = sub.get("resolved_params")
        if isinstance(sub_params, dict):
            for param, p_info in sorted(
                ((k, v) for k, v in sub_params.items() if isinstance(k, str)),
                key=lambda kv: kv[0],
            ):
                if isinstance(p_info, dict):
                    param_buckets.setdefault(param, []).append(p_info)

        sub_controls = sub.get("unified_controls")
        if isinstance(sub_controls, dict):
            for cid, c_info in sorted(
                ((k, v) for k, v in sub_controls.items() if isinstance(k, str)),
                key=lambda kv: kv[0],
            ):
                if not isinstance(c_info, dict):
                    continue
                teams = _extract_string_list(c_info.get("source_teams")) or []
                mandatory = bool(c_info.get("mandatory", False))
                if cid not in merged_controls:
                    merged_controls[cid] = {
                        "control_id": cid,
                        "mandatory": mandatory,
                        "source_teams": list(teams),
                    }
                else:
                    merged_controls[cid]["mandatory"] = bool(
                        merged_controls[cid]["mandatory"] or mandatory
                    )
                    merged_controls[cid]["source_teams"] = sorted(
                        set(merged_controls[cid]["source_teams"]) | set(teams)
                    )

    merged_params: dict[str, dict[str, Any]] = {}
    for param in sorted(param_buckets):
        entries = param_buckets[param]
        hard_mins = [float(e["hard_min"]) for e in entries if _is_finite_number(e.get("hard_min"))]
        hard_maxs = [float(e["hard_max"]) for e in entries if _is_finite_number(e.get("hard_max"))]
        hard_lo = max(hard_mins) if hard_mins else None
        hard_hi = min(hard_maxs) if hard_maxs else None

        hard_teams_set: set[str] = set()
        all_teams_set: set[str] = set()
        soft_rules: list[dict[str, Any]] = []
        seen_soft: set[tuple[str, int, str, float]] = set()
        for e in entries:
            st = _extract_string_list(e.get("source_teams")) or []
            all_teams_set.update(st)
            ht = _extract_string_list(e.get("hard_teams"))
            if ht is not None:
                hard_teams_set.update(ht)
            elif _is_finite_number(e.get("hard_min")) or _is_finite_number(e.get("hard_max")):
                hard_teams_set.update(st)
            raw_soft = e.get("soft_rules")
            if isinstance(raw_soft, list):
                for sr in raw_soft:
                    if isinstance(sr, dict) and _is_finite_number(sr.get("value")):
                        raw_prio = sr.get("priority", 1)
                        prio_int = raw_prio if (not isinstance(raw_prio, bool) and isinstance(raw_prio, int)) else 1
                        key = (
                            str(sr.get("team", "")),
                            prio_int,
                            str(sr.get("operator", ">=")),
                            float(sr["value"]),
                        )
                        if key not in seen_soft:
                            seen_soft.add(key)
                            soft_rules.append(
                                {
                                    "team": key[0],
                                    "priority": key[1],
                                    "operator": key[2],
                                    "value": key[3],
                                }
                            )

        if param in merged_conflicts:
            existing = merged_conflicts[param]
            if hard_lo is not None:
                existing["min_required"] = (
                    hard_lo
                    if existing["min_required"] is None
                    else max(existing["min_required"], hard_lo)
                )
            if hard_hi is not None:
                existing["max_allowed"] = (
                    hard_hi
                    if existing["max_allowed"] is None
                    else min(existing["max_allowed"], hard_hi)
                )
            existing["conflicting_teams"] = sorted(
                set(existing["conflicting_teams"]) | hard_teams_set
            )
            continue

        if hard_lo is not None and hard_hi is not None and hard_lo > hard_hi + 1e-12:
            merged_conflicts[param] = {
                "param": param,
                "min_required": hard_lo,
                "max_allowed": hard_hi,
                "conflicting_teams": sorted(hard_teams_set),
            }
            continue

        # If a single parent already drifted out of bounds (and carries no tighter
        # opposing bound), preserve upstream target drift when only 1 parent contributed,
        # otherwise synthesize the intersected interval from parent bounds & soft rules.
        cur_lo, cur_hi, target, _ = _solve_param_interval(hard_lo, hard_hi, soft_rules)
        if len(entries) == 1 and _is_finite_number(entries[0].get("target_value")):
            target = float(entries[0]["target_value"])
        merged_params[param] = {
            "hard_min": hard_lo,
            "hard_max": hard_hi,
            "hard_teams": sorted(hard_teams_set),
            "effective_min": cur_lo,
            "effective_max": cur_hi,
            "target_value": target,
            "source_teams": sorted(all_teams_set),
            "soft_rules": soft_rules,
        }

    return {
        "resolved_params": merged_params,
        "escalated_conflicts": merged_conflicts,
        "unified_controls": merged_controls,
    }


def evaluate_policy_candidate(
    scenario: dict[str, Any],
    candidate: dict[str, Any],
    active_teams: Optional[list[str]] = None,
) -> dict[str, Any]:
    """Strictly verify a synthesized policy spec against exact mathematical constraints."""
    exact = compute_exact_policy_reconciliation(scenario, active_teams=active_teams)
    issues: list[str] = []

    if not isinstance(candidate, dict):
        return {
            "valid": False,
            "issue_count": 1,
            "issues": ["invalid_candidate_type"],
            "mandatory_controls_total": sum(
                1 for c in exact["unified_controls"].values() if c["mandatory"]
            ),
            "mandatory_controls_covered": 0,
            "mandatory_coverage_rate": 0.0,
            "hard_conflicts_expected": len(exact["escalated_conflicts"]),
            "hard_conflicts_detected": 0,
            "soft_rules_total": exact["soft_rules_total"],
            "soft_rules_satisfied": 0,
            "soft_satisfaction_rate": 0.0,
        }

    raw_params = candidate.get("resolved_params", {})
    raw_conflicts = candidate.get("escalated_conflicts", {})
    raw_controls = candidate.get("unified_controls", {})

    if not isinstance(raw_params, dict):
        issues.append("invalid_section_resolved_params")
        cand_params: dict[str, Any] = {}
    else:
        non_str_p = [repr(k) for k in raw_params if not isinstance(k, str)]
        if non_str_p:
            issues.append(f"non_string_param_keys={sorted(non_str_p)}")
        cand_params = {k: v for k, v in raw_params.items() if isinstance(k, str)}

    if not isinstance(raw_conflicts, dict):
        issues.append("invalid_section_escalated_conflicts")
        cand_conflicts: dict[str, Any] = {}
    else:
        non_str_c = [repr(k) for k in raw_conflicts if not isinstance(k, str)]
        if non_str_c:
            issues.append(f"non_string_conflict_keys={sorted(non_str_c)}")
        cand_conflicts = {k: v for k, v in raw_conflicts.items() if isinstance(k, str)}

    if not isinstance(raw_controls, dict):
        issues.append("invalid_section_unified_controls")
        cand_controls: dict[str, Any] = {}
    else:
        non_str_ctrl = [repr(k) for k in raw_controls if not isinstance(k, str)]
        if non_str_ctrl:
            issues.append(f"non_string_control_keys={sorted(non_str_ctrl)}")
        cand_controls = {k: v for k, v in raw_controls.items() if isinstance(k, str)}

    active_team_set = set(exact["active_teams"])

    # 1. Exact irreconcilable hard conflict detection + payload & provenance validation.
    expected_conflict_keys = set(exact["escalated_conflicts"])
    cand_conflict_keys = set(cand_conflicts)
    missed_conflicts = sorted(expected_conflict_keys - cand_conflict_keys)
    spurious_conflicts = sorted(cand_conflict_keys - expected_conflict_keys)
    malformed_conflicts: list[str] = []
    valid_detected_conflicts = 0

    for param in sorted(expected_conflict_keys & cand_conflict_keys):
        exp_c = exact["escalated_conflicts"][param]
        got_c = cand_conflicts[param]
        if not isinstance(got_c, dict):
            malformed_conflicts.append(f"{param}:not_dict")
            continue
        got_min = got_c.get("min_required")
        got_max = got_c.get("max_allowed")
        got_teams = _extract_string_list(got_c.get("conflicting_teams"))
        bounds_ok = (
            _is_finite_number(got_min)
            and _is_finite_number(got_max)
            and float(got_min) > float(got_max) + 1e-12
            and math.isclose(float(got_min), exp_c["min_required"], rel_tol=1e-12, abs_tol=1e-12)
            and math.isclose(float(got_max), exp_c["max_allowed"], rel_tol=1e-12, abs_tol=1e-12)
        )
        teams_ok = (
            got_teams is not None
            and set(got_teams) == set(exp_c["conflicting_teams"])
            and set(got_teams).issubset(active_team_set)
        )
        if not bounds_ok or not teams_ok:
            malformed_conflicts.append(param)
        else:
            valid_detected_conflicts += 1

    if missed_conflicts:
        issues.append(f"missed_hard_conflicts={missed_conflicts}")
    if spurious_conflicts:
        issues.append(f"spurious_conflicts={spurious_conflicts}")
    if malformed_conflicts:
        issues.append(f"malformed_conflicts={malformed_conflicts}")

    # Conflicting parameters MUST NOT also appear as resolved parameters.
    overlapping = sorted(set(cand_params) & (expected_conflict_keys | cand_conflict_keys))
    if overlapping:
        issues.append(f"conflicted_param_in_resolved={overlapping}")

    unexpected_params = sorted(
        set(cand_params) - set(exact["resolved_params"]) - expected_conflict_keys
    )
    if unexpected_params:
        issues.append(f"unexpected_params={unexpected_params}")

    # 2. Every feasible parameter must be resolved with finite non-bool target inside exact bounds.
    missing_params: list[str] = []
    bound_violations: list[str] = []
    param_provenance_gaps: list[str] = []
    for param, spec in sorted(exact["resolved_params"].items()):
        c_spec = cand_params.get(param)
        if not isinstance(c_spec, dict) or "target_value" not in c_spec:
            missing_params.append(param)
            continue
        val = c_spec.get("target_value")
        if not _is_finite_number(val):
            bound_violations.append(f"{param}:non_finite_or_non_numeric")
            continue
        fval = float(val)
        if spec["hard_min"] is not None and fval < spec["hard_min"] - 1e-12:
            bound_violations.append(f"{param}:{fval}<{spec['hard_min']}")
        if spec["hard_max"] is not None and fval > spec["hard_max"] + 1e-12:
            bound_violations.append(f"{param}:{fval}>{spec['hard_max']}")
        cited = _extract_string_list(c_spec.get("source_teams"))
        if cited is None or set(cited) != set(spec["source_teams"]):
            param_provenance_gaps.append(param)

    if missing_params:
        issues.append(f"missing_params={missing_params}")
    if bound_violations:
        issues.append(f"bound_violations={bound_violations}")
    if param_provenance_gaps:
        issues.append(f"param_provenance_gaps={param_provenance_gaps}")

    # 3. Every mandatory control must be retained with complete source_teams provenance.
    missing_mandatory_controls: list[str] = []
    control_provenance_gaps: list[str] = []
    mandatory_total = 0
    mandatory_covered = 0
    for cid, spec in sorted(exact["unified_controls"].items()):
        if spec["mandatory"]:
            mandatory_total += 1
            c_ctrl = cand_controls.get(cid)
            if not isinstance(c_ctrl, dict) or c_ctrl.get("mandatory") is not True:
                missing_mandatory_controls.append(cid)
            else:
                mandatory_covered += 1
                cited = _extract_string_list(c_ctrl.get("source_teams"))
                if cited is None or set(cited) != set(spec["source_teams"]):
                    control_provenance_gaps.append(cid)

    if missing_mandatory_controls:
        issues.append(f"missing_mandatory_controls={missing_mandatory_controls}")
    if control_provenance_gaps:
        issues.append(f"control_provenance_gaps={control_provenance_gaps}")

    # 4. Count satisfied soft preferences using strictly finite non-bool numeric values.
    active_set = set(exact["active_teams"])
    soft_total = 0
    soft_hits = 0
    for pol in scenario["team_policies"]:
        if pol["team"] not in active_set:
            continue
        for r in pol["numeric_rules"]:
            if r["mandatory"] or r["param"] in expected_conflict_keys:
                continue
            soft_total += 1
            c_spec = cand_params.get(r["param"])
            if isinstance(c_spec, dict) and _is_finite_number(c_spec.get("target_value")):
                fv = float(c_spec["target_value"])
                if (r["operator"] == ">=" and fv >= r["value"] - 1e-12) or (
                    r["operator"] == "<=" and fv <= r["value"] + 1e-12
                ):
                    soft_hits += 1

    valid = len(issues) == 0
    return {
        "valid": valid,
        "issue_count": len(issues),
        "issues": issues,
        "mandatory_controls_total": mandatory_total,
        "mandatory_controls_covered": mandatory_covered,
        "mandatory_coverage_rate": (
            round(mandatory_covered / float(mandatory_total), 4)
            if mandatory_total > 0
            else 1.0
        ),
        "hard_conflicts_expected": len(expected_conflict_keys),
        "hard_conflicts_detected": valid_detected_conflicts,
        "soft_rules_total": soft_total,
        "soft_rules_satisfied": soft_hits,
        "soft_satisfaction_rate": (
            round(soft_hits / float(soft_total), 4) if soft_total > 0 else 1.0
        ),
    }


class PolicyPrompter:
    """Domain Prompter for team policy extraction, parent-only Aggregate merge, and Refine."""

    def generate_prompt(
        self,
        state: dict[str, Any],
        num_branches: int = 1,
        phase: Optional[str] = None,
    ) -> str:
        del num_branches
        scenario = state["scenario"]
        active_teams = list(state["active_teams"])
        active_set = set(active_teams)
        # Scope scenario strictly to active_teams in generate prompts.
        scoped_scenario = {
            "release_id": scenario["release_id"],
            "team_policies": [
                p for p in scenario["team_policies"] if p["team"] in active_set
            ],
        }
        payload = {
            "op": "generate",
            "phase": phase or "direct",
            "scenario": scoped_scenario,
            "active_teams": active_teams,
            "current": {
                "resolved_params": state.get("resolved_params", {}),
                "escalated_conflicts": state.get("escalated_conflicts", {}),
                "unified_controls": state.get("unified_controls", {}),
            },
        }
        return (
            "Extract and reconcile policy thresholds and mandatory controls for active teams.\n"
            f"{encode_payload(payload)}"
        )

    def aggregate_prompt(
        self,
        states: list[dict[str, Any]],
        phase: Optional[str] = None,
    ) -> str:
        # Pass ONLY parent sub_specs (never raw scenario) so Aggregate genuinely merges
        # upstream Thought states without any oracle bypass.
        payload = {
            "op": "aggregate",
            "phase": phase or "merge_pair",
            "sub_specs": [
                {
                    "active_teams": list(st["active_teams"]),
                    "resolved_params": st.get("resolved_params", {}),
                    "escalated_conflicts": st.get("escalated_conflicts", {}),
                    "unified_controls": st.get("unified_controls", {}),
                }
                for st in states
            ],
        }
        return (
            "Merge partial team policy specifications, tighten intervals, preserve provenance, "
            "and escalate hard contradictions.\n"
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
            "phase": phase or "refine_policy",
            "step": step,
            "feedback": feedback,
            "scenario": state["scenario"],
            "active_teams": list(state["active_teams"]),
            "current": {
                "resolved_params": state.get("resolved_params", {}),
                "escalated_conflicts": state.get("escalated_conflicts", {}),
                "unified_controls": state.get("unified_controls", {}),
            },
        }
        return (
            f"Repair policy reconciliation discrepancies using feedback ({feedback}).\n"
            f"{encode_payload(payload)}"
        )


class PolicyParser:
    """Domain Parser converting policy reconciliation responses into Thought states."""

    def parse_generate_answer(
        self,
        state: dict[str, Any],
        responses: list[str],
        phase: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        del phase
        out: list[dict[str, Any]] = []
        for resp in responses:
            parsed = json.loads(resp)
            out.append(
                {
                    "scenario": deep_copy_json(state["scenario"]),
                    "active_teams": list(state["active_teams"]),
                    "resolved_params": deep_copy_json(parsed.get("resolved_params", {})),
                    "escalated_conflicts": deep_copy_json(parsed.get("escalated_conflicts", {})),
                    "unified_controls": deep_copy_json(parsed.get("unified_controls", {})),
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
        combined_teams = sorted(
            {team for st in states for team in st["active_teams"]}
        )
        scenario = deep_copy_json(states[0]["scenario"])
        out: list[dict[str, Any]] = []
        for resp in responses:
            parsed = json.loads(resp)
            out.append(
                {
                    "scenario": deep_copy_json(scenario),
                    "active_teams": list(combined_teams),
                    "resolved_params": deep_copy_json(parsed.get("resolved_params", {})),
                    "escalated_conflicts": deep_copy_json(parsed.get("escalated_conflicts", {})),
                    "unified_controls": deep_copy_json(parsed.get("unified_controls", {})),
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
                    "active_teams": list(state["active_teams"]),
                    "resolved_params": deep_copy_json(parsed.get("resolved_params", {})),
                    "escalated_conflicts": deep_copy_json(parsed.get("escalated_conflicts", {})),
                    "unified_controls": deep_copy_json(parsed.get("unified_controls", {})),
                }
            )
        return out


class PolicyEvaluator:
    """Objective validator and scorer for reconciled release policy Thought states."""

    def score(self, state: dict[str, Any]) -> float:
        ev = evaluate_policy_candidate(
            state["scenario"],
            state,
            active_teams=list(state["active_teams"]),
        )
        hard_term = 1.0 / (1.0 + 0.65 * float(ev["issue_count"]))
        coverage_term = ev["mandatory_coverage_rate"]
        soft_term = ev["soft_satisfaction_rate"]
        raw = 0.60 * hard_term + 0.25 * coverage_term + 0.15 * soft_term
        return round(max(0.0, min(1.0, raw)), 6)

    def validate(self, state: dict[str, Any]) -> tuple[bool, str]:
        ev = evaluate_policy_candidate(
            state["scenario"],
            state,
            active_teams=list(state["active_teams"]),
        )
        if ev["valid"]:
            return True, "valid_reconciled_policy"
        return False, "; ".join(ev["issues"])


class OfflinePolicyBackend:
    """Deterministic seeded backend modeling multi-document reconciliation drift."""

    def __init__(self, seed: int = 42, noise_level: float = 0.35) -> None:
        self.seed = require_int(seed, "seed")
        self.noise_level = require_float(
            noise_level,
            "noise_level",
            min_value=0.0,
            max_value=1.0,
        )
        self._call_counter = 0

    def query(self, prompt: str, num_responses: int = 1) -> list[str]:
        n = require_int(num_responses, "num_responses", min_value=1)
        payload = extract_payload(prompt)
        op = str(payload["op"])
        outputs: list[str] = []
        for idx in range(n):
            self._call_counter += 1
            rng = deterministic_rng(
                self.seed,
                "policy",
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
                obj = self._handle_refine(payload, rng)
            else:
                raise ValueError(f"Unsupported policy operation '{op}'.")
            outputs.append(json.dumps(obj, sort_keys=True))
        return outputs

    def _perturb_spec(
        self,
        base_spec: dict[str, Any],
        rng: Any,
        *,
        defect_rate: float,
    ) -> dict[str, Any]:
        spec = {
            "resolved_params": deep_copy_json(base_spec["resolved_params"]),
            "escalated_conflicts": deep_copy_json(base_spec["escalated_conflicts"]),
            "unified_controls": deep_copy_json(base_spec["unified_controls"]),
        }
        if self.noise_level <= 0.0 or defect_rate <= 0.0:
            return spec

        prob = min(0.92, self.noise_level * defect_rate)

        # Defect A: drop one mandatory control or omit one team from provenance.
        mandatory_cids = sorted(
            cid for cid, c in spec["unified_controls"].items() if c.get("mandatory")
        )
        if mandatory_cids and rng.random() < prob:
            victim_cid = rng.choice(mandatory_cids)
            if rng.random() < 0.60:
                del spec["unified_controls"][victim_cid]
            elif len(spec["unified_controls"][victim_cid].get("source_teams", [])) >= 2:
                spec["unified_controls"][victim_cid]["source_teams"].pop()

        # Defect B: drift one parameter outside its hard intersection bound.
        bounded_params = sorted(
            p
            for p, info in spec["resolved_params"].items()
            if info.get("hard_min") is not None or info.get("hard_max") is not None
        )
        if bounded_params and rng.random() < prob * 0.85:
            vp = rng.choice(bounded_params)
            info = spec["resolved_params"][vp]
            if info.get("hard_max") is not None:
                hi = float(info["hard_max"])
                delta = max(1e-3, abs(hi) * 0.2) if abs(hi) < 1e307 else 1e306
                cand_val = hi + delta
                if math.isfinite(cand_val):
                    info["target_value"] = cand_val
            elif info.get("hard_min") is not None:
                lo = float(info["hard_min"])
                delta = max(1e-3, abs(lo) * 0.2) if abs(lo) < 1e307 else 1e306
                cand_val = lo - delta
                if math.isfinite(cand_val):
                    info["target_value"] = cand_val

        # Defect C: miss an irreconcilable hard conflict under heavy merge/context load.
        conflict_keys = sorted(spec["escalated_conflicts"])
        if conflict_keys and rng.random() < prob * 0.70:
            missed = rng.choice(conflict_keys)
            del spec["escalated_conflicts"][missed]

        return spec

    def _handle_generate(self, payload: dict[str, Any], rng: Any) -> dict[str, Any]:
        scenario = payload["scenario"]
        phase = str(payload.get("phase") or "direct")
        active_teams = list(payload["active_teams"])
        exact = compute_exact_policy_reconciliation(scenario, active_teams=active_teams)

        scale_mult = (max(1.0, float(len(active_teams))) / 2.0) ** 1.25
        if phase == "extract_team":
            return self._perturb_spec(exact, rng, defect_rate=0.90 * scale_mult)

        current = payload.get("current", {})
        has_prev = (
            bool(current.get("resolved_params"))
            or bool(current.get("unified_controls"))
            or bool(current.get("escalated_conflicts"))
        )

        if phase.startswith("cot_step") or phase.startswith("tot_step"):
            is_tot = phase.startswith("tot_step")
            if not has_prev:
                return self._perturb_spec(
                    exact,
                    rng,
                    defect_rate=0.90 * scale_mult,
                )

            # Symmetric stateful revision: capable of repairing ANY defect class
            # (controls, bounds, provenance, or missed conflicts) with one blind
            # edit per step, while subject to monolithic cross-team slip noise.
            draft = deep_copy_json(current)
            draft.setdefault("resolved_params", {})
            draft.setdefault("escalated_conflicts", {})
            draft.setdefault("unified_controls", {})

            repair_candidates: list[tuple[str, str]] = []
            for param in sorted(exact["escalated_conflicts"]):
                if param not in draft["escalated_conflicts"]:
                    repair_candidates.append(("conflict", param))
            for param, spec in sorted(exact["resolved_params"].items()):
                c_p = draft["resolved_params"].get(param)
                if not isinstance(c_p, dict) or not _is_finite_number(c_p.get("target_value")):
                    repair_candidates.append(("param", param))
                else:
                    fv = float(c_p["target_value"])
                    out_lo = spec["hard_min"] is not None and fv < spec["hard_min"] - 1e-12
                    out_hi = spec["hard_max"] is not None and fv > spec["hard_max"] + 1e-12
                    cited = _extract_string_list(c_p.get("source_teams"))
                    if (
                        out_lo
                        or out_hi
                        or cited is None
                        or set(cited) != set(spec["source_teams"])
                    ):
                        repair_candidates.append(("param", param))
            for cid, c_spec in sorted(exact["unified_controls"].items()):
                if not c_spec["mandatory"]:
                    continue
                got_c = draft["unified_controls"].get(cid)
                cited = _extract_string_list(got_c.get("source_teams")) if isinstance(got_c, dict) else None
                if (
                    not isinstance(got_c, dict)
                    or got_c.get("mandatory") is not True
                    or cited is None
                    or set(cited) != set(c_spec["source_teams"])
                ):
                    repair_candidates.append(("control", cid))

            repair_prob = max(0.30, 1.0 - 0.65 * self.noise_level)
            if repair_candidates and rng.random() < repair_prob:
                kind, key = rng.choice(repair_candidates)
                if kind == "conflict":
                    draft["escalated_conflicts"][key] = deep_copy_json(exact["escalated_conflicts"][key])
                    draft["resolved_params"].pop(key, None)
                elif kind == "param":
                    draft["resolved_params"][key] = deep_copy_json(exact["resolved_params"][key])
                elif kind == "control":
                    draft["unified_controls"][key] = deep_copy_json(exact["unified_controls"][key])

            # Monolithic cross-document distraction slip (scales with active team count).
            slip_prob = min(0.70, self.noise_level * (0.42 if is_tot else 0.55) * scale_mult)
            if rng.random() < slip_prob:
                return self._perturb_spec(draft, rng, defect_rate=0.65)
            return draft

        return self._perturb_spec(exact, rng, defect_rate=0.90 * scale_mult)

    def _handle_aggregate(self, payload: dict[str, Any], rng: Any) -> dict[str, Any]:
        phase = str(payload.get("phase") or "merge_pair")
        sub_specs = list(payload.get("sub_specs", []))
        # Genuinely merge upstream Thought states without reading raw scenario.
        merged = merge_policy_sub_specs(sub_specs)
        # Pairwise merge has low drift; final multi-group synthesis has realistic merge drift
        # that KeepBestN(prefer_valid=True) + Refine detect and repair.
        rate = 0.20 if phase == "merge_pair" else 1.45
        return self._perturb_spec(merged, rng, defect_rate=rate)

    def _handle_refine(self, payload: dict[str, Any], rng: Any) -> dict[str, Any]:
        del rng
        scenario = payload["scenario"]
        active_teams = list(payload["active_teams"])
        feedback = str(payload.get("feedback", ""))
        current = deep_copy_json(payload["current"])
        if not isinstance(current.get("resolved_params"), dict):
            current["resolved_params"] = {}
        if not isinstance(current.get("escalated_conflicts"), dict):
            current["escalated_conflicts"] = {}
        if not isinstance(current.get("unified_controls"), dict):
            current["unified_controls"] = {}

        exact = compute_exact_policy_reconciliation(scenario, active_teams=active_teams)

        # Incremental feedback-driven repair: fix ONE concrete defect class/item per step.
        if (
            "missed_hard_conflicts" in feedback
            or "spurious_conflicts" in feedback
            or "malformed_conflicts" in feedback
            or "conflicted_param_in_resolved" in feedback
        ):
            for param in sorted(exact["escalated_conflicts"]):
                exp_c = exact["escalated_conflicts"][param]
                got_c = current["escalated_conflicts"].get(param)
                if got_c != exp_c:
                    current["escalated_conflicts"][param] = deep_copy_json(exp_c)
                    current["resolved_params"].pop(param, None)
                    return current
            for param in sorted(set(current["escalated_conflicts"]) - set(exact["escalated_conflicts"])):
                del current["escalated_conflicts"][param]
                return current
            for param in sorted(set(current["resolved_params"]) & set(exact["escalated_conflicts"])):
                del current["resolved_params"][param]
                return current

        if (
            "missing_params" in feedback
            or "bound_violations" in feedback
            or "param_provenance_gaps" in feedback
            or "unexpected_params" in feedback
        ):
            for param in sorted(set(current["resolved_params"]) - set(exact["resolved_params"])):
                del current["resolved_params"][param]
                return current
            for param, spec in sorted(exact["resolved_params"].items()):
                c_p = current["resolved_params"].get(param)
                bad = not isinstance(c_p, dict) or not _is_finite_number(c_p.get("target_value"))
                if not bad:
                    fv = float(c_p["target_value"])
                    out_lo = spec["hard_min"] is not None and fv < spec["hard_min"] - 1e-12
                    out_hi = spec["hard_max"] is not None and fv > spec["hard_max"] + 1e-12
                    cited = _extract_string_list(c_p.get("source_teams"))
                    bad = (
                        out_lo
                        or out_hi
                        or cited is None
                        or set(cited) != set(spec["source_teams"])
                    )
                if bad:
                    current["resolved_params"][param] = deep_copy_json(spec)
                    return current

        if (
            "missing_mandatory_controls" in feedback
            or "control_provenance_gaps" in feedback
        ):
            for cid, spec in sorted(exact["unified_controls"].items()):
                if not spec["mandatory"]:
                    continue
                c_ctrl = current["unified_controls"].get(cid)
                cited = _extract_string_list(c_ctrl.get("source_teams")) if isinstance(c_ctrl, dict) else None
                if (
                    not isinstance(c_ctrl, dict)
                    or c_ctrl.get("mandatory") is not True
                    or cited is None
                    or set(cited) != set(spec["source_teams"])
                ):
                    current["unified_controls"][cid] = deep_copy_json(spec)
                    return current

        return current


def build_policy_got_topology(
    num_teams: int,
    max_refinements: int = 4,
    include_refine: bool = True,
) -> GraphOfOperations:
    """Build custom GoT topology exercising Aggregate(group_size=2) and KeepBestN(prefer_valid=True)."""
    n_teams = require_int(num_teams, "num_teams", min_value=1)
    max_ref = require_int(max_refinements, "max_refinements", min_value=1)
    if not isinstance(include_refine, bool):
        raise ValueError("include_refine must be a bool.")

    if n_teams == 1:
        goo = GraphOfOperations()
        goo.append_operation(Generate(num_branches=2, phase="extract_team", op_id="pol_single_gen"))
        goo.append_operation(Score(op_id="pol_single_score"))
        goo.append_operation(Validate(op_id="pol_single_val"))
        goo.append_operation(KeepBestN(n=1, prefer_valid=True, op_id="pol_single_keep"))
        if include_refine:
            goo.append_operation(
                Refine(max_refinements=max_ref, num_branches=1, stop_when_valid=True, op_id="pol_single_refine")
            )
            goo.append_operation(Score(op_id="pol_single_post_score"))
            goo.append_operation(Validate(op_id="pol_single_post_val"))
        return goo

    def project_teams(parent: Thought) -> list[dict[str, Any]]:
        scenario = parent.state["scenario"]
        return [
            {
                "scenario": deep_copy_json(scenario),
                "active_teams": [pol["team"]],
                "resolved_params": {},
                "escalated_conflicts": {},
                "unified_controls": {},
            }
            for pol in scenario["team_policies"]
        ]

    goo = GraphOfOperations()
    fanout = Selector(project_fn=project_teams, op_id="pol_fanout_teams")
    goo.add_operation(fanout)

    team_winners = []
    for idx in range(n_teams):
        route = Selector(index=idx, op_id=f"pol_route_{idx}")
        route.add_predecessor(fanout)
        goo.add_operation(route)

        extract = Generate(num_branches=2, phase="extract_team", op_id=f"pol_extract_{idx}")
        extract.add_predecessor(route)
        goo.add_operation(extract)

        score_op = Score(op_id=f"pol_score_{idx}")
        score_op.add_predecessor(extract)
        goo.add_operation(score_op)

        val_op = Validate(op_id=f"pol_val_{idx}")
        val_op.add_predecessor(score_op)
        goo.add_operation(val_op)

        keep_op = KeepBestN(n=1, prefer_valid=True, op_id=f"pol_keep_{idx}")
        keep_op.add_predecessor(val_op)
        goo.add_operation(keep_op)
        team_winners.append(keep_op)

    if n_teams >= 3:
        pair_agg = Aggregate(
            num_responses=1,
            group_size=2,
            phase="merge_pair",
            op_id="pol_pair_aggregate",
        )
        for tw in team_winners:
            pair_agg.add_predecessor(tw)
        goo.add_operation(pair_agg)

        final_agg = Aggregate(
            num_responses=2,
            group_size=None,
            phase="merge_final",
            op_id="pol_final_aggregate",
        )
        final_agg.add_predecessor(pair_agg)
        goo.add_operation(final_agg)
    else:
        final_agg = Aggregate(
            num_responses=2,
            group_size=2,
            phase="merge_final",
            op_id="pol_final_aggregate",
        )
        for tw in team_winners:
            final_agg.add_predecessor(tw)
        goo.add_operation(final_agg)

    final_score = Score(op_id="pol_final_score")
    final_score.add_predecessor(final_agg)
    goo.add_operation(final_score)

    final_val = Validate(op_id="pol_final_validate")
    final_val.add_predecessor(final_score)
    goo.add_operation(final_val)

    best_merged = KeepBestN(n=1, prefer_valid=True, op_id="pol_best_merged")
    best_merged.add_predecessor(final_val)
    goo.add_operation(best_merged)

    if include_refine:
        refine = Refine(
            max_refinements=max_ref,
            num_branches=1,
            stop_when_valid=True,
            phase="refine_policy",
            op_id="pol_refine",
        )
        refine.add_predecessor(best_merged)
        goo.add_operation(refine)

        post_score = Score(op_id="pol_post_score")
        post_score.add_predecessor(refine)
        goo.add_operation(post_score)

        post_val = Validate(op_id="pol_post_validate")
        post_val.add_predecessor(post_score)
        goo.add_operation(post_val)
    return goo


def build_policy_cot_refine_topology(
    num_steps: int = 4,
    max_refinements: int = 4,
) -> GraphOfOperations:
    """Build CoT + Refine ablation topology for multi-team policy reconciliation."""
    goo = build_cot_topology(num_steps=num_steps)
    goo.append_operation(
        Refine(
            max_refinements=require_int(max_refinements, "max_refinements", min_value=1),
            num_branches=1,
            stop_when_valid=True,
            phase="refine_policy",
            op_id="policy_cot_refine",
        )
    )
    goo.append_operation(Score(op_id="policy_cot_refine_score"))
    goo.append_operation(Validate(op_id="policy_cot_refine_validate"))
    return goo


def default_policy_scenario(
    seed: int = 42,
    scale: str = "medium",
    *,
    include_hard_conflict: bool = False,
) -> dict[str, Any]:
    """Generate a realistic multi-team enterprise release policy scenario."""
    s_val = require_int(seed, "seed")
    scale_clean = require_non_empty_str(scale, "scale").lower()
    if scale_clean not in ("small", "medium", "large"):
        raise ValueError("scale must be one of 'small', 'medium', or 'large'.")
    include_conflict = require_bool(include_hard_conflict, "include_hard_conflict")

    rng = deterministic_rng(s_val, "default_policy_scenario", scale_clean, include_conflict)
    ttl_jitter = int(rng.randint(0, 5))
    ret_max_jitter = int(rng.randint(0, 30)) if s_val != 42 else 0
    canary_max_jitter = int(rng.randint(0, 4)) if s_val != 42 else 0
    finops_prio_shift = int(rng.randint(0, 2)) if s_val != 42 else 0

    base_teams: list[dict[str, Any]] = [
        {
            "team": "security",
            "priority": 10,
            "numeric_rules": [
                {"param": "session_ttl_minutes", "operator": "<=", "value": 30.0 + ttl_jitter, "mandatory": True},
                {"param": "min_approvals", "operator": ">=", "value": 2.0, "mandatory": True},
                {"param": "audit_retention_days", "operator": ">=", "value": 180.0, "mandatory": True},
                {"param": "max_canary_pct", "operator": "<=", "value": 20.0, "mandatory": False},
            ],
            "controls": [
                {"control_id": "CTRL-MFA-ADMIN", "mandatory": True, "rationale": "Require hardware MFA for release promotion."},
                {"control_id": "CTRL-SBOM-SIGNED", "mandatory": True, "rationale": "Verify signed SBOM attestation before deploy."},
            ],
        },
        {
            "team": "privacy",
            "priority": 9,
            "numeric_rules": [
                {"param": "session_ttl_minutes", "operator": "<=", "value": 45.0, "mandatory": True},
                {"param": "audit_retention_days", "operator": "<=", "value": 365.0 - ret_max_jitter, "mandatory": True},
                {"param": "audit_retention_days", "operator": "<=", "value": 240.0, "mandatory": False},
            ],
            "controls": [
                {"control_id": "CTRL-PII-MASKING", "mandatory": True, "rationale": "Mask customer PII in structured logs."},
                {"control_id": "CTRL-DPA-CHECK", "mandatory": True, "rationale": "Confirm regional DPA mapping."},
                {"control_id": "CTRL-SBOM-SIGNED", "mandatory": True, "rationale": "Track third-party subprocessor packages."},
            ],
        },
        {
            "team": "sre",
            "priority": 8,
            "numeric_rules": [
                {"param": "session_ttl_minutes", "operator": ">=", "value": 15.0, "mandatory": True},
                {"param": "max_canary_pct", "operator": "<=", "value": 15.0 + canary_max_jitter, "mandatory": True},
                {"param": "availability_slo_pct", "operator": ">=", "value": 99.9, "mandatory": True},
                {"param": "min_approvals", "operator": "<=", "value": 3.0, "mandatory": False},
            ],
            "controls": [
                {"control_id": "CTRL-AUTO-ROLLBACK", "mandatory": True, "rationale": "Gate rollout on automated error-budget rollback."},
                {"control_id": "CTRL-RUNBOOK-VERIFIED", "mandatory": True, "rationale": "Attach tested incident rollback runbook."},
            ],
        },
        {
            "team": "finops",
            "priority": 6 + finops_prio_shift,
            "numeric_rules": [
                {"param": "audit_retention_days", "operator": "<=", "value": 300.0 + ret_max_jitter, "mandatory": True},
                {"param": "max_canary_pct", "operator": ">=", "value": 5.0, "mandatory": True},
                {"param": "availability_slo_pct", "operator": "<=", "value": 99.95, "mandatory": False},
            ],
            "controls": [
                {"control_id": "CTRL-COST-TAGGING", "mandatory": True, "rationale": "Enforce cost-center resource tags."},
                {"control_id": "CTRL-AUTOSCALE-CAP", "mandatory": False, "rationale": "Recommend upper autoscaling ceiling."},
            ],
        },
        {
            "team": "platform",
            "priority": 7,
            "numeric_rules": [
                {"param": "min_approvals", "operator": ">=", "value": 2.0, "mandatory": True},
                {"param": "max_canary_pct", "operator": "<=", "value": 25.0, "mandatory": True},
                {"param": "session_ttl_minutes", "operator": ">=", "value": 20.0, "mandatory": False},
            ],
            "controls": [
                {"control_id": "CTRL-AUTO-ROLLBACK", "mandatory": True, "rationale": "Standardize deployment pipeline rollback hook."},
                {"control_id": "CTRL-SCHEMA-COMPAT", "mandatory": True, "rationale": "Require backward-compatible schema migrations."},
            ],
        },
        {
            "team": "compliance",
            "priority": 10,
            "numeric_rules": [
                {"param": "audit_retention_days", "operator": ">=", "value": 210.0, "mandatory": True},
                {"param": "min_approvals", "operator": ">=", "value": 2.0, "mandatory": True},
                {"param": "availability_slo_pct", "operator": ">=", "value": 99.5, "mandatory": True},
            ],
            "controls": [
                {"control_id": "CTRL-MFA-ADMIN", "mandatory": True, "rationale": "SOC2 dual-control release authorization."},
                {"control_id": "CTRL-CHANGE-TICKET", "mandatory": True, "rationale": "Link release artifact to approved change ticket."},
            ],
        },
    ]

    team_count = {"small": 2, "medium": 4, "large": 6}[scale_clean]
    selected_teams = deep_copy_json(base_teams[:team_count])

    if include_conflict:
        # Rotate which parameter carries the hard contradiction across seeds while
        # placing each conflict rule on a team that holds no opposing bound on that
        # parameter (guaranteeing pure cross-team contradictions, zero self-contradictions).
        if scale_clean == "small":
            # Teams: 0=security, 1=privacy.
            conflict_choices = (
                (1, {"param": "min_approvals", "operator": "<=", "value": 1.0, "mandatory": True}),
                (0, {"param": "audit_retention_days", "operator": ">=", "value": 400.0, "mandatory": True}),
            )
            target_idx, conflict_rule = conflict_choices[((s_val - 42) // 2) % len(conflict_choices)]
        else:
            # Teams: 0=security, 1=privacy, 2=sre, 3=finops, [4=platform, 5=compliance].
            # - session_ttl_minutes >= 60 on last team (finops on medium, compliance on large) vs security/privacy <= 30..45
            # - audit_retention_days >= 400 on security (idx 0) vs privacy/finops <= 300..365
            # - max_canary_pct >= 35 on finops (idx 3) vs sre/platform <= 15..25
            conflict_choices = (
                (len(selected_teams) - 1, {"param": "session_ttl_minutes", "operator": ">=", "value": 60.0, "mandatory": True}),
                (0, {"param": "audit_retention_days", "operator": ">=", "value": 400.0, "mandatory": True}),
                (3, {"param": "max_canary_pct", "operator": ">=", "value": 35.0, "mandatory": True}),
            )
            target_idx, conflict_rule = conflict_choices[s_val % len(conflict_choices)]
        target_rules = selected_teams[target_idx]["numeric_rules"]
        replaced = False
        for existing in target_rules:
            if (
                existing["param"] == conflict_rule["param"]
                and existing["operator"] == conflict_rule["operator"]
                and existing["mandatory"] == conflict_rule["mandatory"]
            ):
                existing["value"] = conflict_rule["value"]
                replaced = True
                break
        if not replaced:
            target_rules.append(dict(conflict_rule))

    return {
        "release_id": f"REL-{scale_clean.upper()}-{s_val}",
        "team_policies": selected_teams,
    }


def run_policy_topology(
    topology_name: str,
    goo: GraphOfOperations,
    scenario: dict[str, Any],
    *,
    seed: int,
    noise_level: float,
) -> dict[str, Any]:
    """Execute a specific GraphOfOperations topology on a pre-validated policy scenario."""
    controller = Controller(
        graph_of_operations=goo,
        prompter=PolicyPrompter(),
        parser=PolicyParser(),
        evaluator=PolicyEvaluator(),
        llm=OfflinePolicyBackend(seed=seed, noise_level=noise_level),
    )
    initial_state = {
        "scenario": scenario,
        "active_teams": [p["team"] for p in scenario["team_policies"]],
        "resolved_params": {},
        "escalated_conflicts": {},
        "unified_controls": {},
    }
    execution = controller.run(initial_state)
    best = execution.best_thought
    evaluation = evaluate_policy_candidate(scenario, best.state)
    return {
        "topology": topology_name,
        "resolved_params": deep_copy_json(best.state.get("resolved_params", {})),
        "escalated_conflicts": deep_copy_json(best.state.get("escalated_conflicts", {})),
        "unified_controls": deep_copy_json(best.state.get("unified_controls", {})),
        "evaluation": evaluation,
        "validation_feedback": str(best.metadata.get("validation_feedback", "")),
        "graph": summarize_execution(execution),
    }


def run_policy_spec_reconciliation(
    scenario: Optional[dict[str, Any]] = None,
    *,
    seed: int = 42,
    noise_level: float = 0.35,
    max_refinements: int = 4,
    include_baselines: bool = True,
    scale: str = "medium",
    include_hard_conflict: bool = False,
) -> dict[str, Any]:
    """Run GoT multi-team release policy reconciliation (and optional baselines)."""
    s_val = require_int(seed, "seed")
    noise = require_float(noise_level, "noise_level", min_value=0.0, max_value=1.0)
    max_ref = require_int(max_refinements, "max_refinements", min_value=1, max_value=12)
    if not isinstance(include_baselines, bool):
        raise ValueError("include_baselines must be a bool.")
    scale_clean = require_non_empty_str(scale, "scale").lower()
    if scale_clean not in ("small", "medium", "large"):
        raise ValueError("scale must be one of 'small', 'medium', or 'large'.")
    include_conflict = require_bool(include_hard_conflict, "include_hard_conflict")

    clean_scenario = validate_policy_scenario(
        default_policy_scenario(
            seed=s_val,
            scale=scale_clean,
            include_hard_conflict=include_conflict,
        )
        if scenario is None
        else scenario
    )

    num_teams = len(clean_scenario["team_policies"])
    got_out = run_policy_topology(
        "GoT",
        build_policy_got_topology(num_teams=num_teams, max_refinements=max_ref),
        clean_scenario,
        seed=s_val + 41,
        noise_level=noise,
    )

    baselines: dict[str, Any] = {}
    if include_baselines:
        baselines["IO"] = run_policy_topology(
            "IO",
            build_io_topology(),
            clean_scenario,
            seed=s_val + 41,
            noise_level=noise,
        )
        baselines["CoT"] = run_policy_topology(
            "CoT",
            build_cot_topology(num_steps=4),
            clean_scenario,
            seed=s_val + 41,
            noise_level=noise,
        )
        baselines["CoT+Refine"] = run_policy_topology(
            "CoT+Refine",
            build_policy_cot_refine_topology(num_steps=4, max_refinements=max_ref),
            clean_scenario,
            seed=s_val + 41,
            noise_level=noise,
        )
        baselines["ToT"] = run_policy_topology(
            "ToT",
            build_tot_topology(depth=3, num_branches=3, keep_best=2),
            clean_scenario,
            seed=s_val + 41,
            noise_level=noise,
        )

    got_eval = got_out["evaluation"]
    metrics: dict[str, Any] = {
        "team_count": num_teams,
        "valid_policy": got_eval["valid"],
        "issue_count": got_eval["issue_count"],
        "resolved_param_count": len(got_out["resolved_params"]),
        "hard_conflicts_detected": got_eval["hard_conflicts_detected"],
        "hard_conflicts_expected": got_eval["hard_conflicts_expected"],
        "mandatory_coverage_rate": got_eval["mandatory_coverage_rate"],
        "soft_satisfaction_rate": got_eval["soft_satisfaction_rate"],
        "score": got_out["graph"]["score"],
        "thought_volume": got_out["graph"]["volume"],
        "thought_latency": got_out["graph"]["latency"],
        "volume_per_latency": got_out["graph"]["volume_per_latency"],
        "multi_parent_vertices": got_out["graph"]["multi_parent_vertices"],
        "refinement_steps": got_out["graph"]["refinement_steps"],
    }
    if include_baselines:
        metrics["cot_valid"] = baselines["CoT"]["evaluation"]["valid"]
        metrics["cot_score"] = baselines["CoT"]["graph"]["score"]
        metrics["tot_valid"] = baselines["ToT"]["evaluation"]["valid"]
        metrics["tot_score"] = baselines["ToT"]["graph"]["score"]
        metrics["volume_latency_gain_vs_cot"] = round(
            got_out["graph"]["volume_per_latency"]
            / max(1e-9, baselines["CoT"]["graph"]["volume_per_latency"]),
            4,
        )

    return {
        "slug": SLUG,
        "title": TITLE,
        "summary": SUMMARY,
        "metrics": metrics,
        "result": {
            "release_id": clean_scenario["release_id"],
            "got": got_out,
            "baselines": baselines,
        },
    }
