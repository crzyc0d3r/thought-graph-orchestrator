"""Use Case 1: Multi-Signal Production Incident RCA & Remediation Synthesis.

Models an SRE incident response workflow where three heterogeneous telemetry
streams (metric anomalies, error logs, and recent deployments) each exhibit a
different #1 single-stream decoy. A custom Graph of Operations fans out scoped
specialist analyst branches via ``Selector``, merges their rankings through a
3-parent ``Aggregate`` vertex to triangulate the only cross-stream corroborated
root cause, and repairs SLA/dependency/verification runbook violations via
``Validate`` and iterative ``Refine`` loops inside ``GraphReasoningState``.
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
    require_float,
    require_int,
    require_mapping,
    require_non_empty_str,
    require_sequence,
    summarize_execution,
)

SLUG = "incident_rca_synthesis"
TITLE = "Multi-Signal Production Incident RCA & Remediation Synthesis"
SUMMARY = (
    "Triangulates production incident root causes across metrics, error logs, "
    "and deployment timelines using 3-branch specialist GoT fan-out, multi-parent "
    "Aggregate synthesis, and Validate-Refine runbook repair."
)

STREAMS: tuple[str, ...] = ("metrics", "logs", "deployments")
VERIFY_STEP_MINUTES = 1.0


def _check_service_dag(services_by_id: dict[str, dict[str, Any]]) -> None:
    """Verify service dependency graph has no cycles."""
    in_degree: dict[str, int] = {sid: 0 for sid in services_by_id}
    dependents: dict[str, list[str]] = {sid: [] for sid in services_by_id}
    for sid, svc in services_by_id.items():
        for dep in svc["dependencies"]:
            in_degree[sid] += 1
            dependents[dep].append(sid)

    ready = sorted(sid for sid, deg in in_degree.items() if deg == 0)
    visited = 0
    cursor = 0
    while cursor < len(ready):
        cur = ready[cursor]
        cursor += 1
        visited += 1
        for nxt in sorted(dependents[cur]):
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                ready.append(nxt)

    if visited != len(services_by_id):
        raise ValueError("Service dependency graph contains a cycle.")


def validate_incident_scenario(scenario: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize an incident RCA scenario into a detached clean copy."""
    raw = require_mapping(scenario, "scenario")
    incident_id = require_non_empty_str(raw.get("incident_id"), "incident_id")
    sla_budget = require_float(
        raw.get("sla_budget_minutes"),
        "sla_budget_minutes",
        strictly_positive=True,
    )
    max_risk = require_float(
        raw.get("max_rollback_risk"),
        "max_rollback_risk",
        min_value=0.0,
        max_value=1.0,
        strictly_positive=True,
    )

    raw_services = require_sequence(raw.get("services"), "services", min_len=1)
    services: list[dict[str, Any]] = []
    seen_service_ids: set[str] = set()
    raw_deps: dict[str, list[str]] = {}

    for idx, entry in enumerate(raw_services):
        svc = require_mapping(entry, f"services[{idx}]")
        sid = require_non_empty_str(svc.get("id"), f"services[{idx}].id")
        if sid in seen_service_ids:
            raise ValueError(f"Duplicate service id '{sid}'.")
        seen_service_ids.add(sid)

        tier = require_non_empty_str(svc.get("tier"), f"services[{idx}].tier")
        criticality = require_int(
            svc.get("criticality"),
            f"services[{idx}].criticality",
            min_value=1,
            max_value=5,
        )
        rollback_risk = require_float(
            svc.get("rollback_risk"),
            f"services[{idx}].rollback_risk",
            min_value=0.0,
            max_value=1.0,
        )
        mitigation_minutes = require_float(
            svc.get("mitigation_minutes"),
            f"services[{idx}].mitigation_minutes",
            strictly_positive=True,
        )
        deps_raw = require_sequence(
            svc.get("dependencies", []),
            f"services[{idx}].dependencies",
            min_len=0,
        )
        deps_clean: list[str] = []
        seen_deps: set[str] = set()
        for d_idx, dep in enumerate(deps_raw):
            dep_id = require_non_empty_str(dep, f"services[{idx}].dependencies[{d_idx}]")
            if dep_id == sid:
                raise ValueError(f"Service '{sid}' cannot depend on itself.")
            if dep_id not in seen_deps:
                seen_deps.add(dep_id)
                deps_clean.append(dep_id)

        raw_deps[sid] = deps_clean
        services.append(
            {
                "id": sid,
                "tier": tier,
                "criticality": criticality,
                "dependencies": deps_clean,
                "rollback_risk": rollback_risk,
                "mitigation_minutes": mitigation_minutes,
            }
        )

    for sid, deps in raw_deps.items():
        for dep in deps:
            if dep not in seen_service_ids:
                raise ValueError(
                    f"Service '{sid}' references unknown dependency '{dep}'."
                )

    services_by_id = {s["id"]: s for s in services}
    _check_service_dag(services_by_id)

    raw_metrics = require_sequence(
        raw.get("metric_anomalies", []),
        "metric_anomalies",
        min_len=0,
    )
    metric_anomalies: list[dict[str, Any]] = []
    seen_metric_ids: set[str] = set()
    for idx, entry in enumerate(raw_metrics):
        item = require_mapping(entry, f"metric_anomalies[{idx}]")
        mid = require_non_empty_str(item.get("id"), f"metric_anomalies[{idx}].id")
        if mid in seen_metric_ids:
            raise ValueError(f"Duplicate metric anomaly id '{mid}'.")
        seen_metric_ids.add(mid)
        svc_id = require_non_empty_str(item.get("service"), f"metric_anomalies[{idx}].service")
        if svc_id not in seen_service_ids:
            raise ValueError(f"Metric anomaly '{mid}' references unknown service '{svc_id}'.")
        metric_name = require_non_empty_str(item.get("metric"), f"metric_anomalies[{idx}].metric")
        z_score = require_float(
            item.get("z_score"),
            f"metric_anomalies[{idx}].z_score",
            strictly_positive=True,
        )
        onset_sec = require_int(
            item.get("onset_sec"),
            f"metric_anomalies[{idx}].onset_sec",
            min_value=0,
        )
        metric_anomalies.append(
            {
                "id": mid,
                "service": svc_id,
                "metric": metric_name,
                "z_score": z_score,
                "onset_sec": onset_sec,
            }
        )

    raw_logs = require_sequence(raw.get("error_logs", []), "error_logs", min_len=0)
    error_logs: list[dict[str, Any]] = []
    seen_log_ids: set[str] = set()
    for idx, entry in enumerate(raw_logs):
        item = require_mapping(entry, f"error_logs[{idx}]")
        lid = require_non_empty_str(item.get("id"), f"error_logs[{idx}].id")
        if lid in seen_log_ids:
            raise ValueError(f"Duplicate error log id '{lid}'.")
        seen_log_ids.add(lid)
        svc_id = require_non_empty_str(item.get("service"), f"error_logs[{idx}].service")
        if svc_id not in seen_service_ids:
            raise ValueError(f"Error log '{lid}' references unknown service '{svc_id}'.")
        signature = require_non_empty_str(item.get("signature"), f"error_logs[{idx}].signature")
        rate = require_float(
            item.get("rate_per_min"),
            f"error_logs[{idx}].rate_per_min",
            strictly_positive=True,
        )
        onset_sec = require_int(
            item.get("onset_sec"),
            f"error_logs[{idx}].onset_sec",
            min_value=0,
        )
        points_to_raw = item.get("points_to")
        points_to: Optional[str] = None
        if points_to_raw is not None:
            points_to = require_non_empty_str(points_to_raw, f"error_logs[{idx}].points_to")
            if points_to not in seen_service_ids:
                raise ValueError(
                    f"Error log '{lid}' points_to unknown service '{points_to}'."
                )
        error_logs.append(
            {
                "id": lid,
                "service": svc_id,
                "signature": signature,
                "rate_per_min": rate,
                "onset_sec": onset_sec,
                "points_to": points_to,
            }
        )

    raw_deploys = require_sequence(raw.get("deployments", []), "deployments", min_len=0)
    deployments: list[dict[str, Any]] = []
    seen_deploy_ids: set[str] = set()
    for idx, entry in enumerate(raw_deploys):
        item = require_mapping(entry, f"deployments[{idx}]")
        did = require_non_empty_str(item.get("id"), f"deployments[{idx}].id")
        if did in seen_deploy_ids:
            raise ValueError(f"Duplicate deployment id '{did}'.")
        seen_deploy_ids.add(did)
        svc_id = require_non_empty_str(item.get("service"), f"deployments[{idx}].service")
        if svc_id not in seen_service_ids:
            raise ValueError(f"Deployment '{did}' references unknown service '{svc_id}'.")
        change_type = require_non_empty_str(
            item.get("change_type"),
            f"deployments[{idx}].change_type",
        )
        deployed_sec = require_int(
            item.get("deployed_sec_before_onset"),
            f"deployments[{idx}].deployed_sec_before_onset",
            min_value=0,
        )
        blast_raw = require_sequence(
            item.get("blast_radius", []),
            f"deployments[{idx}].blast_radius",
            min_len=0,
        )
        blast_clean: list[str] = []
        seen_blast: set[str] = set()
        for b_idx, target in enumerate(blast_raw):
            t_id = require_non_empty_str(target, f"deployments[{idx}].blast_radius[{b_idx}]")
            if t_id not in seen_service_ids:
                raise ValueError(
                    f"Deployment '{did}' blast_radius references unknown service '{t_id}'."
                )
            if t_id not in seen_blast:
                seen_blast.add(t_id)
                blast_clean.append(t_id)
        risk_score = require_float(
            item.get("risk_score"),
            f"deployments[{idx}].risk_score",
            min_value=0.0,
            max_value=1.0,
        )
        deployments.append(
            {
                "id": did,
                "service": svc_id,
                "change_type": change_type,
                "deployed_sec_before_onset": deployed_sec,
                "blast_radius": blast_clean,
                "risk_score": risk_score,
            }
        )

    if not metric_anomalies and not error_logs and not deployments:
        raise ValueError(
            "Incident scenario must include at least one metric anomaly, error log, or deployment."
        )

    return {
        "incident_id": incident_id,
        "services": services,
        "metric_anomalies": metric_anomalies,
        "error_logs": error_logs,
        "deployments": deployments,
        "sla_budget_minutes": sla_budget,
        "max_rollback_risk": max_risk,
    }


def compute_downstream_map(services: list[dict[str, Any]]) -> dict[str, set[str]]:
    """Return mapping service_id -> transitive set of downstream dependents."""
    direct_dependents: dict[str, list[str]] = {s["id"]: [] for s in services}
    for svc in services:
        for dep in svc["dependencies"]:
            direct_dependents[dep].append(svc["id"])

    downstream: dict[str, set[str]] = {}
    for sid in sorted(direct_dependents):
        visited: set[str] = set()
        stack = list(direct_dependents[sid])
        while stack:
            cur = stack.pop()
            if cur not in visited:
                visited.add(cur)
                stack.extend(direct_dependents[cur])
        downstream[sid] = visited
    return downstream


def compute_stream_evidence(
    scenario: dict[str, Any],
    stream: str,
) -> dict[str, dict[str, Any]]:
    """Compute exact observable per-service evidence score and citations for one stream."""
    services = scenario["services"]
    service_ids = [s["id"] for s in services]
    downstream = compute_downstream_map(services)

    if stream == "metrics":
        anomalies = scenario["metric_anomalies"]
        if not anomalies:
            return {sid: {"score": 0.0, "citations": []} for sid in service_ids}
        min_onset = min(a["onset_sec"] for a in anomalies)
        max_onset = max(a["onset_sec"] for a in anomalies)
        onset_span = max(1, max_onset - min_onset)
        by_svc: dict[str, list[dict[str, Any]]] = {sid: [] for sid in service_ids}
        for a in anomalies:
            by_svc[a["service"]].append(a)

        raw_scores: dict[str, float] = {}
        citations: dict[str, list[str]] = {}
        for sid in service_ids:
            own = by_svc[sid]
            own_cites = [a["id"] for a in own]
            if not own:
                ds_anoms = [a for d in sorted(downstream[sid]) for a in by_svc[d]]
                raw_scores[sid] = min(0.20, 0.05 * len(ds_anoms))
                citations[sid] = [a["id"] for a in ds_anoms[:2]]
                continue
            earliest = min(a["onset_sec"] for a in own)
            max_z = max(a["z_score"] for a in own)
            earliness = 1.0 - float(earliest - min_onset) / float(onset_span)
            z_term = min(1.0, max_z / 9.0)
            later_ds = [
                d
                for d in sorted(downstream[sid])
                if any(a["onset_sec"] >= earliest for a in by_svc[d])
            ]
            cascade_term = min(1.0, len(later_ds) / max(1.0, float(min(3, len(service_ids) - 1))))
            raw_scores[sid] = 0.35 * z_term + 0.40 * earliness + 0.25 * cascade_term
            ds_cites = [
                a["id"]
                for d in later_ds
                for a in by_svc[d]
                if a["onset_sec"] >= earliest
            ]
            citations[sid] = list(dict.fromkeys(own_cites + ds_cites[:3]))

        peak = max(raw_scores.values(), default=0.0)
        return {
            sid: {
                "score": round(raw_scores[sid] / peak, 4) if peak > 0.0 else 0.0,
                "citations": citations[sid],
            }
            for sid in service_ids
        }

    if stream == "logs":
        logs = scenario["error_logs"]
        if not logs:
            return {sid: {"score": 0.0, "citations": []} for sid in service_ids}
        min_onset = min(lg["onset_sec"] for lg in logs)
        max_onset = max(lg["onset_sec"] for lg in logs)
        onset_span = max(1, max_onset - min_onset)

        raw_scores = {sid: 0.0 for sid in service_ids}
        citations = {sid: [] for sid in service_ids}
        for lg in logs:
            earliness = 1.0 - float(lg["onset_sec"] - min_onset) / float(onset_span)
            rate_term = min(1.0, math.log1p(lg["rate_per_min"]) / math.log1p(500.0))
            svc = lg["service"]
            if lg["points_to"] is not None:
                target = lg["points_to"]
                raw_scores[target] += 0.65 * rate_term + 0.35 * earliness
                citations[target].append(lg["id"])
                raw_scores[svc] += 0.12 * rate_term
                citations[svc].append(lg["id"])
            else:
                raw_scores[svc] += 0.55 * rate_term + 0.45 * earliness
                citations[svc].append(lg["id"])

        peak = max(raw_scores.values(), default=0.0)
        return {
            sid: {
                "score": round(raw_scores[sid] / peak, 4) if peak > 0.0 else 0.0,
                "citations": list(dict.fromkeys(citations[sid])),
            }
            for sid in service_ids
        }

    if stream == "deployments":
        deploys = scenario["deployments"]
        if not deploys:
            return {sid: {"score": 0.0, "citations": []} for sid in service_ids}

        raw_scores = {sid: 0.0 for sid in service_ids}
        citations = {sid: [] for sid in service_ids}
        for dep in deploys:
            recency = 1.0 / (1.0 + float(dep["deployed_sec_before_onset"]) / 300.0)
            blast = set(dep["blast_radius"]) | downstream[dep["service"]]
            reach = min(1.0, float(len(blast) + 1) / max(1.0, float(min(5, len(service_ids)))))
            dep_score = 0.40 * recency + 0.35 * dep["risk_score"] + 0.25 * reach
            sid = dep["service"]
            if dep_score > raw_scores[sid]:
                raw_scores[sid] = dep_score
            citations[sid].append(dep["id"])

        peak = max(raw_scores.values(), default=0.0)
        return {
            sid: {
                "score": round(raw_scores[sid] / peak, 4) if peak > 0.0 else 0.0,
                "citations": list(dict.fromkeys(citations[sid])),
            }
            for sid in service_ids
        }

    raise ValueError(f"Unknown telemetry stream '{stream}'.")


def compute_combined_evidence(scenario: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Triangulate observable evidence across all populated telemetry streams."""
    per_stream = {st: compute_stream_evidence(scenario, st) for st in STREAMS}
    active_streams = [
        st
        for st in STREAMS
        if any(entry["score"] > 0.0 for entry in per_stream[st].values())
    ]
    denom = float(max(1, len(active_streams)))

    combined: dict[str, dict[str, Any]] = {}
    for svc in scenario["services"]:
        sid = svc["id"]
        stream_scores = {st: per_stream[st][sid]["score"] for st in STREAMS}
        corroborated = [st for st in active_streams if stream_scores[st] >= 0.30]
        mean_active = sum(stream_scores[st] for st in active_streams) / denom
        corr_ratio = float(len(corroborated)) / denom
        total_score = round(0.55 * mean_active + 0.45 * corr_ratio, 6)
        cites: list[str] = []
        for st in STREAMS:
            cites.extend(per_stream[st][sid]["citations"])
        combined[sid] = {
            "service": sid,
            "combined_score": total_score,
            "stream_scores": stream_scores,
            "corroborated_streams": corroborated,
            "citations": list(dict.fromkeys(cites)),
        }
    return combined


def select_best_observable_root(combined: dict[str, dict[str, Any]]) -> str:
    """Select the strongest root candidate respecting multi-stream corroboration."""
    max_corr = max((len(e["corroborated_streams"]) for e in combined.values()), default=0)
    if max_corr >= 2:
        pool = [
            sid
            for sid in sorted(combined)
            if len(combined[sid]["corroborated_streams"]) >= 2
        ]
    else:
        pool = sorted(combined)
    return max(pool, key=lambda sid: (combined[sid]["combined_score"], sid))


def critical_impacted_services(scenario: dict[str, Any], root_service: str) -> list[str]:
    """Identify critically impacted services requiring explicit post-mitigation verification."""
    impacted: set[str] = {root_service}
    for a in scenario["metric_anomalies"]:
        impacted.add(a["service"])
    for lg in scenario["error_logs"]:
        impacted.add(lg["service"])
    return sorted(
        s["id"]
        for s in scenario["services"]
        if s["id"] == root_service or (s["id"] in impacted and s["criticality"] >= 4)
    )


def build_optimal_remediation_plan(
    scenario: dict[str, Any],
    root_service: str,
) -> list[dict[str, Any]]:
    """Construct minimal dependency-ordered remediation + verification plan for root_service."""
    services_by_id = {s["id"]: s for s in scenario["services"]}
    root_svc = services_by_id[root_service]
    has_deploy = any(d["service"] == root_service for d in scenario["deployments"])
    root_action = "rollback" if has_deploy else "mitigate"

    plan: list[dict[str, Any]] = [
        {
            "service": root_service,
            "action": root_action,
            "minutes": root_svc["mitigation_minutes"],
            "risk": root_svc["rollback_risk"],
        }
    ]
    for sid in critical_impacted_services(scenario, root_service):
        plan.append(
            {
                "service": sid,
                "action": "verify",
                "minutes": VERIFY_STEP_MINUTES,
                "risk": 0.0,
            }
        )
    return plan


class RCAPrompter:
    """Domain Prompter formatting scoped single-stream, merge, and refinement prompts."""

    def generate_prompt(
        self,
        state: dict[str, Any],
        num_branches: int = 1,
        phase: Optional[str] = None,
    ) -> str:
        del num_branches
        scenario = state["scenario"]
        stream = state.get("stream")
        if stream and phase == "analyze_stream":
            # Scope single-stream prompts strictly to the assigned telemetry stream
            # plus service dependency topology (no cross-stream leakage into branches).
            scoped = {
                "incident_id": scenario["incident_id"],
                "services": scenario["services"],
                "metric_anomalies": scenario["metric_anomalies"] if stream == "metrics" else [],
                "error_logs": scenario["error_logs"] if stream == "logs" else [],
                "deployments": scenario["deployments"] if stream == "deployments" else [],
            }
            payload: dict[str, Any] = {
                "op": "generate",
                "phase": phase,
                "stream": stream,
                "scenario": scoped,
            }
            instruction = f"Analyze telemetry stream '{stream}' and rank root-cause candidates."
        else:
            payload = {
                "op": "generate",
                "phase": phase or "direct",
                "stream": None,
                "scenario": scenario,
                "current": {
                    "root_service": state.get("root_service"),
                    "remediation_plan": state.get("remediation_plan", []),
                    "evidence_scores": state.get("evidence_scores", {}),
                    "citations": state.get("citations", []),
                },
            }
            instruction = (
                "Analyze combined incident telemetry and produce root cause plus remediation plan."
            )
        return f"{instruction}\n{encode_payload(payload)}"

    def aggregate_prompt(
        self,
        states: list[dict[str, Any]],
        phase: Optional[str] = None,
    ) -> str:
        scenario = states[0]["scenario"]
        branch_reports = [
            {
                "stream": st.get("stream"),
                "stream_rankings": st.get("stream_rankings", {}),
                "stream_citations": st.get("stream_citations", {}),
            }
            for st in states
        ]
        payload = {
            "op": "aggregate",
            "phase": phase or "synthesize_rca",
            "scenario": scenario,
            "branch_reports": branch_reports,
        }
        return (
            "Merge specialist telemetry branch reports into a triangulated root cause and remediation plan.\n"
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
            "phase": phase or "refine_rca",
            "step": step,
            "feedback": feedback,
            "scenario": state["scenario"],
            "current": {
                "root_service": state.get("root_service"),
                "remediation_plan": state.get("remediation_plan", []),
                "evidence_scores": state.get("evidence_scores", {}),
                "citations": state.get("citations", []),
            },
        }
        return (
            f"Repair RCA remediation plan using diagnostics ({feedback}).\n"
            f"{encode_payload(payload)}"
        )


class RCAParser:
    """Domain Parser converting JSON completions into structured RCA Thought states."""

    def parse_generate_answer(
        self,
        state: dict[str, Any],
        responses: list[str],
        phase: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        stream = state.get("stream")
        for resp in responses:
            parsed = json.loads(resp)
            if stream and phase == "analyze_stream":
                out.append(
                    {
                        "stage": "branch_analysis",
                        "stream": stream,
                        "scenario": deep_copy_json(state["scenario"]),
                        "stream_rankings": dict(parsed["stream_rankings"]),
                        "stream_citations": {
                            k: list(v) for k, v in parsed["stream_citations"].items()
                        },
                        "top_candidate": str(parsed["top_candidate"]),
                    }
                )
            else:
                out.append(
                    {
                        "stage": "synthesized_rca",
                        "stream": None,
                        "scenario": deep_copy_json(state["scenario"]),
                        "root_service": str(parsed["root_service"]),
                        "evidence_scores": dict(parsed.get("evidence_scores", {})),
                        "citations": list(parsed.get("citations", [])),
                        "remediation_plan": list(parsed.get("remediation_plan", [])),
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
        scenario = deep_copy_json(states[0]["scenario"])
        out: list[dict[str, Any]] = []
        for resp in responses:
            parsed = json.loads(resp)
            out.append(
                {
                    "stage": "synthesized_rca",
                    "stream": None,
                    "scenario": deep_copy_json(scenario),
                    "root_service": str(parsed["root_service"]),
                    "evidence_scores": dict(parsed.get("evidence_scores", {})),
                    "citations": list(parsed.get("citations", [])),
                    "remediation_plan": list(parsed.get("remediation_plan", [])),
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
                    "stage": "synthesized_rca",
                    "stream": None,
                    "scenario": deep_copy_json(state["scenario"]),
                    "root_service": str(parsed["root_service"]),
                    "evidence_scores": dict(parsed.get("evidence_scores", {})),
                    "citations": list(parsed.get("citations", [])),
                    "remediation_plan": list(parsed.get("remediation_plan", [])),
                }
            )
        return out


class RCAEvaluator:
    """Objective observable telemetry and runbook constraint evaluator."""

    def score(self, state: dict[str, Any]) -> float:
        scenario = state["scenario"]
        if state.get("stage") == "branch_analysis":
            stream = state.get("stream")
            if not isinstance(stream, str) or stream not in STREAMS:
                return 0.0
            exact = compute_stream_evidence(scenario, stream)
            predicted = state.get("stream_rankings", {})
            if not exact or not isinstance(predicted, dict):
                return 0.0
            abs_err = 0.0
            for sid in sorted(exact):
                raw_val = predicted.get(sid, 0.0)
                if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
                    return 0.0
                fval = float(raw_val)
                if not math.isfinite(fval):
                    return 0.0
                abs_err += abs(fval - exact[sid]["score"])
            mae = abs_err / float(len(exact))
            exact_top = max(sorted(exact), key=lambda sid: (exact[sid]["score"], sid))
            top_bonus = 0.25 if state.get("top_candidate") == exact_top else 0.0
            return round(max(0.0, min(1.0, (1.0 - mae) * 0.75 + top_bonus)), 6)

        root = state.get("root_service")
        combined = compute_combined_evidence(scenario)
        if not isinstance(root, str) or not root or root not in combined:
            return 0.0

        best_root = select_best_observable_root(combined)
        ref_ev = max(combined[best_root]["combined_score"], 1e-9)
        root_ratio = min(1.0, combined[root]["combined_score"] / ref_ev)
        is_valid, feedback = self.validate(state)
        issues = [tok for tok in feedback.split(";") if tok.strip()] if not is_valid else []
        penalty = min(0.55, 0.14 * len(issues))
        base = 0.55 * root_ratio + 0.45 * (1.0 if is_valid else max(0.0, 1.0 - penalty / 0.55))
        return round(max(0.0, min(1.0, base)), 6)

    def validate(self, state: dict[str, Any]) -> tuple[bool, str]:
        scenario = state["scenario"]
        if state.get("stage") == "branch_analysis":
            stream = state.get("stream")
            if not isinstance(stream, str) or stream not in STREAMS:
                return False, "branch_unknown_stream"
            rankings = state.get("stream_rankings")
            if not isinstance(rankings, dict) or not rankings:
                return False, f"branch_{stream}_invalid_rankings"
            for key, val in rankings.items():
                if (
                    not isinstance(key, str)
                    or isinstance(val, bool)
                    or not isinstance(val, (int, float))
                    or not math.isfinite(float(val))
                    or float(val) < 0.0
                    or float(val) > 1.0
                ):
                    return False, f"branch_{stream}_invalid_rankings"
            return True, f"branch_{stream}"

        services_by_id = {s["id"]: s for s in scenario["services"]}
        downstream = compute_downstream_map(scenario["services"])
        combined = compute_combined_evidence(scenario)
        root = state.get("root_service")
        issues: list[str] = []

        if not isinstance(root, str) or root not in services_by_id:
            return False, "invalid_root_service"

        max_corr = max((len(entry["corroborated_streams"]) for entry in combined.values()), default=0)
        best_root = select_best_observable_root(combined)
        ref_ev = combined[best_root]["combined_score"]
        root_entry = combined[root]
        if max_corr >= 2 and len(root_entry["corroborated_streams"]) < 2:
            issues.append(f"uncorroborated_root={root}")
        elif ref_ev > 0.0 and root_entry["combined_score"] < 0.85 * ref_ev:
            issues.append(f"weak_root_evidence={root}")

        plan = state.get("remediation_plan", [])
        if not isinstance(plan, list) or not plan:
            issues.append("empty_remediation_plan")
            return False, "; ".join(issues)

        seen_pairs: set[tuple[str, str]] = set()
        total_minutes = 0.0
        total_risk = 0.0
        action_indices: dict[str, int] = {}
        root_action_idx: Optional[int] = None
        verified_services: dict[str, int] = {}
        has_deploy = any(d["service"] == root for d in scenario["deployments"])
        expected_root_action = "rollback" if has_deploy else "mitigate"

        for idx, step in enumerate(plan):
            if not isinstance(step, dict):
                issues.append(f"malformed_step_{idx}")
                continue
            sid = step.get("service")
            action = step.get("action")
            if (
                not isinstance(sid, str)
                or not isinstance(action, str)
                or sid not in services_by_id
                or action not in ("rollback", "mitigate", "verify")
            ):
                issues.append(f"invalid_step_{idx}")
                continue
            pair = (sid, action)
            if pair in seen_pairs:
                issues.append(f"duplicate_step={sid}:{action}")
            seen_pairs.add(pair)

            svc = services_by_id[sid]
            step_minutes = VERIFY_STEP_MINUTES if action == "verify" else svc["mitigation_minutes"]
            step_risk = 0.0 if action == "verify" else svc["rollback_risk"]
            total_minutes += step_minutes
            total_risk += step_risk

            if action in ("rollback", "mitigate"):
                if sid in action_indices:
                    issues.append(f"duplicate_remediation_service={sid}")
                else:
                    action_indices[sid] = idx
                if sid == root and action == expected_root_action and root_action_idx is None:
                    root_action_idx = idx
            elif action == "verify":
                verified_services[sid] = idx

        if root_action_idx is None:
            issues.append(f"missing_root_action={root}:{expected_root_action}")

        for upstream_sid, up_idx in sorted(action_indices.items()):
            for ds_sid in sorted(downstream[upstream_sid]):
                if ds_sid in action_indices and action_indices[ds_sid] < up_idx:
                    issues.append(f"order_violation={ds_sid}_before_{upstream_sid}")

        req_verify = critical_impacted_services(scenario, root)
        missing_verify = [sid for sid in req_verify if sid not in verified_services]
        if missing_verify:
            issues.append(f"missing_verification={missing_verify}")
        if root_action_idx is not None:
            early_verify = [
                sid
                for sid in req_verify
                if sid in verified_services and verified_services[sid] < root_action_idx
            ]
            if early_verify:
                issues.append(f"verify_before_root={early_verify}")

        if total_minutes > scenario["sla_budget_minutes"] + 1e-9:
            issues.append(
                f"sla_exceeded={total_minutes:.2f}>{scenario['sla_budget_minutes']:.2f}"
            )
        if total_risk > scenario["max_rollback_risk"] + 1e-9:
            issues.append(
                f"risk_exceeded={total_risk:.2f}>{scenario['max_rollback_risk']:.2f}"
            )

        if not issues:
            return True, "valid_rca_remediation_plan"
        return False, "; ".join(issues)


class OfflineRCABackend:
    """Deterministic seeded reasoning backend modeling context-size distraction noise.

    Scoped single-stream analysis operates cleanly on one telemetry stream at a
    time, while monolithic all-stream prompts face cross-stream attention noise
    when three streams each promote a distinct single-stream decoy.
    """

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
                "rca",
                self._call_counter,
                idx,
                op,
                payload.get("phase"),
                payload.get("stream"),
            )
            if op == "generate":
                obj = self._handle_generate(payload, rng)
            elif op == "aggregate":
                obj = self._handle_aggregate(payload, rng)
            elif op == "refine":
                obj = self._handle_refine(payload, rng)
            else:
                raise ValueError(f"Unsupported RCA operation '{op}'.")
            outputs.append(json.dumps(obj, sort_keys=True))
        return outputs

    def _draft_initial_plan(
        self,
        scenario: dict[str, Any],
        root_service: str,
        rng: Any,
        defect_scale: float,
    ) -> list[dict[str, Any]]:
        plan = build_optimal_remediation_plan(scenario, root_service)
        if self.noise_level <= 0.0:
            return plan

        services = scenario["services"]
        downstream = compute_downstream_map(services)
        defect_prob = min(0.92, self.noise_level * defect_scale)

        # Initial draft may omit a critical verification check under planning noise.
        verify_indices = [i for i, st in enumerate(plan) if st["action"] == "verify"]
        if len(verify_indices) >= 2 and rng.random() < defect_prob:
            plan.pop(verify_indices[-1])

        # Initial draft may also prepend a premature downstream mitigation step.
        ds_list = sorted(downstream[root_service])
        if ds_list and rng.random() < defect_prob * 0.85:
            extra_sid = rng.choice(ds_list)
            extra_svc = next(s for s in services if s["id"] == extra_sid)
            plan.insert(
                0,
                {
                    "service": extra_sid,
                    "action": "mitigate",
                    "minutes": extra_svc["mitigation_minutes"],
                    "risk": extra_svc["rollback_risk"],
                },
            )
        return plan

    def _handle_generate(self, payload: dict[str, Any], rng: Any) -> dict[str, Any]:
        scenario = payload["scenario"]
        phase = str(payload.get("phase") or "direct")
        stream = payload.get("stream")

        if stream and phase == "analyze_stream":
            exact = compute_stream_evidence(scenario, str(stream))
            # Never inject phantom noise onto an empty telemetry stream.
            has_signal = any(entry["score"] > 0.0 for entry in exact.values())
            if not has_signal:
                return {
                    "stream_rankings": {sid: 0.0 for sid in sorted(exact)},
                    "stream_citations": {sid: [] for sid in sorted(exact)},
                    "top_candidate": sorted(exact)[0],
                }
            noisy_scores: dict[str, float] = {}
            cites: dict[str, list[str]] = {}
            sigma = 0.08 * self.noise_level
            for sid in sorted(exact):
                val = exact[sid]["score"] + rng.uniform(-sigma, sigma)
                noisy_scores[sid] = round(max(0.0, min(1.0, val)), 4)
                cites[sid] = list(exact[sid]["citations"])
            top_cand = max(sorted(noisy_scores), key=lambda s: (noisy_scores[s], s))
            return {
                "stream_rankings": noisy_scores,
                "stream_citations": cites,
                "top_candidate": top_cand,
            }

        # Monolithic IO / CoT / ToT over all telemetry streams combined.
        per_stream = {st: compute_stream_evidence(scenario, st) for st in STREAMS}
        active_streams = [
            st for st in STREAMS if any(e["score"] > 0.0 for e in per_stream[st].values())
        ]
        combined = compute_combined_evidence(scenario)
        current = payload.get("current", {})
        has_prev = bool(current.get("root_service")) and bool(current.get("remediation_plan"))

        signal_count = (
            len(scenario["metric_anomalies"])
            + len(scenario["error_logs"])
            + len(scenario["deployments"])
        )
        complexity = max(1.0, float(signal_count) / 8.0)

        # In monolithic prompts combining all three streams, unpartitioned attention
        # does not receive isolated pre-corroborated vectors: under noise_level > 0,
        # one loud stream can dominate monolithic attention and pull focus toward its
        # single-stream decoy, whereas noise_level == 0.0 recovers exact combined scores.
        def _monolithic_scores(weight_jitter: float) -> dict[str, float]:
            if self.noise_level <= 0.0 or not active_streams:
                return {sid: combined[sid]["combined_score"] for sid in sorted(combined)}
            # Randomly over-attend to a single noisy stream with probability scaling
            # with noise and signal complexity, modeling cross-stream distraction.
            focus_stream = rng.choice(active_streams)
            dominance = min(0.85, 0.35 + 0.55 * self.noise_level * complexity)
            raw_w: dict[str, float] = {}
            for st in active_streams:
                base_w = dominance if st == focus_stream else (1.0 - dominance) / max(1, len(active_streams) - 1)
                raw_w[st] = max(0.02, base_w + rng.uniform(-0.10 * weight_jitter, 0.10 * weight_jitter))
            w_sum = sum(raw_w.values())
            weights = {st: w / w_sum for st, w in raw_w.items()}
            out_scores: dict[str, float] = {}
            for sid in sorted(combined):
                weighted_mean = sum(weights[st] * per_stream[st][sid]["score"] for st in active_streams)
                # Without per-stream decomposition, cross-stream agreement is partially
                # obscured by the dominant single stream.
                noisy_corr = sum(
                    1
                    for st in active_streams
                    if per_stream[st][sid]["score"] * weights[st] * float(len(active_streams)) >= 0.45
                )
                corr_frac = float(noisy_corr) / float(len(active_streams))
                corr_weight = max(0.05, 0.35 - 0.55 * min(0.55, self.noise_level * complexity * 0.55))
                score = (1.0 - corr_weight) * weighted_mean + corr_weight * corr_frac
                score += rng.uniform(-0.10 * self.noise_level * complexity, 0.10 * self.noise_level * complexity)
                out_scores[sid] = round(max(0.0, min(1.0, score)), 4)
            return out_scores

        if phase.startswith("cot_step") or phase.startswith("tot_step"):
            is_tot = phase.startswith("tot_step")
            jitter = self.noise_level * complexity * (0.75 if is_tot else 0.85)
            if not has_prev:
                noisy_combined = _monolithic_scores(jitter)
                chosen_root = max(sorted(noisy_combined), key=lambda s: (noisy_combined[s], s))
                plan = self._draft_initial_plan(
                    scenario,
                    chosen_root,
                    rng,
                    defect_scale=1.50,
                )
            else:
                prev_scores = dict(current.get("evidence_scores", {}))
                fresh_scores = _monolithic_scores(jitter * 0.85)
                noisy_combined = {
                    sid: round(
                        max(0.0, min(1.0, 0.50 * float(prev_scores.get(sid, fresh_scores[sid])) + 0.50 * fresh_scores[sid])),
                        4,
                    )
                    for sid in sorted(combined)
                }
                chosen_root = max(sorted(noisy_combined), key=lambda s: (noisy_combined[s], s))
                plan = deep_copy_json(current.get("remediation_plan", []))
                if chosen_root != current.get("root_service"):
                    plan = self._draft_initial_plan(
                        scenario,
                        chosen_root,
                        rng,
                        defect_scale=1.50,
                    )
                else:
                    # Symmetric stateful blind revision: can restore a missing verify OR
                    # trim a premature/duplicate non-root mitigation, while still facing
                    # monolithic context noise without validator diagnostics.
                    existing_verifies = {
                        st["service"]
                        for st in plan
                        if isinstance(st, dict) and st.get("action") == "verify"
                    }
                    req_v = critical_impacted_services(scenario, chosen_root)
                    missing_v = [s for s in req_v if s not in existing_verifies]
                    extra_non_root = [
                        i
                        for i, st in enumerate(plan)
                        if isinstance(st, dict)
                        and st.get("action") in ("mitigate", "rollback")
                        and st.get("service") != chosen_root
                    ]
                    repair_prob = max(0.25, 1.0 - 0.85 * self.noise_level)
                    if extra_non_root and rng.random() < repair_prob * 0.70:
                        plan.pop(extra_non_root[0])
                    elif missing_v and rng.random() < repair_prob:
                        plan.append(
                            {
                                "service": missing_v[0],
                                "action": "verify",
                                "minutes": VERIFY_STEP_MINUTES,
                                "risk": 0.0,
                            }
                        )
                    elif self.noise_level > 0.0 and rng.random() < min(0.55, 0.95 * self.noise_level):
                        existing_mit = {
                            st["service"]
                            for st in plan
                            if isinstance(st, dict) and st.get("action") in ("mitigate", "rollback")
                        }
                        ds_candidates = [
                            sid
                            for sid in sorted(compute_downstream_map(scenario["services"])[chosen_root])
                            if sid not in existing_mit
                        ]
                        if ds_candidates:
                            extra_sid = rng.choice(ds_candidates)
                            extra_svc = next(
                                s for s in scenario["services"] if s["id"] == extra_sid
                            )
                            plan.insert(
                                0,
                                {
                                    "service": extra_sid,
                                    "action": "mitigate",
                                    "minutes": extra_svc["mitigation_minutes"],
                                    "risk": extra_svc["rollback_risk"],
                                },
                            )
            return {
                "root_service": chosen_root,
                "evidence_scores": noisy_combined,
                "citations": list(combined[chosen_root]["citations"]),
                "remediation_plan": plan,
            }

        # Direct IO single-shot generation.
        noisy_combined = _monolithic_scores(self.noise_level * complexity * 1.05)
        chosen_root = max(sorted(noisy_combined), key=lambda s: (noisy_combined[s], s))
        plan = self._draft_initial_plan(scenario, chosen_root, rng, defect_scale=1.50)
        return {
            "root_service": chosen_root,
            "evidence_scores": noisy_combined,
            "citations": list(combined[chosen_root]["citations"]),
            "remediation_plan": plan,
        }

    def _handle_aggregate(self, payload: dict[str, Any], rng: Any) -> dict[str, Any]:
        scenario = payload["scenario"]
        branch_reports = payload["branch_reports"]
        service_ids = [s["id"] for s in scenario["services"]]

        active_reports = [
            rep
            for rep in branch_reports
            if any(float(v) > 0.0 for v in rep.get("stream_rankings", {}).values())
        ]
        denom = float(max(1, len(active_reports)))

        merged_scores: dict[str, float] = {}
        corroboration_counts: dict[str, int] = {}
        merged_cites: dict[str, list[str]] = {sid: [] for sid in service_ids}
        for sid in service_ids:
            vals = [float(rep.get("stream_rankings", {}).get(sid, 0.0)) for rep in active_reports]
            corr = sum(1 for v in vals if v >= 0.30)
            corroboration_counts[sid] = corr
            mean_val = sum(vals) / denom if vals else 0.0
            score = 0.55 * mean_val + 0.45 * (float(corr) / denom)
            jitter = rng.uniform(-0.03 * self.noise_level, 0.03 * self.noise_level)
            merged_scores[sid] = round(max(0.0, min(1.0, score + jitter)), 4)
            for rep in branch_reports:
                merged_cites[sid].extend(rep.get("stream_citations", {}).get(sid, []))
            merged_cites[sid] = list(dict.fromkeys(merged_cites[sid]))

        max_corr = max(corroboration_counts.values(), default=0)
        pool = (
            [sid for sid in sorted(merged_scores) if corroboration_counts[sid] >= 2]
            if max_corr >= 2
            else sorted(merged_scores)
        )
        chosen_root = max(pool, key=lambda s: (merged_scores[s], s))

        # The 3 specialist branches provide telemetry evidence only; synthesizing the
        # operational runbook draft uses the same symmetric defect_scale=1.50 as baselines.
        plan = self._draft_initial_plan(scenario, chosen_root, rng, defect_scale=1.50)
        return {
            "root_service": chosen_root,
            "evidence_scores": merged_scores,
            "citations": merged_cites[chosen_root],
            "remediation_plan": plan,
        }

    def _handle_refine(self, payload: dict[str, Any], rng: Any) -> dict[str, Any]:
        del rng
        scenario = payload["scenario"]
        current = payload["current"]
        feedback = str(payload.get("feedback", ""))
        services_by_id = {s["id"]: s for s in scenario["services"]}
        combined = compute_combined_evidence(scenario)

        root = str(current.get("root_service", ""))
        plan = deep_copy_json(current.get("remediation_plan", []))
        ev_scores = dict(current.get("evidence_scores", {}))
        citations = list(current.get("citations", []))

        # Step 1: repair unsupported/invalid root attribution using corroborated root selection.
        if (
            root not in services_by_id
            or "uncorroborated_root" in feedback
            or "weak_root_evidence" in feedback
            or "invalid_root_service" in feedback
        ):
            root = select_best_observable_root(combined)
            ev_scores = {s: combined[s]["combined_score"] for s in sorted(combined)}
            citations = list(combined[root]["citations"])
            # Rebuild minimal root action first; missing verifications can be completed next step.
            root_svc = services_by_id[root]
            has_deploy = any(d["service"] == root for d in scenario["deployments"])
            root_action = "rollback" if has_deploy else "mitigate"
            req_v = critical_impacted_services(scenario, root)
            plan = [
                {
                    "service": root,
                    "action": root_action,
                    "minutes": root_svc["mitigation_minutes"],
                    "risk": root_svc["rollback_risk"],
                },
                *[
                    {
                        "service": sid,
                        "action": "verify",
                        "minutes": VERIFY_STEP_MINUTES,
                        "risk": 0.0,
                    }
                    for sid in req_v[: max(1, len(req_v) - 1)]
                ],
            ]
            return {
                "root_service": root,
                "evidence_scores": ev_scores,
                "citations": citations,
                "remediation_plan": plan,
            }

        has_deploy = any(d["service"] == root for d in scenario["deployments"])
        expected_action = "rollback" if has_deploy else "mitigate"
        req_verify_set = set(critical_impacted_services(scenario, root))

        # Step 2: rebuild malformed/empty plans cleanly.
        if (
            not isinstance(plan, list)
            or not plan
            or "empty_remediation_plan" in feedback
            or "malformed_step_" in feedback
            or "invalid_step_" in feedback
        ):
            return {
                "root_service": root,
                "evidence_scores": ev_scores,
                "citations": citations,
                "remediation_plan": build_optimal_remediation_plan(scenario, root),
            }

        # Step 3: repair ordering, budget/risk overruns, duplicates, or missing root action.
        if (
            "order_violation" in feedback
            or "sla_exceeded" in feedback
            or "risk_exceeded" in feedback
            or "missing_root_action" in feedback
            or "duplicate_step" in feedback
            or "duplicate_remediation_service" in feedback
            or "verify_before_root" in feedback
        ):
            seen_v: set[str] = set()
            clean_verifies: list[dict[str, Any]] = []
            for st in plan:
                if not isinstance(st, dict) or st.get("action") != "verify":
                    continue
                sid = str(st.get("service", ""))
                if sid not in services_by_id or sid in seen_v:
                    continue
                # Under SLA overrun, prune non-critical verify steps outside required set.
                if "sla_exceeded" in feedback and sid not in req_verify_set:
                    continue
                seen_v.add(sid)
                clean_verifies.append(
                    {
                        "service": sid,
                        "action": "verify",
                        "minutes": VERIFY_STEP_MINUTES,
                        "risk": 0.0,
                    }
                )
            root_svc = services_by_id[root]
            plan = [
                {
                    "service": root,
                    "action": expected_action,
                    "minutes": root_svc["mitigation_minutes"],
                    "risk": root_svc["rollback_risk"],
                },
                *clean_verifies,
            ]
            return {
                "root_service": root,
                "evidence_scores": ev_scores,
                "citations": citations,
                "remediation_plan": plan,
            }

        # Step 4: append missing critical service verification checks.
        if "missing_verification" in feedback:
            existing_v = {
                st["service"]
                for st in plan
                if isinstance(st, dict) and st.get("action") == "verify"
            }
            for sid in critical_impacted_services(scenario, root):
                if sid not in existing_v:
                    plan.append(
                        {
                            "service": sid,
                            "action": "verify",
                            "minutes": VERIFY_STEP_MINUTES,
                            "risk": 0.0,
                        }
                    )

        return {
            "root_service": root,
            "evidence_scores": ev_scores,
            "citations": citations,
            "remediation_plan": plan,
        }


def build_rca_got_topology(
    branch_candidates: int = 3,
    merge_candidates: int = 2,
    max_refinements: int = 4,
    include_refine: bool = True,
) -> GraphOfOperations:
    """Build custom 3-branch telemetry fan-out -> 3-parent Aggregate -> Validate-Refine GoO."""
    b_cand = require_int(branch_candidates, "branch_candidates", min_value=1)
    m_cand = require_int(merge_candidates, "merge_candidates", min_value=1)
    max_ref = require_int(max_refinements, "max_refinements", min_value=1)
    if not isinstance(include_refine, bool):
        raise ValueError("include_refine must be a bool.")

    def project_streams(parent: Thought) -> list[dict[str, Any]]:
        scenario = parent.state["scenario"]
        return [
            {
                "stage": "stream_packet",
                "stream": stream_name,
                "scenario": deep_copy_json(scenario),
            }
            for stream_name in STREAMS
        ]

    goo = GraphOfOperations()
    fanout = Selector(project_fn=project_streams, op_id="rca_fanout_streams")
    goo.add_operation(fanout)

    branch_winners = []
    for stream_name in STREAMS:
        route = Selector(
            predicate=lambda t, target=stream_name: t.state.get("stream") == target,
            op_id=f"rca_route_{stream_name}",
        )
        route.add_predecessor(fanout)
        goo.add_operation(route)

        analyze = Generate(
            num_branches=b_cand,
            phase="analyze_stream",
            op_id=f"rca_analyze_{stream_name}",
        )
        analyze.add_predecessor(route)
        goo.add_operation(analyze)

        score_op = Score(op_id=f"rca_score_{stream_name}")
        score_op.add_predecessor(analyze)
        goo.add_operation(score_op)

        keep_op = KeepBestN(n=1, op_id=f"rca_keep_{stream_name}")
        keep_op.add_predecessor(score_op)
        goo.add_operation(keep_op)
        branch_winners.append(keep_op)

    synthesize = Aggregate(
        num_responses=m_cand,
        phase="synthesize_rca",
        op_id="rca_aggregate_signals",
    )
    for winner in branch_winners:
        synthesize.add_predecessor(winner)
    goo.add_operation(synthesize)

    agg_score = Score(op_id="rca_agg_score")
    agg_score.add_predecessor(synthesize)
    goo.add_operation(agg_score)

    agg_best = KeepBestN(n=1, op_id="rca_agg_best")
    agg_best.add_predecessor(agg_score)
    goo.add_operation(agg_best)

    pre_val = Validate(op_id="rca_pre_validate")
    pre_val.add_predecessor(agg_best)
    goo.add_operation(pre_val)

    if include_refine:
        refine = Refine(
            max_refinements=max_ref,
            num_branches=1,
            stop_when_valid=True,
            phase="refine_rca",
            op_id="rca_refine",
        )
        refine.add_predecessor(pre_val)
        goo.add_operation(refine)

        final_score = Score(op_id="rca_final_score")
        final_score.add_predecessor(refine)
        goo.add_operation(final_score)

        final_val = Validate(op_id="rca_final_validate")
        final_val.add_predecessor(final_score)
        goo.add_operation(final_val)
    return goo


def build_cot_refine_topology(num_steps: int = 4, max_refinements: int = 4) -> GraphOfOperations:
    """Build CoT + Refine ablation topology (sequential chain followed by bounded Refine)."""
    goo = build_cot_topology(num_steps=num_steps)
    goo.append_operation(
        Refine(
            max_refinements=require_int(max_refinements, "max_refinements", min_value=1),
            num_branches=1,
            stop_when_valid=True,
            phase="refine_rca",
            op_id="cot_refine",
        )
    )
    goo.append_operation(Score(op_id="cot_refine_score"))
    goo.append_operation(Validate(op_id="cot_refine_validate"))
    return goo


def default_incident_scenario(seed: int = 42, scale: str = "medium") -> dict[str, Any]:
    """Generate a production incident where each single telemetry stream favors a distinct decoy.

    - Metrics alone ranks ``identity-service`` #1 (loudest early z-score burst + 3 downstream).
    - Error logs alone ranks ``checkout-api`` #1 (massive direct error storm).
    - Deployments alone ranks ``analytics-exporter`` #1 (most recent high-risk rollout).
    - Only 3-stream triangulation identifies ``auth-token-cache`` (corroborated across all 3).
    """
    s_val = require_int(seed, "seed")
    scale_clean = require_non_empty_str(scale, "scale").lower()
    if scale_clean not in ("small", "medium", "large"):
        raise ValueError("scale must be one of 'small', 'medium', or 'large'.")

    rng = deterministic_rng(s_val, "default_incident_scenario", scale_clean)
    extra_count = {"small": 0, "medium": 4, "large": 10}[scale_clean]

    # Rotate structural incident archetypes across seeds while keeping seed=42 (42 % 3 == 0)
    # on the canonical auth-token-cache topology.
    archetypes = (
        {
            "root": "auth-token-cache",
            "metrics_decoy": "identity-service",
            "logs_decoy": "checkout-api",
            "edge": "edge-gateway",
            "worker": "checkout-worker",
            "deploy_decoy": "analytics-exporter",
            "root_metric": "eviction_rate_per_sec",
            "decoy_metric": "token_verify_p99_ms",
            "root_change": "ttl_sharding_config_rollout",
            "decoy_change": "parquet_writer_upgrade",
            "worker_extra_dep": True,
        },
        {
            "root": "session-db-primary",
            "metrics_decoy": "profile-service",
            "logs_decoy": "order-api",
            "edge": "api-gateway",
            "worker": "billing-worker",
            "deploy_decoy": "report-archiver",
            "root_metric": "wal_flush_latency_ms",
            "decoy_metric": "profile_read_p99_ms",
            "root_change": "connection_pool_cap_update",
            "decoy_change": "s3_compaction_batch_tune",
            "worker_extra_dep": False,
        },
        {
            "root": "config-kv-store",
            "metrics_decoy": "routing-engine",
            "logs_decoy": "search-api",
            "edge": "cdn-edge",
            "worker": "index-worker",
            "deploy_decoy": "telemetry-shipper",
            "root_metric": "watch_stream_drops_per_sec",
            "decoy_metric": "route_eval_p99_ms",
            "root_change": "quorum_lease_timeout_change",
            "decoy_change": "otel_batch_flush_upgrade",
            "worker_extra_dep": True,
        },
    )
    arch = archetypes[s_val % len(archetypes)]
    root_id = arch["root"]
    m_decoy = arch["metrics_decoy"]
    l_decoy = arch["logs_decoy"]
    edge_id = arch["edge"]
    worker_id = arch["worker"]
    d_decoy = arch["deploy_decoy"]

    worker_deps = [root_id, l_decoy] if arch["worker_extra_dep"] else [m_decoy, l_decoy]
    services: list[dict[str, Any]] = [
        {
            "id": root_id,
            "tier": "infra",
            "criticality": 5,
            "dependencies": [],
            "rollback_risk": 0.22,
            "mitigation_minutes": 4.5,
        },
        {
            "id": m_decoy,
            "tier": "domain",
            "criticality": 5,
            "dependencies": [root_id],
            "rollback_risk": 0.30,
            "mitigation_minutes": 6.0,
        },
        {
            "id": l_decoy,
            "tier": "api",
            "criticality": 5,
            "dependencies": [m_decoy],
            "rollback_risk": 0.42,
            "mitigation_minutes": 7.0,
        },
        {
            "id": edge_id,
            "tier": "edge",
            "criticality": 5,
            "dependencies": [l_decoy, m_decoy],
            "rollback_risk": 0.55,
            "mitigation_minutes": 8.0,
        },
        {
            "id": worker_id,
            "tier": "domain",
            "criticality": 4,
            "dependencies": worker_deps,
            "rollback_risk": 0.35,
            "mitigation_minutes": 6.5,
        },
        {
            "id": d_decoy,
            "tier": "batch",
            "criticality": 2,
            "dependencies": [],
            "rollback_risk": 0.15,
            "mitigation_minutes": 3.5,
        },
    ]

    dep_pool = [l_decoy, m_decoy, d_decoy]
    dep_shift = s_val % len(dep_pool)
    for idx in range(extra_count):
        dep_choice = dep_pool[(idx + dep_shift) % len(dep_pool)]
        services.append(
            {
                "id": f"aux-service-{idx + 1:02d}",
                "tier": "domain" if idx % 2 == 0 else "batch",
                "criticality": 3 if idx % 3 != 0 else 2,
                "dependencies": [dep_choice],
                "rollback_risk": round(0.18 + 0.03 * (idx % 5), 2),
                "mitigation_minutes": round(4.0 + 0.5 * (idx % 4), 1),
            }
        )

    # Metrics stream: m_decoy is #1 decoy (early high-z spike + downstream),
    # while true root is #2 with moderate anomaly.
    metric_anomalies: list[dict[str, Any]] = [
        {
            "id": "m-01",
            "service": m_decoy,
            "metric": arch["decoy_metric"],
            "z_score": round(9.4 + rng.uniform(0.0, 0.5), 2),
            "onset_sec": 6,
        },
        {
            "id": "m-02",
            "service": root_id,
            "metric": arch["root_metric"],
            "z_score": round(4.8 + rng.uniform(0.0, 0.5), 2),
            "onset_sec": 14,
        },
        {
            "id": "m-03",
            "service": l_decoy,
            "metric": "http_5xx_rate",
            "z_score": round(7.2 + rng.uniform(0.0, 0.6), 2),
            "onset_sec": 30,
        },
        {
            "id": "m-04",
            "service": worker_id,
            "metric": "queue_lag_sec",
            "z_score": round(6.1 + rng.uniform(0.0, 0.4), 2),
            "onset_sec": 38,
        },
        {
            "id": "m-05",
            "service": edge_id,
            "metric": "ingress_p99_latency_ms",
            "z_score": round(8.5 + rng.uniform(0.0, 0.5), 2),
            "onset_sec": 50,
        },
    ]

    # Logs stream: l_decoy is #1 decoy (two early high-rate direct error signatures),
    # while true root is #2 via upstream points_to citations.
    error_logs: list[dict[str, Any]] = [
        {
            "id": "l-01",
            "service": l_decoy,
            "signature": "payment_gateway_timeout",
            "rate_per_min": round(480.0 + rng.uniform(0.0, 30.0), 1),
            "onset_sec": 6,
            "points_to": None,
        },
        {
            "id": "l-02",
            "service": l_decoy,
            "signature": "cart_lock_exhausted",
            "rate_per_min": round(390.0 + rng.uniform(0.0, 25.0), 1),
            "onset_sec": 10,
            "points_to": None,
        },
        {
            "id": "l-03",
            "service": m_decoy,
            "signature": "upstream_cache_timeout",
            "rate_per_min": round(290.0 + rng.uniform(0.0, 25.0), 1),
            "onset_sec": 12,
            "points_to": root_id,
        },
        {
            "id": "l-04",
            "service": worker_id,
            "signature": "session_fetch_rejected",
            "rate_per_min": round(265.0 + rng.uniform(0.0, 25.0), 1),
            "onset_sec": 18,
            "points_to": root_id,
        },
        {
            "id": "l-05",
            "service": edge_id,
            "signature": "upstream_503_cascade",
            "rate_per_min": round(195.0 + rng.uniform(0.0, 20.0), 1),
            "onset_sec": 48,
            "points_to": l_decoy,
        },
    ]

    # Deployments stream: d_decoy is #1 decoy (most recent high-risk rollout
    # with declared wide blast radius), while true root is #2.
    deployments: list[dict[str, Any]] = [
        {
            "id": "d-01",
            "service": d_decoy,
            "change_type": arch["decoy_change"],
            "deployed_sec_before_onset": 45 + int(rng.randint(0, 25)),
            "blast_radius": [
                d_decoy,
                l_decoy,
                edge_id,
                worker_id,
                m_decoy,
            ],
            "risk_score": 0.94,
        },
        {
            "id": "d-02",
            "service": root_id,
            "change_type": arch["root_change"],
            "deployed_sec_before_onset": 240 + int(rng.randint(0, 50)),
            "blast_radius": [root_id, m_decoy, l_decoy],
            "risk_score": 0.72,
        },
        {
            "id": "d-03",
            "service": edge_id,
            "change_type": "tls_cipher_doc_comment",
            "deployed_sec_before_onset": 3600,
            "blast_radius": [edge_id],
            "risk_score": 0.08,
        },
    ]

    for idx in range(extra_count):
        sid = f"aux-service-{idx + 1:02d}"
        if idx % 2 == 0:
            metric_anomalies.append(
                {
                    "id": f"m-aux-{idx + 1:02d}",
                    "service": sid,
                    "metric": "cpu_spike_pct",
                    "z_score": round(2.2 + 0.2 * (idx % 4), 2),
                    "onset_sec": 65 + idx * 5,
                }
            )
        else:
            error_logs.append(
                {
                    "id": f"l-aux-{idx + 1:02d}",
                    "service": sid,
                    "signature": "retry_backoff_warn",
                    "rate_per_min": round(18.0 + 3.0 * (idx % 5), 1),
                    "onset_sec": 70 + idx * 4,
                    "points_to": l_decoy,
                }
            )

    return {
        "incident_id": f"INC-{scale_clean.upper()}-{s_val}",
        "services": services,
        "metric_anomalies": metric_anomalies,
        "error_logs": error_logs,
        "deployments": deployments,
        "sla_budget_minutes": 12.0,
        "max_rollback_risk": 0.50,
    }


def run_rca_topology(
    topology_name: str,
    goo: GraphOfOperations,
    scenario: dict[str, Any],
    *,
    seed: int,
    noise_level: float,
) -> dict[str, Any]:
    """Execute a specific GraphOfOperations topology on a pre-validated incident scenario."""
    controller = Controller(
        graph_of_operations=goo,
        prompter=RCAPrompter(),
        parser=RCAParser(),
        evaluator=RCAEvaluator(),
        llm=OfflineRCABackend(seed=seed, noise_level=noise_level),
    )
    execution = controller.run({"stage": "seed", "stream": None, "scenario": scenario})
    best = execution.best_thought
    graph_stats = summarize_execution(execution)

    combined = compute_combined_evidence(scenario)
    best_observable_root = select_best_observable_root(combined)
    chosen_root = best.state.get("root_service")
    plan = deep_copy_json(best.state.get("remediation_plan", []))
    total_minutes = round(sum(float(st.get("minutes", 0.0)) for st in plan), 3)
    total_risk = round(sum(float(st.get("risk", 0.0)) for st in plan), 4)

    return {
        "topology": topology_name,
        "root_service": chosen_root,
        "matches_top_observable_root": bool(chosen_root == best_observable_root),
        "corroborated_streams": list(
            combined[chosen_root]["corroborated_streams"]
            if chosen_root in combined
            else []
        ),
        "observable_evidence_score": (
            combined[chosen_root]["combined_score"] if chosen_root in combined else 0.0
        ),
        "remediation_plan": plan,
        "remediation_minutes": total_minutes,
        "remediation_risk": total_risk,
        "validation_feedback": str(best.metadata.get("validation_feedback", "")),
        "graph": graph_stats,
    }


def run_incident_rca_synthesis(
    scenario: Optional[dict[str, Any]] = None,
    *,
    seed: int = 42,
    noise_level: float = 0.35,
    max_refinements: int = 4,
    include_baselines: bool = True,
    scale: str = "medium",
) -> dict[str, Any]:
    """Run GoT multi-signal incident RCA synthesis (and optional CoT/ToT baselines)."""
    s_val = require_int(seed, "seed")
    noise = require_float(noise_level, "noise_level", min_value=0.0, max_value=1.0)
    max_ref = require_int(max_refinements, "max_refinements", min_value=1, max_value=12)
    if not isinstance(include_baselines, bool):
        raise ValueError("include_baselines must be a bool.")
    scale_clean = require_non_empty_str(scale, "scale").lower()
    if scale_clean not in ("small", "medium", "large"):
        raise ValueError("scale must be one of 'small', 'medium', or 'large'.")

    clean_scenario = validate_incident_scenario(
        default_incident_scenario(seed=s_val, scale=scale_clean)
        if scenario is None
        else scenario
    )

    got_out = run_rca_topology(
        "GoT",
        build_rca_got_topology(max_refinements=max_ref),
        clean_scenario,
        seed=s_val + 17,
        noise_level=noise,
    )

    baselines: dict[str, Any] = {}
    if include_baselines:
        baselines["IO"] = run_rca_topology(
            "IO",
            build_io_topology(),
            clean_scenario,
            seed=s_val + 17,
            noise_level=noise,
        )
        baselines["CoT"] = run_rca_topology(
            "CoT",
            build_cot_topology(num_steps=4),
            clean_scenario,
            seed=s_val + 17,
            noise_level=noise,
        )
        baselines["CoT+Refine"] = run_rca_topology(
            "CoT+Refine",
            build_cot_refine_topology(num_steps=4, max_refinements=max_ref),
            clean_scenario,
            seed=s_val + 17,
            noise_level=noise,
        )
        baselines["ToT"] = run_rca_topology(
            "ToT",
            build_tot_topology(depth=3, num_branches=3, keep_best=2),
            clean_scenario,
            seed=s_val + 17,
            noise_level=noise,
        )

    metrics = {
        "root_service": got_out["root_service"],
        "matches_top_observable_root": got_out["matches_top_observable_root"],
        "valid_remediation_plan": got_out["graph"]["valid"],
        "score": got_out["graph"]["score"],
        "corroborated_stream_count": len(got_out["corroborated_streams"]),
        "remediation_minutes": got_out["remediation_minutes"],
        "sla_budget_minutes": clean_scenario["sla_budget_minutes"],
        "remediation_risk": got_out["remediation_risk"],
        "thought_volume": got_out["graph"]["volume"],
        "thought_latency": got_out["graph"]["latency"],
        "volume_per_latency": got_out["graph"]["volume_per_latency"],
        "multi_parent_vertices": got_out["graph"]["multi_parent_vertices"],
        "refinement_steps": got_out["graph"]["refinement_steps"],
    }
    if include_baselines:
        metrics["cot_score"] = baselines["CoT"]["graph"]["score"]
        metrics["tot_score"] = baselines["ToT"]["graph"]["score"]
        metrics["cot_valid"] = baselines["CoT"]["graph"]["valid"]
        metrics["tot_valid"] = baselines["ToT"]["graph"]["valid"]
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
            "incident_id": clean_scenario["incident_id"],
            "got": got_out,
            "baselines": baselines,
        },
    }
