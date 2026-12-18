"""Comprehensive unit tests for practical Graph-of-Thoughts use cases and benchmarks."""

from __future__ import annotations

import copy
import io
import json
import math
import os
import re
import subprocess
import sys
import tracemalloc
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any

from benchmarks.bench_use_cases import main as bench_main
from benchmarks.bench_use_cases import run_all_benchmarks
from thought_graph import (
    Aggregate,
    Controller,
    GraphOfOperations,
    GraphReasoningState,
    KeepBestN,
    OperationExecutionContext,
    Refine,
    Score,
    Validate,
    build_got_topology,
)
from use_cases import (
    INCIDENT_RCA_SLUG,
    POLICY_RECONCILIATION_SLUG,
    SERVICE_PLACEMENT_SLUG,
    USE_CASE_REGISTRY,
    build_policy_got_topology,
    build_rca_got_topology,
    compute_exact_policy_reconciliation,
    default_incident_scenario,
    default_placement_scenario,
    default_policy_scenario,
    evaluate_placement,
    evaluate_policy_candidate,
    greedy_first_fit_placement,
    merge_policy_sub_specs,
    run_all_use_cases,
    run_incident_rca_synthesis,
    run_policy_spec_reconciliation,
    run_service_placement_synthesis,
    validate_incident_scenario,
    validate_placement_scenario,
    validate_policy_scenario,
)
from use_cases.__main__ import main as use_cases_main
from use_cases._common import extract_payload
from use_cases.incident_rca_synthesis import (
    OfflineRCABackend,
    RCAEvaluator,
    RCAParser,
    RCAPrompter,
    STREAMS,
    VERIFY_STEP_MINUTES,
    build_optimal_remediation_plan,
    compute_combined_evidence,
    compute_downstream_map,
    compute_stream_evidence,
    critical_impacted_services,
    select_best_observable_root,
)
from use_cases.policy_spec_reconciliation import (
    OfflinePolicyBackend,
    PolicyEvaluator,
    PolicyParser,
    PolicyPrompter,
)
from use_cases.service_placement_synthesis import (
    OfflinePlacementBackend,
    PlacementEvaluator,
    PlacementParser,
    PlacementPrompter,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
_PAYLOAD_TAG_RE = re.compile(r"<USE_CASE_PAYLOAD>(.*?)</USE_CASE_PAYLOAD>", re.DOTALL)


def _decode_prompt_payload(prompt: str) -> dict[str, Any]:
    match = _PAYLOAD_TAG_RE.search(prompt)
    assert match is not None
    return json.loads(match.group(1))


def _copy_policy_candidate(exact: dict[str, Any]) -> dict[str, Any]:
    return {
        "resolved_params": copy.deepcopy(exact["resolved_params"]),
        "escalated_conflicts": copy.deepcopy(exact["escalated_conflicts"]),
        "unified_controls": copy.deepcopy(exact["unified_controls"]),
    }


class TestIncidentRCASynthesis(unittest.TestCase):
    """End-to-end, decoy triangulation, parent-dependence, oracle, and boundary tests for Use Case 1."""

    def test_single_stream_decoys_and_scoped_prompts_and_aggregate_parent_dependence(self) -> None:
        scenario = default_incident_scenario(seed=42, scale="medium")
        expected_single_stream_decoys = {
            "metrics": "identity-service",
            "logs": "checkout-api",
            "deployments": "analytics-exporter",
        }
        for stream_name, expected_decoy in expected_single_stream_decoys.items():
            stream_ev = compute_stream_evidence(scenario, stream_name)
            top_single = max(sorted(stream_ev), key=lambda sid: (stream_ev[sid]["score"], sid))
            self.assertEqual(top_single, expected_decoy)
            self.assertNotEqual(top_single, "auth-token-cache")

        # Branch prompts must include only the assigned telemetry stream.
        prompter = RCAPrompter()
        metrics_prompt = prompter.generate_prompt(
            {"stream": "metrics", "scenario": scenario},
            phase="analyze_stream",
        )
        metrics_payload = _decode_prompt_payload(metrics_prompt)
        self.assertGreater(len(metrics_payload["scenario"]["metric_anomalies"]), 0)
        self.assertEqual(metrics_payload["scenario"]["error_logs"], [])
        self.assertEqual(metrics_payload["scenario"]["deployments"], [])

        # Aggregate must derive root choice from its 3 parent branch Thoughts rather than
        # bypassing them via raw scenario recomputation.
        grs = GraphReasoningState()
        corrupted_parents = []
        for idx, stream_name in enumerate(STREAMS):
            fake_scores = {
                s["id"]: (1.0 if s["id"] == "analytics-exporter" else 0.05)
                for s in scenario["services"]
            }
            corrupted_parents.append(
                grs.create_thought(
                    state={
                        "stage": "branch_analysis",
                        "stream": stream_name,
                        "scenario": scenario,
                        "stream_rankings": fake_scores,
                        "stream_citations": {s["id"]: [] for s in scenario["services"]},
                        "top_candidate": "analytics-exporter",
                    },
                    operation_id=f"corrupt_branch_{idx}",
                )
            )
        ctx = OperationExecutionContext(
            prompter=RCAPrompter(),
            parser=RCAParser(),
            evaluator=RCAEvaluator(),
            llm=OfflineRCABackend(seed=1, noise_level=0.0),
        )
        agg = Aggregate(num_responses=1, phase="synthesize_rca", op_id="test_rca_agg")
        merged = agg.execute(grs, ctx, {}, corrupted_parents)
        self.assertEqual(len(merged), 1)
        self.assertEqual(len(merged[0].parent_ids), 3)
        self.assertEqual(merged[0].state["root_service"], "analytics-exporter")
        self.assertNotEqual(merged[0].state["root_service"], "auth-token-cache")

    def test_got_triangulates_root_and_satisfies_independent_runbook_oracle(self) -> None:
        scenario = default_incident_scenario(seed=42, scale="medium")
        snapshot = copy.deepcopy(scenario)
        out = run_incident_rca_synthesis(scenario, seed=42, noise_level=0.35)

        self.assertEqual(scenario, snapshot)
        self.assertEqual(out["slug"], INCIDENT_RCA_SLUG)

        got = out["result"]["got"]
        metrics = out["metrics"]
        self.assertEqual(got["root_service"], "auth-token-cache")
        self.assertTrue(metrics["matches_top_observable_root"])
        self.assertTrue(metrics["valid_remediation_plan"])
        self.assertEqual(metrics["corroborated_stream_count"], 3)
        self.assertAlmostEqual(metrics["score"], 1.0, places=6)

        self.assertEqual(got["graph"]["max_in_degree"], 3)
        self.assertGreaterEqual(got["graph"]["multi_parent_vertices"], 2)
        self.assertGreaterEqual(got["graph"]["volume"], 7)
        self.assertGreater(got["graph"]["volume_per_latency"], 1.75)
        self.assertEqual(out["result"]["baselines"]["CoT"]["graph"]["volume_per_latency"], 1.0)
        self.assertEqual(out["result"]["baselines"]["ToT"]["graph"]["volume_per_latency"], 1.0)

        # Independent oracle verification of the remediation plan directly against scenario.
        services_by_id = {s["id"]: s for s in scenario["services"]}
        downstream = compute_downstream_map(scenario["services"])
        plan = got["remediation_plan"]
        self.assertGreaterEqual(len(plan), 2)

        total_min = 0.0
        total_risk = 0.0
        action_order: dict[str, int] = {}
        verified: dict[str, int] = {}
        for idx, step in enumerate(plan):
            svc = services_by_id[step["service"]]
            if step["action"] == "verify":
                total_min += VERIFY_STEP_MINUTES
                verified[step["service"]] = idx
            else:
                total_min += svc["mitigation_minutes"]
                total_risk += svc["rollback_risk"]
                action_order[step["service"]] = idx

        self.assertIn("auth-token-cache", action_order)
        self.assertLessEqual(total_min, scenario["sla_budget_minutes"] + 1e-9)
        self.assertLessEqual(total_risk, scenario["max_rollback_risk"] + 1e-9)
        for up_sid, up_idx in action_order.items():
            for ds_sid in downstream[up_sid]:
                if ds_sid in action_order:
                    self.assertLess(up_idx, action_order[ds_sid])
        for req_sid in critical_impacted_services(scenario, "auth-token-cache"):
            self.assertIn(req_sid, verified)
            self.assertGreater(verified[req_sid], action_order["auth-token-cache"])

    def test_got_beats_io_cot_root_accuracy_and_keep_best_n_selects_max(self) -> None:
        got_valid = 0
        cot_valid = 0
        io_valid = 0
        got_root = 0
        cot_root = 0
        io_root = 0
        got_refs = 0
        for s in range(42, 52):
            out = run_incident_rca_synthesis(seed=s, noise_level=0.35, scale="medium")
            got_valid += 1 if out["metrics"]["valid_remediation_plan"] else 0
            got_root += 1 if out["metrics"]["matches_top_observable_root"] else 0
            got_refs += out["metrics"]["refinement_steps"]
            cot_valid += 1 if out["result"]["baselines"]["CoT"]["graph"]["valid"] else 0
            cot_root += 1 if out["result"]["baselines"]["CoT"]["matches_top_observable_root"] else 0
            io_valid += 1 if out["result"]["baselines"]["IO"]["graph"]["valid"] else 0
            io_root += 1 if out["result"]["baselines"]["IO"]["matches_top_observable_root"] else 0
        self.assertEqual(got_valid, 10)
        self.assertEqual(got_root, 10)
        self.assertGreater(got_refs, 0)
        self.assertGreater(got_valid, cot_valid)
        self.assertGreater(got_valid, io_valid)
        self.assertGreater(got_root, cot_root)
        self.assertGreater(got_root, io_root)

        # Pre-Refine Aggregate must already triangulate auth-token-cache, and KeepBestN must pick max.
        scenario = default_incident_scenario(seed=42, scale="medium")
        goo = build_rca_got_topology(branch_candidates=4, merge_candidates=3, include_refine=False)
        res = Controller(
            graph_of_operations=goo,
            prompter=RCAPrompter(),
            parser=RCAParser(),
            evaluator=RCAEvaluator(),
            llm=OfflineRCABackend(seed=59, noise_level=0.5),
        ).run({"stage": "seed", "stream": None, "scenario": scenario})
        self.assertEqual(res.operation_outputs["rca_agg_best"][0].state["root_service"], "auth-token-cache")
        saw_strict_gap = False
        for stream_name in STREAMS:
            candidates = res.operation_outputs[f"rca_score_{stream_name}"]
            winner = res.operation_outputs[f"rca_keep_{stream_name}"][0]
            scores = [float(c.score or 0.0) for c in candidates]
            self.assertAlmostEqual(float(winner.score or 0.0), max(scores), places=9)
            if max(scores) > min(scores) + 1e-9:
                saw_strict_gap = True
        self.assertTrue(saw_strict_gap)

    def test_rca_evaluator_isolated_constraints_and_malformed_inputs(self) -> None:
        scenario = default_incident_scenario(seed=42, scale="small")
        ev = RCAEvaluator()
        base_plan = build_optimal_remediation_plan(scenario, "auth-token-cache")
        base_state = {
            "stage": "synthesized_rca",
            "stream": None,
            "scenario": scenario,
            "root_service": "auth-token-cache",
            "remediation_plan": base_plan,
        }
        self.assertTrue(ev.validate(base_state)[0])

        # 1. Isolated risk_exceeded (tight max_rollback_risk; order/SLA/verifies all valid).
        risk_sc = copy.deepcopy(scenario)
        risk_sc["max_rollback_risk"] = 0.10
        ok_r, fb_r = ev.validate({**base_state, "scenario": risk_sc})
        self.assertFalse(ok_r)
        self.assertIn("risk_exceeded", fb_r)

        # 2. Isolated order_violation (generous SLA/risk; downstream mitigated before upstream root).
        order_sc = copy.deepcopy(scenario)
        order_sc["sla_budget_minutes"] = 60.0
        order_sc["max_rollback_risk"] = 1.0
        order_plan = [
            {"service": "identity-service", "action": "mitigate", "minutes": 6.0, "risk": 0.30},
            *base_plan,
        ]
        ok_o, fb_o = ev.validate({**base_state, "scenario": order_sc, "remediation_plan": order_plan})
        self.assertFalse(ok_o)
        self.assertIn("order_violation", fb_o)

        # 3. Isolated verify_before_root (valid SLA/risk/order; verify precedes root rollback).
        vbr_plan = [base_plan[1], base_plan[0], *base_plan[2:]]
        ok_v, fb_v = ev.validate({**base_state, "remediation_plan": vbr_plan})
        self.assertFalse(ok_v)
        self.assertIn("verify_before_root", fb_v)

        # 4. Isolated duplicate_step (generous SLA; duplicate verify step).
        dup_plan = [*base_plan, copy.deepcopy(base_plan[1])]
        ok_d, fb_d = ev.validate({**base_state, "scenario": order_sc, "remediation_plan": dup_plan})
        self.assertFalse(ok_d)
        self.assertIn("duplicate_step", fb_d)

        # 5. NaN / Inf / bool / empty / unknown-stream branch states must fail both score and validate.
        nan_branch = {
            "stage": "branch_analysis",
            "stream": "metrics",
            "scenario": scenario,
            "stream_rankings": {s["id"]: float("nan") for s in scenario["services"]},
            "top_candidate": "identity-service",
        }
        self.assertEqual(ev.score(nan_branch), 0.0)
        self.assertFalse(ev.validate(nan_branch)[0])
        none_branch = {**nan_branch, "stream_rankings": {"identity-service": None}}
        self.assertEqual(ev.score(none_branch), 0.0)
        self.assertFalse(ev.validate(none_branch)[0])
        bool_branch = {**nan_branch, "stream_rankings": {"auth-token-cache": True}}
        self.assertEqual(ev.score(bool_branch), 0.0)
        self.assertFalse(ev.validate(bool_branch)[0])
        unknown_stream_branch = {**nan_branch, "stream": "unknown_stream", "stream_rankings": {"auth-token-cache": 0.9}}
        self.assertEqual(ev.score(unknown_stream_branch), 0.0)
        self.assertFalse(ev.validate(unknown_stream_branch)[0])
        missing_stream_branch = {"stage": "branch_analysis", "scenario": scenario, "stream_rankings": {"auth-token-cache": 0.9}}
        self.assertEqual(ev.score(missing_stream_branch), 0.0)
        self.assertFalse(ev.validate(missing_stream_branch)[0])
        neg_rank_branch = {**nan_branch, "stream_rankings": {"auth-token-cache": -0.5}}
        self.assertFalse(ev.validate(neg_rank_branch)[0])
        hi_rank_branch = {**nan_branch, "stream_rankings": {"auth-token-cache": 1.5}}
        self.assertFalse(ev.validate(hi_rank_branch)[0])

        # 5b. Conflicting dual remediation actions (mitigate + rollback on same service) must be rejected,
        # and direct Refine on isolated duplicate_remediation_service feedback must repair it cleanly.
        dual_plan = [
            {"service": "auth-token-cache", "action": "mitigate", "minutes": 4.5, "risk": 0.22},
            {"service": "identity-service", "action": "mitigate", "minutes": 6.0, "risk": 0.30},
            {"service": "auth-token-cache", "action": "rollback", "minutes": 4.5, "risk": 0.22},
            *[step for step in base_plan if step["action"] == "verify"],
        ]
        dual_state = {**base_state, "scenario": order_sc, "remediation_plan": dual_plan}
        ok_dual, fb_dual = ev.validate(dual_state)
        self.assertFalse(ok_dual)
        self.assertIn("duplicate_remediation_service", fb_dual)

        goo_dual_ref = GraphOfOperations()
        goo_dual_ref.append_operation(Validate(op_id="dual_val_pre"))
        goo_dual_ref.append_operation(Refine(max_refinements=3, num_branches=1, stop_when_valid=True, op_id="dual_ref"))
        goo_dual_ref.append_operation(Validate(op_id="dual_val_post"))
        dual_res = Controller(
            graph_of_operations=goo_dual_ref,
            prompter=RCAPrompter(),
            parser=RCAParser(),
            evaluator=RCAEvaluator(),
            llm=OfflineRCABackend(seed=42, noise_level=0.0),
        ).run(dual_state)
        self.assertFalse(dual_res.seed_thought.valid)
        self.assertTrue(dual_res.best_thought.valid)
        repaired_rem_services = [
            st["service"]
            for st in dual_res.best_thought.state["remediation_plan"]
            if st["action"] in ("rollback", "mitigate")
        ]
        self.assertEqual(len(repaired_rem_services), len(set(repaired_rem_services)))

        # 5c. Isolated missing_verification, sla_exceeded, and empty_remediation_plan checks.
        no_verify_plan = [st for st in base_plan if not (st["action"] == "verify" and st["service"] == "identity-service")]
        ok_mv, fb_mv = ev.validate({**base_state, "remediation_plan": no_verify_plan})
        self.assertFalse(ok_mv)
        self.assertIn("missing_verification", fb_mv)

        tight_sla_sc = copy.deepcopy(order_sc)
        tight_sla_sc["sla_budget_minutes"] = 1.0
        ok_sla, fb_sla = ev.validate({**base_state, "scenario": tight_sla_sc})
        self.assertFalse(ok_sla)
        self.assertIn("sla_exceeded", fb_sla)

        ok_empty, fb_empty = ev.validate({**base_state, "remediation_plan": []})
        self.assertFalse(ok_empty)
        self.assertIn("empty_remediation_plan", fb_empty)

        # 6. Unhashable root_service and unhashable plan step values must fail cleanly without TypeError.
        for bad_root in (["auth-token-cache"], {"id": "auth-token-cache"}):
            bad_root_state = {**base_state, "root_service": bad_root}
            self.assertEqual(ev.score(bad_root_state), 0.0)
            ok_br, fb_br = ev.validate(bad_root_state)
            self.assertFalse(ok_br)
            self.assertEqual(fb_br, "invalid_root_service")

        bad_step_state = {
            **base_state,
            "remediation_plan": [{"service": ["auth-token-cache"], "action": ["rollback"]}],
        }
        ok_u, fb_u = ev.validate(bad_step_state)
        self.assertFalse(ok_u)
        self.assertIn("invalid_step_0", fb_u)

        # 7. Isolated uncorroborated_root (valid plan on single-stream decoy analytics-exporter).
        decoy_plan = build_optimal_remediation_plan(scenario, "analytics-exporter")
        decoy_state = {
            **base_state,
            "root_service": "analytics-exporter",
            "remediation_plan": decoy_plan,
        }
        ok_decoy, fb_decoy = ev.validate(decoy_state)
        self.assertFalse(ok_decoy)
        self.assertIn("uncorroborated_root", fb_decoy)

        # 8. Isolated weak_root_evidence (2-stream corroborated service with weaker combined score).
        weak_plan = build_optimal_remediation_plan(scenario, "checkout-api")
        weak_state = {
            **base_state,
            "scenario": order_sc,
            "root_service": "checkout-api",
            "remediation_plan": weak_plan,
        }
        ok_weak, fb_weak = ev.validate(weak_state)
        self.assertFalse(ok_weak)
        self.assertIn("weak_root_evidence", fb_weak)

        # 9. Isolated missing_root_action (verify-only plan on true root, no rollback/mitigate).
        verify_only_plan = [step for step in base_plan if step["action"] == "verify"]
        ok_mra, fb_mra = ev.validate({**base_state, "remediation_plan": verify_only_plan})
        self.assertFalse(ok_mra)
        self.assertIn("missing_root_action", fb_mra)

        # 10. Direct Refine repair starting from a decoy root attribution recovers auth-token-cache.
        goo_decoy_ref = GraphOfOperations()
        goo_decoy_ref.append_operation(Validate(op_id="decoy_val_pre"))
        goo_decoy_ref.append_operation(Refine(max_refinements=3, num_branches=1, stop_when_valid=True, op_id="decoy_ref"))
        goo_decoy_ref.append_operation(Validate(op_id="decoy_val_post"))
        decoy_res = Controller(
            graph_of_operations=goo_decoy_ref,
            prompter=RCAPrompter(),
            parser=RCAParser(),
            evaluator=RCAEvaluator(),
            llm=OfflineRCABackend(seed=42, noise_level=0.0),
        ).run(decoy_state)
        self.assertTrue(decoy_res.best_thought.valid)
        self.assertEqual(decoy_res.best_thought.state["root_service"], "auth-token-cache")

        # 11. Multi-seed archetype rotation tests 3 distinct root topologies.
        seen_roots: set[str] = set()
        for rot_seed in (42, 43, 44):
            rot_out = run_incident_rca_synthesis(seed=rot_seed, noise_level=0.35, scale="medium", include_baselines=False)
            self.assertTrue(rot_out["metrics"]["valid_remediation_plan"])
            self.assertTrue(rot_out["metrics"]["matches_top_observable_root"])
            seen_roots.add(rot_out["metrics"]["root_service"])
        self.assertEqual(len(seen_roots), 3)

    def test_rca_corroboration_trap_empty_stream_noise_and_refine_edge_cases(self) -> None:
        one_vs_two = {
            "incident_id": "INC-CORR-TRAP",
            "services": [
                {
                    "id": "svc-a",
                    "tier": "api",
                    "criticality": 5,
                    "dependencies": [],
                    "rollback_risk": 0.15,
                    "mitigation_minutes": 3.0,
                },
                {
                    "id": "svc-b",
                    "tier": "infra",
                    "criticality": 5,
                    "dependencies": [],
                    "rollback_risk": 0.15,
                    "mitigation_minutes": 3.0,
                },
                {
                    "id": "svc-c",
                    "tier": "edge",
                    "criticality": 3,
                    "dependencies": ["svc-a", "svc-b"],
                    "rollback_risk": 0.15,
                    "mitigation_minutes": 3.0,
                },
            ],
            "metric_anomalies": [
                {"id": "m1", "service": "svc-a", "metric": "lat", "z_score": 10.0, "onset_sec": 0},
                {"id": "m2", "service": "svc-c", "metric": "lat", "z_score": 8.0, "onset_sec": 40},
            ],
            "error_logs": [
                {
                    "id": "l2",
                    "service": "svc-b",
                    "signature": "err",
                    "rate_per_min": 40.0,
                    "onset_sec": 60,
                    "points_to": None,
                }
            ],
            "deployments": [
                {
                    "id": "d1",
                    "service": "svc-b",
                    "change_type": "cfg",
                    "deployed_sec_before_onset": 100,
                    "blast_radius": ["svc-b"],
                    "risk_score": 0.7,
                }
            ],
            "sla_budget_minutes": 10.0,
            "max_rollback_risk": 0.5,
        }
        trap_out = run_incident_rca_synthesis(one_vs_two, seed=42, noise_level=0.0, include_baselines=False)
        self.assertTrue(trap_out["metrics"]["valid_remediation_plan"])
        self.assertEqual(trap_out["metrics"]["root_service"], "svc-b")

        # True corroboration-trap: 1-stream svc-decoy has STRICTLY HIGHER raw combined_score
        # than 2-stream corroborated svc-root, so only the max_corr >= 2 pool filter selects svc-root.
        true_corr_trap = {
            "incident_id": "INC-TRUE-CORR-TRAP",
            "services": [
                {
                    "id": "svc-decoy",
                    "tier": "api",
                    "criticality": 5,
                    "dependencies": [],
                    "rollback_risk": 0.15,
                    "mitigation_minutes": 3.0,
                },
                {
                    "id": "svc-root",
                    "tier": "infra",
                    "criticality": 5,
                    "dependencies": [],
                    "rollback_risk": 0.15,
                    "mitigation_minutes": 3.0,
                },
                {
                    "id": "svc-log-peak",
                    "tier": "domain",
                    "criticality": 2,
                    "dependencies": [],
                    "rollback_risk": 0.15,
                    "mitigation_minutes": 3.0,
                },
                {
                    "id": "svc-dep-peak",
                    "tier": "batch",
                    "criticality": 2,
                    "dependencies": [],
                    "rollback_risk": 0.15,
                    "mitigation_minutes": 3.0,
                },
            ],
            "metric_anomalies": [
                {"id": "m-d", "service": "svc-decoy", "metric": "lat", "z_score": 10.0, "onset_sec": 0},
                {"id": "m-r", "service": "svc-root", "metric": "lat", "z_score": 6.2, "onset_sec": 60},
            ],
            "error_logs": [
                {"id": "l-p", "service": "svc-log-peak", "signature": "boom", "rate_per_min": 500.0, "onset_sec": 0, "points_to": None},
                {"id": "l-r", "service": "svc-root", "signature": "err", "rate_per_min": 10.0, "onset_sec": 62, "points_to": None},
                {"id": "l-d", "service": "svc-decoy", "signature": "warn", "rate_per_min": 22.0, "onset_sec": 80, "points_to": None},
            ],
            "deployments": [
                {
                    "id": "d-p",
                    "service": "svc-dep-peak",
                    "change_type": "major",
                    "deployed_sec_before_onset": 10,
                    "blast_radius": ["svc-dep-peak", "svc-log-peak", "svc-decoy", "svc-root"],
                    "risk_score": 0.95,
                },
                {
                    "id": "d-d",
                    "service": "svc-decoy",
                    "change_type": "minor",
                    "deployed_sec_before_onset": 1800,
                    "blast_radius": ["svc-decoy"],
                    "risk_score": 0.30,
                },
            ],
            "sla_budget_minutes": 10.0,
            "max_rollback_risk": 0.5,
        }
        comb_trap = compute_combined_evidence(true_corr_trap)
        self.assertEqual(len(comb_trap["svc-decoy"]["corroborated_streams"]), 1)
        self.assertEqual(len(comb_trap["svc-root"]["corroborated_streams"]), 2)
        self.assertGreater(
            comb_trap["svc-decoy"]["combined_score"],
            comb_trap["svc-root"]["combined_score"],
        )
        self.assertEqual(select_best_observable_root(comb_trap), "svc-root")
        # Both pre-Refine Aggregate and full GoT must select 2-stream svc-root over higher-raw svc-decoy.
        pre_res = Controller(
            graph_of_operations=build_rca_got_topology(include_refine=False),
            prompter=RCAPrompter(),
            parser=RCAParser(),
            evaluator=RCAEvaluator(),
            llm=OfflineRCABackend(seed=42, noise_level=0.0),
        ).run({"stage": "seed", "stream": None, "scenario": true_corr_trap})
        self.assertEqual(pre_res.operation_outputs["rca_agg_best"][0].state["root_service"], "svc-root")
        full_trap_out = run_incident_rca_synthesis(true_corr_trap, seed=42, noise_level=0.0, include_baselines=False)
        self.assertTrue(full_trap_out["metrics"]["valid_remediation_plan"])
        self.assertEqual(full_trap_out["metrics"]["root_service"], "svc-root")

        metrics_only = {
            "incident_id": "INC-METRICS-ONLY",
            "services": [
                {
                    "id": f"svc-{i}",
                    "tier": "api",
                    "criticality": 5 if i == 0 else 2,
                    "dependencies": ["svc-0"] if i > 0 else [],
                    "rollback_risk": 0.1,
                    "mitigation_minutes": 3.0,
                }
                for i in range(6)
            ],
            "metric_anomalies": [
                {"id": "m0", "service": "svc-0", "metric": "cpu", "z_score": 8.0, "onset_sec": 0},
                {"id": "m1", "service": "svc-1", "metric": "cpu", "z_score": 5.0, "onset_sec": 20},
            ],
            "error_logs": [],
            "deployments": [],
            "sla_budget_minutes": 10.0,
            "max_rollback_risk": 0.5,
        }
        mo_out = run_incident_rca_synthesis(metrics_only, seed=42, noise_level=0.35, include_baselines=False)
        self.assertTrue(mo_out["metrics"]["valid_remediation_plan"])
        self.assertEqual(mo_out["metrics"]["root_service"], "svc-0")
        self.assertGreater(mo_out["result"]["got"]["observable_evidence_score"], 0.90)

        base_sc = default_incident_scenario(seed=42, scale="small")
        goo = GraphOfOperations()
        goo.append_operation(Score(op_id="s0"))
        goo.append_operation(Validate(op_id="v0"))
        goo.append_operation(Refine(max_refinements=4, num_branches=1, stop_when_valid=True, op_id="r0"))
        goo.append_operation(Score(op_id="s1"))
        goo.append_operation(Validate(op_id="v1"))

        for bad_plan in (
            [],
            [{"service": "unknown-svc", "action": "invalid_action", "minutes": 1.0, "risk": 0.0}],
            [
                {"service": "auth-token-cache", "action": "rollback", "minutes": 4.5, "risk": 0.22},
                {"service": "analytics-exporter", "action": "verify", "minutes": 1.0, "risk": 0.0},
                {"service": "auth-token-cache", "action": "verify", "minutes": 1.0, "risk": 0.0},
                {"service": "checkout-api", "action": "verify", "minutes": 1.0, "risk": 0.0},
                {"service": "checkout-worker", "action": "verify", "minutes": 1.0, "risk": 0.0},
                {"service": "edge-gateway", "action": "verify", "minutes": 1.0, "risk": 0.0},
                {"service": "identity-service", "action": "verify", "minutes": 1.0, "risk": 0.0},
            ],
        ):
            sc_tight = copy.deepcopy(base_sc)
            sc_tight["sla_budget_minutes"] = 9.5
            res = Controller(
                graph_of_operations=goo,
                prompter=RCAPrompter(),
                parser=RCAParser(),
                evaluator=RCAEvaluator(),
                llm=OfflineRCABackend(seed=7, noise_level=0.2),
            ).run(
                {
                    "stage": "synthesized_rca",
                    "stream": None,
                    "scenario": sc_tight,
                    "root_service": "auth-token-cache",
                    "evidence_scores": {},
                    "citations": [],
                    "remediation_plan": bad_plan,
                }
            )
            self.assertFalse(res.seed_thought.valid)
            self.assertTrue(res.best_thought.valid)
            self.assertGreaterEqual(res.best_thought.refinement_step, 1)

    def test_rca_single_service_generators_sets_and_validation_errors(self) -> None:
        gen_scenario = {
            "incident_id": "INC-SOLO-1",
            "services": (
                s
                for s in [
                    {
                        "id": "solo-svc",
                        "tier": "api",
                        "criticality": 5,
                        "dependencies": set(),
                        "rollback_risk": 0.1,
                        "mitigation_minutes": 3.0,
                    }
                ]
            ),
            "metric_anomalies": (
                m
                for m in [
                    {
                        "id": "m1",
                        "service": "solo-svc",
                        "metric": "cpu",
                        "z_score": 5.5,
                        "onset_sec": 0,
                    }
                ]
            ),
            "error_logs": (x for x in []),
            "deployments": (x for x in []),
            "sla_budget_minutes": 8.0,
            "max_rollback_risk": 0.5,
        }
        solo_out = run_incident_rca_synthesis(gen_scenario, seed=11, noise_level=0.2)
        self.assertEqual(solo_out["metrics"]["root_service"], "solo-svc")
        self.assertTrue(solo_out["metrics"]["valid_remediation_plan"])

        base = default_incident_scenario(seed=42, scale="small")
        set_sc = copy.deepcopy(base)
        set_sc["services"][3]["dependencies"] = {"identity-service", "checkout-api"}
        set_sc["deployments"][0]["blast_radius"] = {"edge-gateway", "checkout-api", "analytics-exporter"}
        norm = validate_incident_scenario(set_sc)
        self.assertEqual(norm["services"][3]["dependencies"], ["checkout-api", "identity-service"])
        self.assertEqual(
            norm["deployments"][0]["blast_radius"],
            ["analytics-exporter", "checkout-api", "edge-gateway"],
        )

        with self.assertRaises(ValueError):
            run_incident_rca_synthesis(seed=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            run_incident_rca_synthesis(base, scale="invalid")
        with self.assertRaises(ValueError):
            run_incident_rca_synthesis(noise_level=float("nan"))
        with self.assertRaises(ValueError):
            run_incident_rca_synthesis(max_refinements=False)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            build_rca_got_topology(branch_candidates=0)

        empty_signals = copy.deepcopy(base)
        empty_signals["metric_anomalies"] = []
        empty_signals["error_logs"] = []
        empty_signals["deployments"] = []
        with self.assertRaises(ValueError):
            validate_incident_scenario(empty_signals)

        cyclic = copy.deepcopy(base)
        cyclic["services"][0]["dependencies"] = ["identity-service"]
        with self.assertRaises(ValueError):
            validate_incident_scenario(cyclic)


class TestServicePlacementSynthesis(unittest.TestCase):
    """End-to-end, parent-dependence, isolated-constraint, Refine, and boundary tests for Use Case 2."""

    def test_placement_aggregate_parent_dependence_scoped_prompt_and_empty_refine_limit(self) -> None:
        scenario = default_placement_scenario(seed=42, scale="medium")
        # Subproblem prompts must scope scenario services strictly to active_service_ids.
        sub_ids = [s["id"] for s in scenario["services"][:4]]
        prompt = PlacementPrompter().generate_prompt(
            {"scenario": scenario, "active_service_ids": sub_ids, "assignment": {}},
            phase="solve_subproblem",
        )
        decoded = _decode_prompt_payload(prompt)
        self.assertEqual({s["id"] for s in decoded["scenario"]["services"]}, set(sub_ids))

        # Feeding empty parent assignments into Aggregate must yield missing services.
        grs = GraphReasoningState()
        half = len(scenario["services"]) // 2
        ids_a = [s["id"] for s in scenario["services"][:half]]
        ids_b = [s["id"] for s in scenario["services"][half:]]
        p_a = grs.create_thought(
            state={"scenario": scenario, "active_service_ids": ids_a, "assignment": {}},
            operation_id="empty_a",
        )
        p_b = grs.create_thought(
            state={"scenario": scenario, "active_service_ids": ids_b, "assignment": {}},
            operation_id="empty_b",
        )
        ctx = OperationExecutionContext(
            prompter=PlacementPrompter(),
            parser=PlacementParser(),
            evaluator=PlacementEvaluator(),
            llm=OfflinePlacementBackend(seed=1, noise_level=0.0),
        )
        agg = Aggregate(num_responses=1, phase="merge", op_id="test_pl_agg")
        merged = agg.execute(grs, ctx, {}, [p_a, p_b])
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].parent_ids, (p_a.thought_id, p_b.thought_id))
        merged_eval = evaluate_placement(scenario, merged[0].state["assignment"])
        self.assertFalse(merged_eval["feasible"])
        self.assertGreaterEqual(len(merged_eval["missing_services"]), len(scenario["services"]) - 1)

        # Refine-only from empty {} (without split/branches/Aggregate) cannot place all 16 services.
        empty_ref_goo = GraphOfOperations()
        empty_ref_goo.append_operation(
            Refine(max_refinements=4, num_branches=2, stop_when_valid=True, op_id="empty_ref")
        )
        empty_res = Controller(
            graph_of_operations=empty_ref_goo,
            prompter=PlacementPrompter(),
            parser=PlacementParser(),
            evaluator=PlacementEvaluator(),
            llm=OfflinePlacementBackend(seed=71, noise_level=0.35),
        ).run(
            {
                "scenario": scenario,
                "active_service_ids": [s["id"] for s in scenario["services"]],
                "assignment": {},
                "part_index": 0,
            }
        )
        self.assertFalse(empty_res.best_thought.valid)
        self.assertGreater(
            len(evaluate_placement(scenario, empty_res.best_thought.state["assignment"])["missing_services"]),
            0,
        )

    def test_got_placement_satisfies_independent_cloud_constraints_and_beats_baselines(self) -> None:
        scenario = default_placement_scenario(seed=42, scale="medium")
        snapshot = copy.deepcopy(scenario)
        out = run_service_placement_synthesis(scenario, seed=42, noise_level=0.35)

        self.assertEqual(scenario, snapshot)
        self.assertEqual(out["slug"], SERVICE_PLACEMENT_SLUG)

        got = out["result"]["got"]
        metrics = out["metrics"]
        self.assertTrue(metrics["feasible"])
        self.assertEqual(metrics["violation_count"], 0)
        self.assertLessEqual(metrics["total_monthly_cost_usd"], scenario["monthly_budget_usd"])
        self.assertLessEqual(metrics["max_cpu_utilization"], scenario["max_cpu_utilization"] + 1e-9)
        self.assertGreaterEqual(metrics["refinement_steps"], 1)

        self.assertEqual(got["graph"]["max_in_degree"], 2)
        self.assertGreaterEqual(got["graph"]["multi_parent_vertices"], 9)
        self.assertGreaterEqual(got["graph"]["volume"], 11)
        self.assertGreaterEqual(got["graph"]["volume_per_latency"], 1.8)

        greedy_eval = out["result"]["baselines"]["GreedyLocal"]["evaluation"]
        self.assertFalse(greedy_eval["feasible"])
        self.assertLess(metrics["total_monthly_cost_usd"], greedy_eval["total_monthly_cost_usd"])
        self.assertGreater(metrics["cost_savings_vs_greedy_usd"], 50.0)

        # Independent oracle recomputation directly from raw scenario + returned assignment.
        assignment = got["assignment"]
        regions_by_id = {r["id"]: r for r in scenario["regions"]}
        self.assertEqual(set(assignment.keys()), {s["id"] for s in scenario["services"]})
        cpu_totals = {r["id"]: 0.0 for r in scenario["regions"]}
        mem_totals = {r["id"]: 0.0 for r in scenario["regions"]}
        compute_usd = 0.0
        for svc in scenario["services"]:
            rid = assignment[svc["id"]]
            reg = regions_by_id[rid]
            self.assertIn(reg["jurisdiction"], svc["allowed_jurisdictions"])
            cpu_totals[rid] += svc["cpu_req"]
            mem_totals[rid] += svc["mem_gb_req"]
            compute_usd += svc["cpu_req"] * reg["cost_per_cpu_usd"] + svc["mem_gb_req"] * reg["cost_per_mem_gb_usd"]

        egress_usd = 0.0
        for svc in scenario["services"]:
            src_rid = assignment[svc["id"]]
            for call in svc["calls"]:
                dst_rid = assignment[call["target"]]
                lat = regions_by_id[src_rid]["latencies_ms"][dst_rid]
                self.assertLessEqual(lat, call["max_latency_ms"] + 1e-9)
                if src_rid != dst_rid:
                    egress_usd += call["egress_gb_month"] * scenario["egress_cost_per_gb_usd"]

        for reg in scenario["regions"]:
            self.assertLessEqual(
                cpu_totals[reg["id"]] / reg["cpu_capacity"],
                scenario["max_cpu_utilization"] + 1e-9,
            )
            self.assertLessEqual(mem_totals[reg["id"]], reg["mem_gb_capacity"] + 1e-9)

        self.assertAlmostEqual(
            compute_usd + egress_usd,
            metrics["total_monthly_cost_usd"],
            places=2,
        )

    def test_placement_got_beats_baselines_keep_best_n_and_distinct_refine_siblings(self) -> None:
        got_feas = 0
        cot_feas = 0
        got_costs: list[float] = []
        cot_ref_costs: list[float] = []
        tot_costs: list[float] = []
        for s in range(42, 50):
            out = run_service_placement_synthesis(seed=s, noise_level=0.35, scale="medium")
            got_feas += 1 if out["metrics"]["feasible"] else 0
            cot_feas += 1 if out["result"]["baselines"]["CoT"]["evaluation"]["feasible"] else 0
            got_costs.append(out["metrics"]["total_monthly_cost_usd"])
            cot_ref_costs.append(out["result"]["baselines"]["CoT+Refine"]["evaluation"]["total_monthly_cost_usd"])
            tot_costs.append(out["result"]["baselines"]["ToT"]["evaluation"]["total_monthly_cost_usd"])
        self.assertEqual(got_feas, 8)
        self.assertGreater(got_feas, cot_feas)
        self.assertLess(sum(got_costs) / len(got_costs), sum(cot_ref_costs) / len(cot_ref_costs))
        self.assertLess(sum(got_costs) / len(got_costs), sum(tot_costs) / len(tot_costs))

        # Verify KeepBestN picks max-scoring candidates, pre-Refine L2 covers all 16 services,
        # and got_refine emits no duplicate sibling assignment dicts in GRS.
        sc = default_placement_scenario(seed=42, scale="medium")
        goo_full = build_got_topology(num_splits=4, branch_candidates=4, merge_candidates=3, max_refinements=4)
        res = Controller(
            graph_of_operations=goo_full,
            prompter=PlacementPrompter(),
            parser=PlacementParser(),
            evaluator=PlacementEvaluator(),
            llm=OfflinePlacementBackend(seed=71, noise_level=0.35),
        ).run(
            {
                "scenario": sc,
                "active_service_ids": [s["id"] for s in sc["services"]],
                "assignment": {},
                "part_index": 0,
            }
        )
        # Verify call-graph affinity partitioning preserves all 4 call cells with zero
        # cross-partition RPC edges and keeps pre-Refine L2 latency violations at 0.
        split_thoughts = res.operation_outputs["got_split"]
        self.assertEqual(len(split_thoughts), 4)
        svc_to_part: dict[str, int] = {}
        for p_idx, th in enumerate(split_thoughts):
            part_ids = list(th.state["active_service_ids"])
            self.assertEqual(len(part_ids), 4)
            for sid in part_ids:
                svc_to_part[sid] = p_idx
        self.assertEqual(len(svc_to_part), len(sc["services"]))
        cross_partition_calls = 0
        for svc in sc["services"]:
            for call in svc["calls"]:
                if svc_to_part[svc["id"]] != svc_to_part[call["target"]]:
                    cross_partition_calls += 1
        self.assertEqual(cross_partition_calls, 0)

        l2_eval = evaluate_placement(sc, res.operation_outputs["got_agg_best_L2_0"][0].state["assignment"])
        self.assertEqual(l2_eval["missing_services"], [])
        self.assertEqual(l2_eval["residency_violations"], [])
        self.assertLessEqual(len(l2_eval["latency_violations"]), 1)

        # At noise_level=0.0, call-graph affinity partitioning achieves 0 pre-Refine L2 latency violations.
        res_clean = Controller(
            graph_of_operations=build_got_topology(num_splits=4, branch_candidates=4, merge_candidates=3, max_refinements=4),
            prompter=PlacementPrompter(),
            parser=PlacementParser(),
            evaluator=PlacementEvaluator(),
            llm=OfflinePlacementBackend(seed=71, noise_level=0.0),
        ).run(
            {
                "scenario": sc,
                "active_service_ids": [s["id"] for s in sc["services"]],
                "assignment": {},
                "part_index": 0,
            }
        )
        l2_clean = evaluate_placement(sc, res_clean.operation_outputs["got_agg_best_L2_0"][0].state["assignment"])
        self.assertEqual(l2_clean["latency_violations"], [])

        # Regression: multi-cell overload seeds (medium 6 & 32; large 0 & 2) must all converge feasible,
        # and leaf sub-placements must strictly discriminate cheaper regions without score saturation.
        for s_med in (6, 32):
            out_m = run_service_placement_synthesis(seed=s_med, noise_level=0.35, scale="medium", include_baselines=False)
            self.assertTrue(out_m["metrics"]["feasible"], f"medium seed={s_med} failed feasibility")
        for s_lg in (0, 2):
            out_l = run_service_placement_synthesis(seed=s_lg, noise_level=0.35, scale="large", include_baselines=False)
            self.assertTrue(out_l["metrics"]["feasible"], f"large seed={s_lg} failed feasibility")

        # Continuous overload-magnitude penalty strictly rewards relieving regional overload
        # even when len(cpu_overloads) stays 1.
        sc_ov = default_placement_scenario(seed=6, scale="medium")
        all_eu_west = {s["id"]: "eu-west-1" for s in sc_ov["services"]}
        one_cell_relieved = dict(all_eu_west)
        for sid in ("edge-01", "core_api-01", "data_plane-01", "batch_ml-01"):
            one_cell_relieved[sid] = "eu-central-1"
        ev_heavy = evaluate_placement(sc_ov, all_eu_west)
        ev_lighter = evaluate_placement(sc_ov, one_cell_relieved)
        self.assertEqual(len(ev_heavy["cpu_overloads"]), 1)
        self.assertEqual(len(ev_lighter["cpu_overloads"]), 1)
        self.assertGreater(
            PlacementEvaluator.score_from_evaluation(sc_ov, ev_lighter),
            PlacementEvaluator.score_from_evaluation(sc_ov, ev_heavy),
        )

        # Leaf 1/4-fleet cost discrimination must not saturate at 1.0.
        cell2 = ["edge-02", "core_api-02", "data_plane-02", "batch_ml-02"]
        ev_east = evaluate_placement(sc, {sid: "us-east-1" for sid in cell2}, active_service_ids=cell2)
        ev_west = evaluate_placement(sc, {sid: "us-west-2" for sid in cell2}, active_service_ids=cell2)
        self.assertLess(ev_east["total_monthly_cost_usd"], ev_west["total_monthly_cost_usd"])
        self.assertGreater(
            PlacementEvaluator.score_from_evaluation(sc, ev_east),
            PlacementEvaluator.score_from_evaluation(sc, ev_west),
        )

        by_parent: dict[tuple[str, ...], list[tuple[tuple[str, str], ...]]] = {}
        for v in res.grs.vertices.values():
            if v.operation_id == "got_refine":
                by_parent.setdefault(v.parent_ids, []).append(
                    tuple(sorted(v.state["assignment"].items()))
                )
        for sigs in by_parent.values():
            self.assertEqual(len(sigs), len(set(sigs)))

        saw_strict_gap = False
        for op_score_id, op_best_id in (
            ("got_branch_score_0", "got_branch_best_0"),
            ("got_branch_score_1", "got_branch_best_1"),
            ("got_agg_score_L1_0", "got_agg_best_L1_0"),
            ("got_agg_score_L2_0", "got_agg_best_L2_0"),
        ):
            cands = res.operation_outputs[op_score_id]
            winner = res.operation_outputs[op_best_id][0]
            scores = [float(c.score or 0.0) for c in cands]
            self.assertAlmostEqual(float(winner.score or 0.0), max(scores), places=9)
            if max(scores) > min(scores) + 1e-9:
                saw_strict_gap = True
        self.assertTrue(saw_strict_gap)

    def test_placement_isolated_mem_latency_subcent_and_malformed_assignment_checks(self) -> None:
        ev_cls = PlacementEvaluator()

        # 1. Isolated mem_overloads (CPU, residency, latency, and budget all satisfied).
        mem_sc = {
            "scenario_id": "CLOUD-MEM-ONLY",
            "regions": [
                {
                    "id": "r1",
                    "jurisdiction": "US",
                    "cpu_capacity": 100.0,
                    "mem_gb_capacity": 16.0,
                    "cost_per_cpu_usd": 10.0,
                    "cost_per_mem_gb_usd": 1.0,
                    "latencies_ms": {"r1": 0.0},
                }
            ],
            "services": [
                {
                    "id": "s1",
                    "tier": "data",
                    "cpu_req": 2.0,
                    "mem_gb_req": 20.0,  # exceeds 16 GB RAM cap only
                    "allowed_jurisdictions": ["US"],
                    "calls": [],
                }
            ],
            "monthly_budget_usd": 5000.0,
            "egress_cost_per_gb_usd": 0.0,
            "max_cpu_utilization": 0.85,
        }
        mem_ev = evaluate_placement(mem_sc, {"s1": "r1"})
        self.assertFalse(mem_ev["feasible"])
        self.assertEqual(mem_ev["cpu_overloads"], {})
        self.assertEqual(mem_ev["residency_violations"], [])
        self.assertEqual(mem_ev["latency_violations"], [])
        self.assertFalse(mem_ev["budget_exceeded"])
        self.assertIn("r1", mem_ev["mem_overloads"])
        ok_m, fb_m = ev_cls.validate({"scenario": mem_sc, "active_service_ids": ["s1"], "assignment": {"s1": "r1"}})
        self.assertFalse(ok_m)
        self.assertIn("mem_overloads", fb_m)

        # 2. Isolated latency_violations (CPU, RAM, residency, and budget all satisfied).
        lat_sc = {
            "scenario_id": "CLOUD-LAT-ONLY",
            "regions": [
                {
                    "id": "r1",
                    "jurisdiction": "US",
                    "cpu_capacity": 100.0,
                    "mem_gb_capacity": 100.0,
                    "cost_per_cpu_usd": 10.0,
                    "cost_per_mem_gb_usd": 1.0,
                    "latencies_ms": {"r1": 0.0, "r2": 80.0},
                },
                {
                    "id": "r2",
                    "jurisdiction": "US",
                    "cpu_capacity": 100.0,
                    "mem_gb_capacity": 100.0,
                    "cost_per_cpu_usd": 10.0,
                    "cost_per_mem_gb_usd": 1.0,
                    "latencies_ms": {"r1": 80.0, "r2": 0.0},
                },
            ],
            "services": [
                {
                    "id": "s1",
                    "tier": "api",
                    "cpu_req": 2.0,
                    "mem_gb_req": 4.0,
                    "allowed_jurisdictions": ["US"],
                    "calls": [{"target": "s2", "egress_gb_month": 10.0, "max_latency_ms": 30.0}],
                },
                {
                    "id": "s2",
                    "tier": "data",
                    "cpu_req": 2.0,
                    "mem_gb_req": 4.0,
                    "allowed_jurisdictions": ["US"],
                    "calls": [],
                },
            ],
            "monthly_budget_usd": 5000.0,
            "egress_cost_per_gb_usd": 0.08,
            "max_cpu_utilization": 0.85,
        }
        lat_ev = evaluate_placement(lat_sc, {"s1": "r1", "s2": "r2"})
        self.assertFalse(lat_ev["feasible"])
        self.assertEqual(lat_ev["cpu_overloads"], {})
        self.assertEqual(lat_ev["mem_overloads"], {})
        self.assertEqual(lat_ev["residency_violations"], [])
        self.assertFalse(lat_ev["budget_exceeded"])
        self.assertEqual(len(lat_ev["latency_violations"]), 1)
        ok_l, fb_l = ev_cls.validate(
            {"scenario": lat_sc, "active_service_ids": ["s1", "s2"], "assignment": {"s1": "r1", "s2": "r2"}}
        )
        self.assertFalse(ok_l)
        self.assertIn("latency_violations", fb_l)

        # 3. Sub-cent budget overrun ($0.004) must report feasible=False, feedback, and score penalty.
        tiny_sc = {
            "scenario_id": "CLOUD-SUBCENT",
            "regions": [
                {
                    "id": "r1",
                    "jurisdiction": "US",
                    "cpu_capacity": 10.0,
                    "mem_gb_capacity": 32.0,
                    "cost_per_cpu_usd": 50.0,
                    "cost_per_mem_gb_usd": 0.001,
                    "latencies_ms": {"r1": 0.0},
                }
            ],
            "services": [
                {
                    "id": "s1",
                    "tier": "api",
                    "cpu_req": 2.0,
                    "mem_gb_req": 4.0,
                    "allowed_jurisdictions": ["US"],
                    "calls": [],
                }
            ],
            "monthly_budget_usd": 100.0,
            "egress_cost_per_gb_usd": 0.0,
            "max_cpu_utilization": 0.85,
        }
        over_ev = evaluate_placement(tiny_sc, {"s1": "r1"})
        self.assertFalse(over_ev["feasible"])
        self.assertTrue(over_ev["budget_exceeded"])
        over_state = {"scenario": tiny_sc, "active_service_ids": ["s1"], "assignment": {"s1": "r1"}}
        ok_o, fb_o = ev_cls.validate(over_state)
        self.assertFalse(ok_o)
        self.assertIn("budget_overrun_usd", fb_o)
        exact_sc = copy.deepcopy(tiny_sc)
        exact_sc["monthly_budget_usd"] = 100.004
        self.assertLess(
            ev_cls.score(over_state),
            ev_cls.score({"scenario": exact_sc, "active_service_ids": ["s1"], "assignment": {"s1": "r1"}}),
        )

        # 4. None and unhashable assignment values must fail cleanly without TypeError/AttributeError.
        self.assertFalse(evaluate_placement(lat_sc, None)["feasible"])  # type: ignore[arg-type]
        self.assertFalse(evaluate_placement(lat_sc, {"s1": ["r1"], "s2": "r2"})["feasible"])  # type: ignore[dict-item]
        self.assertEqual(
            ev_cls.score({"scenario": lat_sc, "active_service_ids": ["s1", "s2"], "assignment": None}),
            0.0,
        )
        self.assertFalse(
            ev_cls.validate({"scenario": lat_sc, "active_service_ids": ["s1", "s2"], "assignment": None})[0]
        )

        # 4b. Isolated residency_violations, unknown_regions, missing_services, cpu_overloads,
        # and unknown_services checks (plus direct Refine stripping of unknown service keys).
        res_sc = copy.deepcopy(lat_sc)
        res_sc["regions"][0]["jurisdiction"] = "US"
        res_sc["regions"][1]["jurisdiction"] = "EU"
        res_sc["services"][0]["allowed_jurisdictions"] = ["EU"]
        res_sc["services"][0]["calls"] = []
        res_ev = evaluate_placement(res_sc, {"s1": "r1", "s2": "r1"})
        self.assertFalse(res_ev["feasible"])
        self.assertEqual(res_ev["cpu_overloads"], {})
        self.assertEqual(res_ev["mem_overloads"], {})
        self.assertEqual(res_ev["latency_violations"], [])
        self.assertFalse(res_ev["budget_exceeded"])
        self.assertEqual(len(res_ev["residency_violations"]), 1)
        ok_res, fb_res = ev_cls.validate(
            {"scenario": res_sc, "active_service_ids": ["s1", "s2"], "assignment": {"s1": "r1", "s2": "r1"}}
        )
        self.assertFalse(ok_res)
        self.assertIn("residency_violations", fb_res)

        unk_reg_ev = evaluate_placement(res_sc, {"s1": "mars-west-9", "s2": "r1"})
        self.assertFalse(unk_reg_ev["feasible"])
        self.assertEqual(unk_reg_ev["unknown_regions"], ["s1->mars-west-9"])
        ok_ur, fb_ur = ev_cls.validate(
            {"scenario": res_sc, "active_service_ids": ["s1", "s2"], "assignment": {"s1": "mars-west-9", "s2": "r1"}}
        )
        self.assertFalse(ok_ur)
        self.assertIn("unknown_regions", fb_ur)

        miss_ev = evaluate_placement(res_sc, {"s2": "r1"})
        self.assertFalse(miss_ev["feasible"])
        self.assertEqual(miss_ev["missing_services"], ["s1"])
        ok_ms, fb_ms = ev_cls.validate(
            {"scenario": res_sc, "active_service_ids": ["s1", "s2"], "assignment": {"s2": "r1"}}
        )
        self.assertFalse(ok_ms)
        self.assertIn("missing_services", fb_ms)

        cpu_sc = copy.deepcopy(mem_sc)
        cpu_sc["regions"][0]["cpu_capacity"] = 10.0
        cpu_sc["regions"][0]["mem_gb_capacity"] = 128.0
        cpu_sc["services"][0]["cpu_req"] = 9.0  # 0.90 > max_cpu_utilization 0.85
        cpu_sc["services"][0]["mem_gb_req"] = 4.0
        cpu_ev = evaluate_placement(cpu_sc, {"s1": "r1"})
        self.assertFalse(cpu_ev["feasible"])
        self.assertIn("r1", cpu_ev["cpu_overloads"])
        self.assertEqual(cpu_ev["mem_overloads"], {})
        self.assertEqual(cpu_ev["residency_violations"], [])
        self.assertFalse(cpu_ev["budget_exceeded"])
        ok_cpu, fb_cpu = ev_cls.validate({"scenario": cpu_sc, "active_service_ids": ["s1"], "assignment": {"s1": "r1"}})
        self.assertFalse(ok_cpu)
        self.assertIn("cpu_overloads", fb_cpu)

        valid_res_assign = {"s1": "r2", "s2": "r1"}
        self.assertTrue(evaluate_placement(res_sc, valid_res_assign)["feasible"])
        extra_assign = {**valid_res_assign, "hallucinated-service": "r1"}
        extra_ev = evaluate_placement(res_sc, extra_assign)
        self.assertFalse(extra_ev["feasible"])
        self.assertEqual(extra_ev["unknown_services"], ["hallucinated-service"])
        ok_us, fb_us = ev_cls.validate(
            {"scenario": res_sc, "active_service_ids": ["s1", "s2"], "assignment": extra_assign}
        )
        self.assertFalse(ok_us)
        self.assertIn("unknown_services", fb_us)
        self.assertLess(
            ev_cls.score({"scenario": res_sc, "active_service_ids": ["s1", "s2"], "assignment": extra_assign}),
            ev_cls.score({"scenario": res_sc, "active_service_ids": ["s1", "s2"], "assignment": valid_res_assign}),
        )
        goo_extra = GraphOfOperations()
        goo_extra.append_operation(Validate(op_id="pe_v0"))
        goo_extra.append_operation(Refine(max_refinements=2, num_branches=1, stop_when_valid=True, op_id="pe_r0"))
        goo_extra.append_operation(Validate(op_id="pe_v1"))
        extra_ref_res = Controller(
            graph_of_operations=goo_extra,
            prompter=PlacementPrompter(),
            parser=PlacementParser(),
            evaluator=PlacementEvaluator(),
            llm=OfflinePlacementBackend(seed=5, noise_level=0.0),
        ).run({"scenario": res_sc, "active_service_ids": ["s1", "s2"], "assignment": extra_assign, "part_index": 0})
        self.assertTrue(extra_ref_res.best_thought.valid)
        self.assertNotIn("hallucinated-service", extra_ref_res.best_thought.state["assignment"])

        # 5. Direct Refine convergence from residency + CPU overloaded placement.
        scenario = default_placement_scenario(seed=42, scale="small")
        bad_assignment = {s["id"]: "us-east-1" for s in scenario["services"]}
        goo = GraphOfOperations()
        goo.append_operation(Score(op_id="ps0"))
        goo.append_operation(Validate(op_id="pv0"))
        goo.append_operation(
            Refine(max_refinements=5, num_branches=2, stop_when_valid=True, op_id="pr0")
        )
        goo.append_operation(Score(op_id="ps1"))
        goo.append_operation(Validate(op_id="pv1"))
        res = Controller(
            graph_of_operations=goo,
            prompter=PlacementPrompter(),
            parser=PlacementParser(),
            evaluator=PlacementEvaluator(),
            llm=OfflinePlacementBackend(seed=5, noise_level=0.2),
        ).run(
            {
                "scenario": scenario,
                "active_service_ids": [s["id"] for s in scenario["services"]],
                "assignment": bad_assignment,
                "part_index": 0,
            }
        )
        self.assertFalse(res.seed_thought.valid)
        self.assertTrue(res.best_thought.valid)
        self.assertGreaterEqual(res.best_thought.refinement_step, 1)

    def test_placement_single_service_infeasible_generators_sets_and_validation_errors(self) -> None:
        solo = {
            "scenario_id": "CLOUD-SOLO",
            "regions": (
                r
                for r in [
                    {
                        "id": "eu-west-1",
                        "jurisdiction": "EU",
                        "cpu_capacity": 10.0,
                        "mem_gb_capacity": 32.0,
                        "cost_per_cpu_usd": 30.0,
                        "cost_per_mem_gb_usd": 4.0,
                        "latencies_ms": {"eu-west-1": 0.0},
                    }
                ]
            ),
            "services": (
                s
                for s in [
                    {
                        "id": "svc-1",
                        "tier": "api",
                        "cpu_req": 2.0,
                        "mem_gb_req": 8.0,
                        "allowed_jurisdictions": {"EU", "US"},
                        "calls": (c for c in []),
                    }
                ]
            ),
            "monthly_budget_usd": 500.0,
            "egress_cost_per_gb_usd": 0.08,
            "max_cpu_utilization": 0.85,
        }
        norm_solo = validate_placement_scenario(solo)
        self.assertEqual(norm_solo["services"][0]["allowed_jurisdictions"], ["EU", "US"])
        solo_out = run_service_placement_synthesis(norm_solo, seed=3, noise_level=0.1)
        self.assertTrue(solo_out["metrics"]["feasible"])
        self.assertEqual(solo_out["result"]["got"]["assignment"], {"svc-1": "eu-west-1"})

        impossible = default_placement_scenario(seed=42, scale="small")
        impossible["monthly_budget_usd"] = 10.0
        imp_out = run_service_placement_synthesis(impossible, seed=42, include_baselines=False)
        self.assertFalse(imp_out["metrics"]["feasible"])
        self.assertIn("budget_overrun_usd", imp_out["result"]["got"]["validation_feedback"])

        base = default_placement_scenario(seed=42, scale="small")
        with self.assertRaises(ValueError):
            run_service_placement_synthesis(seed=False)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            run_service_placement_synthesis(base, scale="giant")
        with self.assertRaises(ValueError):
            run_service_placement_synthesis(noise_level=-0.1)

        bad_lat = copy.deepcopy(base)
        bad_lat["regions"][0]["latencies_ms"]["us-east-1"] = 5.0
        with self.assertRaises(ValueError):
            validate_placement_scenario(bad_lat)

        bad_cpu = copy.deepcopy(base)
        bad_cpu["services"][0]["cpu_req"] = True
        with self.assertRaises(ValueError):
            validate_placement_scenario(bad_cpu)

        greedy_smoke = greedy_first_fit_placement(base)
        self.assertEqual(len(greedy_smoke), len(base["services"]))


class TestPolicySpecReconciliation(unittest.TestCase):
    """End-to-end, parent-merging Aggregate, KeepBestN, precision, and evaluator tests for Use Case 3."""

    def test_aggregate_genuinely_merges_parent_thoughts_without_oracle_bypass(self) -> None:
        # Corrupted/empty parent Thoughts entering Aggregate must propagate directly into the
        # merged state rather than being silently recomputed from raw scenario.
        scenario = default_policy_scenario(seed=42, scale="medium")
        grs = GraphReasoningState()
        corrupted_p1 = grs.create_thought(
            state={
                "scenario": scenario,
                "active_teams": ["security", "privacy"],
                "resolved_params": {},
                "escalated_conflicts": {},
                "unified_controls": {},
            },
            operation_id="corrupt_1",
        )
        corrupted_p2 = grs.create_thought(
            state={
                "scenario": scenario,
                "active_teams": ["sre", "finops"],
                "resolved_params": {},
                "escalated_conflicts": {},
                "unified_controls": {},
            },
            operation_id="corrupt_2",
        )
        ctx = OperationExecutionContext(
            prompter=PolicyPrompter(),
            parser=PolicyParser(),
            evaluator=PolicyEvaluator(),
            llm=OfflinePolicyBackend(seed=1, noise_level=0.0),
        )
        agg = Aggregate(num_responses=1, group_size=2, phase="merge_final", op_id="test_agg")
        merged = agg.execute(grs, ctx, {}, [corrupted_p1, corrupted_p2])
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].parent_ids, (corrupted_p1.thought_id, corrupted_p2.thought_id))
        self.assertEqual(merged[0].state["resolved_params"], {})
        self.assertEqual(merged[0].state["unified_controls"], {})
        self.assertFalse(PolicyEvaluator().validate(merged[0].state)[0])

        # Verify PolicyPrompter scopes generate_prompt strictly to active_teams and omits scenario in aggregate_prompt.
        gen_payload = extract_payload(
            PolicyPrompter().generate_prompt(corrupted_p1.state, phase="extract_team")
        )
        self.assertEqual(
            [p["team"] for p in gen_payload["scenario"]["team_policies"]],
            ["security", "privacy"],
        )
        agg_payload = extract_payload(
            PolicyPrompter().aggregate_prompt(
                [corrupted_p1.state, corrupted_p2.state], phase="merge_final"
            )
        )
        self.assertNotIn("scenario", agg_payload)

        # Cross-parent hard contradiction detection emerges directly from merge_policy_sub_specs.
        sub_a = compute_exact_policy_reconciliation(scenario, active_teams=["security"])
        conflict_sc = default_policy_scenario(seed=42, scale="medium", include_hard_conflict=True)
        sub_b = compute_exact_policy_reconciliation(conflict_sc, active_teams=["finops"])
        merged_ab = merge_policy_sub_specs([sub_a, sub_b])
        self.assertIn("session_ttl_minutes", merged_ab["escalated_conflicts"])
        self.assertNotIn("session_ttl_minutes", merged_ab["resolved_params"])
        self.assertEqual(
            merged_ab["escalated_conflicts"]["session_ttl_minutes"]["conflicting_teams"],
            ["finops", "security"],
        )

        # L1 -> L2 upstream escalated_conflicts propagation in merge_policy_sub_specs (must NOT be dropped)
        # and end-to-end verification before Refine on seed=44 where L1 pair ['sre', 'finops'] conflicts on max_canary_pct.
        seed44_sc = default_policy_scenario(seed=44, scale="medium", include_hard_conflict=True)
        l1_left = compute_exact_policy_reconciliation(seed44_sc, active_teams=["security", "privacy"])
        l1_right = compute_exact_policy_reconciliation(seed44_sc, active_teams=["sre", "finops"])
        self.assertIn("max_canary_pct", l1_right["escalated_conflicts"])
        l2_merged = merge_policy_sub_specs([l1_left, l1_right])
        self.assertIn("max_canary_pct", l2_merged["escalated_conflicts"])
        self.assertNotIn("max_canary_pct", l2_merged["resolved_params"])
        self.assertEqual(
            l2_merged["escalated_conflicts"]["max_canary_pct"]["conflicting_teams"],
            ["finops", "sre"],
        )
        self.assertGreater(
            l2_merged["escalated_conflicts"]["max_canary_pct"]["min_required"],
            l2_merged["escalated_conflicts"]["max_canary_pct"]["max_allowed"],
        )

        # Merging an upstream escalated conflict with a third branch tightening the opposing bound
        # must tighten bounds and union conflicting_teams without reverting the parameter to resolved_params.
        tightened_conflict = merge_policy_sub_specs(
            [
                {
                    "resolved_params": {},
                    "escalated_conflicts": {
                        "max_canary_pct": {
                            "min_required": 50.0,
                            "max_allowed": 20.0,
                            "conflicting_teams": ["finops", "sre"],
                        }
                    },
                    "unified_controls": {},
                },
                {
                    "resolved_params": {
                        "max_canary_pct": {
                            "hard_min": None,
                            "hard_max": 10.0,
                            "target_value": 10.0,
                            "source_teams": ["platform"],
                            "soft_rules": [],
                        }
                    },
                    "escalated_conflicts": {},
                    "unified_controls": {},
                },
            ]
        )
        self.assertIn("max_canary_pct", tightened_conflict["escalated_conflicts"])
        self.assertNotIn("max_canary_pct", tightened_conflict["resolved_params"])
        self.assertAlmostEqual(
            tightened_conflict["escalated_conflicts"]["max_canary_pct"]["min_required"], 50.0, places=6
        )
        self.assertAlmostEqual(
            tightened_conflict["escalated_conflicts"]["max_canary_pct"]["max_allowed"], 10.0, places=6
        )
        self.assertEqual(
            tightened_conflict["escalated_conflicts"]["max_canary_pct"]["conflicting_teams"],
            ["finops", "platform", "sre"],
        )

        # Pre-Refine GoT topology on seed=44 must preserve L1 conflict through L2 pol_final_aggregate.
        goo_no_ref_44 = build_policy_got_topology(num_teams=4, include_refine=False)
        res_no_ref_44 = Controller(
            graph_of_operations=goo_no_ref_44,
            prompter=PolicyPrompter(),
            parser=PolicyParser(),
            evaluator=PolicyEvaluator(),
            llm=OfflinePolicyBackend(seed=85, noise_level=0.0),
        ).run(
            {
                "scenario": seed44_sc,
                "active_teams": [p["team"] for p in seed44_sc["team_policies"]],
                "resolved_params": {},
                "escalated_conflicts": {},
                "unified_controls": {},
            }
        )
        self.assertTrue(res_no_ref_44.best_thought.valid)
        self.assertIn("max_canary_pct", res_no_ref_44.best_thought.state["escalated_conflicts"])
        self.assertNotIn("max_canary_pct", res_no_ref_44.best_thought.state["resolved_params"])
        for agg_thought in res_no_ref_44.operation_outputs["pol_final_aggregate"]:
            self.assertIn("max_canary_pct", agg_thought.state["escalated_conflicts"])

        # Non-vacuous soft-rule propagation across merge_policy_sub_specs:
        # hard [180, 300] (hard-only midpoint 240.0) + soft <= 200 -> tightened midpoint 190.0.
        soft_sc = {
            "release_id": "REL-SOFT-TIGHTEN",
            "team_policies": [
                {
                    "team": "security",
                    "priority": 10,
                    "numeric_rules": [
                        {"param": "audit_retention_days", "operator": ">=", "value": 180.0, "mandatory": True},
                        {"param": "audit_retention_days", "operator": "<=", "value": 300.0, "mandatory": True},
                    ],
                    "controls": [],
                },
                {
                    "team": "privacy",
                    "priority": 9,
                    "numeric_rules": [
                        {"param": "audit_retention_days", "operator": "<=", "value": 200.0, "mandatory": False},
                    ],
                    "controls": [],
                },
            ],
        }
        sub_sec = compute_exact_policy_reconciliation(soft_sc, active_teams=["security"])
        sub_priv = compute_exact_policy_reconciliation(soft_sc, active_teams=["privacy"])
        merged_soft = merge_policy_sub_specs([sub_sec, sub_priv])
        self.assertAlmostEqual(
            merged_soft["resolved_params"]["audit_retention_days"]["target_value"],
            190.0,
            places=6,
        )
        soft_ev = evaluate_policy_candidate(soft_sc, merged_soft)
        self.assertTrue(soft_ev["valid"])
        self.assertAlmostEqual(soft_ev["soft_satisfaction_rate"], 1.0, places=6)

        # End-to-end scale='large' soft-rule tightening: hard [210, 300] midpoint is 255.0,
        # privacy soft <= 240.0 must tighten target_value <= 240.0.
        large_out = run_policy_spec_reconciliation(
            seed=42, scale="large", noise_level=0.35, include_baselines=False
        )
        self.assertTrue(large_out["metrics"]["valid_policy"])
        self.assertAlmostEqual(large_out["metrics"]["soft_satisfaction_rate"], 1.0, places=6)
        self.assertLessEqual(
            large_out["result"]["got"]["resolved_params"]["audit_retention_days"]["target_value"],
            240.0 + 1e-9,
        )

        # Conflicting soft rules on the same parameter must honor team priority ordering
        # in both compute_exact_policy_reconciliation and merge_policy_sub_specs.
        prio_soft_sc = {
            "release_id": "REL-SOFT-PRIORITY",
            "team_policies": [
                {
                    "team": "high_prio",
                    "priority": 10,
                    "numeric_rules": [
                        {"param": "batch_timeout_sec", "operator": ">=", "value": 10.0, "mandatory": True},
                        {"param": "batch_timeout_sec", "operator": "<=", "value": 30.0, "mandatory": True},
                        {"param": "batch_timeout_sec", "operator": "<=", "value": 20.0, "mandatory": False},
                    ],
                    "controls": [],
                },
                {
                    "team": "low_prio",
                    "priority": 3,
                    "numeric_rules": [
                        {"param": "batch_timeout_sec", "operator": ">=", "value": 25.0, "mandatory": False},
                    ],
                    "controls": [],
                },
            ],
        }
        exact_prio = compute_exact_policy_reconciliation(prio_soft_sc)
        self.assertLessEqual(exact_prio["resolved_params"]["batch_timeout_sec"]["target_value"], 20.0)
        sub_hi = compute_exact_policy_reconciliation(prio_soft_sc, active_teams=["high_prio"])
        sub_lo = compute_exact_policy_reconciliation(prio_soft_sc, active_teams=["low_prio"])
        merged_prio = merge_policy_sub_specs([sub_hi, sub_lo])
        self.assertLessEqual(merged_prio["resolved_params"]["batch_timeout_sec"]["target_value"], 20.0)
        self.assertAlmostEqual(merged_prio["resolved_params"]["batch_timeout_sec"]["target_value"], 15.0, places=6)

    def test_keep_best_n_prefer_valid_and_max_selection_behavior(self) -> None:
        # Execute KeepBestN(n=1, prefer_valid=True) via public execute() on competing Thoughts
        # where an invalid candidate carries a higher scalar score than a valid candidate.
        grs = GraphReasoningState()
        invalid_high = grs.create_thought(
            state={"label": "invalid_high"},
            operation_id="cand",
            score=0.95,
            valid=False,
        )
        valid_lower = grs.create_thought(
            state={"label": "valid_lower"},
            operation_id="cand",
            score=0.65,
            valid=True,
        )
        ctx = OperationExecutionContext(
            prompter=PolicyPrompter(),
            parser=PolicyParser(),
            evaluator=PolicyEvaluator(),
            llm=OfflinePolicyBackend(seed=1, noise_level=0.0),
        )
        keep_valid = KeepBestN(n=1, prefer_valid=True, op_id="kv_test")
        chosen = keep_valid.execute(grs, ctx, {}, [invalid_high, valid_lower])
        self.assertEqual(len(chosen), 1)
        self.assertEqual(chosen[0].thought_id, valid_lower.thought_id)

        # Verify pre-Refine KeepBestN selection picks the highest-ranked frontier candidate.
        scenario = default_policy_scenario(seed=42, scale="medium", include_hard_conflict=True)
        goo = build_policy_got_topology(num_teams=4, include_refine=False)
        res = Controller(
            graph_of_operations=goo,
            prompter=PolicyPrompter(),
            parser=PolicyParser(),
            evaluator=PolicyEvaluator(),
            llm=OfflinePolicyBackend(seed=83, noise_level=0.65),
        ).run(
            {
                "scenario": scenario,
                "active_teams": [p["team"] for p in scenario["team_policies"]],
                "resolved_params": {},
                "escalated_conflicts": {},
                "unified_controls": {},
            }
        )
        cands = res.operation_outputs["pol_final_validate"]
        winner = res.operation_outputs["pol_best_merged"][0]
        expected_winner = max(
            enumerate(cands),
            key=lambda it: (1 if it[1].valid else 0, float(it[1].score or 0.0), -it[0]),
        )[1]
        self.assertEqual(winner.thought_id, expected_winner.thought_id)
        all_branch_gaps = [
            max(float(c.score or 0.0) for c in res.operation_outputs[f"pol_val_{i}"])
            - min(float(c.score or 0.0) for c in res.operation_outputs[f"pol_val_{i}"])
            for i in range(4)
        ] + [
            max(float(c.score or 0.0) for c in cands) - min(float(c.score or 0.0) for c in cands)
        ]
        self.assertGreater(max(all_branch_gaps), 1e-6)

    def test_got_reconciles_bounds_provenance_and_beats_io_cot(self) -> None:
        scenario = default_policy_scenario(seed=42, scale="medium")
        snapshot = copy.deepcopy(scenario)
        out = run_policy_spec_reconciliation(scenario, seed=42, noise_level=0.35)

        self.assertEqual(scenario, snapshot)
        self.assertEqual(out["slug"], POLICY_RECONCILIATION_SLUG)

        got = out["result"]["got"]
        metrics = out["metrics"]
        self.assertTrue(metrics["valid_policy"])
        self.assertEqual(metrics["issue_count"], 0)
        self.assertAlmostEqual(metrics["mandatory_coverage_rate"], 1.0, places=6)
        self.assertAlmostEqual(metrics["soft_satisfaction_rate"], 1.0, places=6)
        self.assertGreaterEqual(got["graph"]["volume"], 11)
        self.assertGreaterEqual(got["graph"]["volume_per_latency"], 2.0)
        self.assertGreaterEqual(got["graph"]["multi_parent_vertices"], 4)

        exact = compute_exact_policy_reconciliation(scenario)
        for param, spec in exact["resolved_params"].items():
            cand = got["resolved_params"][param]
            val = float(cand["target_value"])
            if spec["hard_min"] is not None:
                self.assertGreaterEqual(val, spec["hard_min"] - 1e-12)
            if spec["hard_max"] is not None:
                self.assertLessEqual(val, spec["hard_max"] + 1e-12)
            self.assertTrue(set(spec["source_teams"]).issubset(set(cand["source_teams"])))

        got_v = 0
        io_v = 0
        cot_v = 0
        for s in range(42, 52):
            has_conflict = s % 2 == 1
            sc_s = default_policy_scenario(
                seed=s, scale="medium", include_hard_conflict=has_conflict
            )
            r = run_policy_spec_reconciliation(
                sc_s,
                seed=s,
                noise_level=0.35,
            )
            exact_s = compute_exact_policy_reconciliation(sc_s)
            for param, spec in exact_s["resolved_params"].items():
                val = float(r["result"]["got"]["resolved_params"][param]["target_value"])
                if spec["hard_min"] is not None:
                    self.assertGreaterEqual(val, spec["hard_min"] - 1e-12)
                if spec["hard_max"] is not None:
                    self.assertLessEqual(val, spec["hard_max"] + 1e-12)
            self.assertEqual(
                set(r["result"]["got"]["escalated_conflicts"].keys()),
                set(exact_s["escalated_conflicts"].keys()),
            )
            got_v += 1 if r["metrics"]["valid_policy"] else 0
            io_v += 1 if r["result"]["baselines"]["IO"]["evaluation"]["valid"] else 0
            cot_v += 1 if r["result"]["baselines"]["CoT"]["evaluation"]["valid"] else 0
        self.assertEqual(got_v, 10)
        self.assertGreater(got_v, io_v)
        self.assertGreaterEqual(got_v, cot_v)

    def test_policy_isolated_evaluator_constraints_extreme_bounds_and_malformed_dicts(self) -> None:
        # High-precision 5-6 decimal intervals and extreme finite bounds (1e308..1.2e308).
        precise_sc = {
            "release_id": "REL-PRECISION-AND-EXTREME",
            "team_policies": [
                {
                    "team": "sre",
                    "priority": 10,
                    "numeric_rules": [
                        {"param": "max_error_rate", "operator": ">=", "value": 0.00006, "mandatory": True},
                        {"param": "availability_slo_pct", "operator": ">=", "value": 99.99906, "mandatory": True},
                        {"param": "exact_eps", "operator": ">=", "value": 0.00004, "mandatory": True},
                        {"param": "big_bound", "operator": ">=", "value": 1.0e308, "mandatory": True},
                    ],
                    "controls": [
                        {"control_id": "CTRL-SLO", "mandatory": True, "rationale": "Enforce five-nines SLO."}
                    ],
                },
                {
                    "team": "security",
                    "priority": 9,
                    "numeric_rules": [
                        {"param": "max_error_rate", "operator": "<=", "value": 0.00009, "mandatory": True},
                        {"param": "availability_slo_pct", "operator": "<=", "value": 99.99909, "mandatory": True},
                        {"param": "exact_eps", "operator": "<=", "value": 0.00004, "mandatory": True},
                        {"param": "big_bound", "operator": "<=", "value": 1.2e308, "mandatory": True},
                    ],
                    "controls": [],
                },
            ],
        }
        p_out = run_policy_spec_reconciliation(precise_sc, seed=42, noise_level=0.0, include_baselines=False)
        self.assertTrue(p_out["metrics"]["valid_policy"])
        rp = p_out["result"]["got"]["resolved_params"]
        self.assertGreaterEqual(rp["max_error_rate"]["target_value"], 0.00006)
        self.assertLessEqual(rp["max_error_rate"]["target_value"], 0.00009)
        self.assertAlmostEqual(rp["exact_eps"]["target_value"], 0.00004, places=10)
        self.assertTrue(math.isfinite(rp["big_bound"]["target_value"]))
        self.assertGreaterEqual(rp["big_bound"]["target_value"], 1.0e308)
        self.assertLessEqual(rp["big_bound"]["target_value"], 1.2e308)

        # Isolated upper-bound (hard_max) and lower-bound (hard_min) violations on high-precision interval.
        bad_round_hi = copy.deepcopy(p_out["result"]["got"])
        bad_round_hi["resolved_params"]["max_error_rate"]["target_value"] = 0.0001
        ev_hi = evaluate_policy_candidate(precise_sc, bad_round_hi)
        self.assertFalse(ev_hi["valid"])
        self.assertTrue(any("bound_violations" in i for i in ev_hi["issues"]))

        bad_round_lo = copy.deepcopy(p_out["result"]["got"])
        bad_round_lo["resolved_params"]["max_error_rate"]["target_value"] = 0.00005
        ev_lo = evaluate_policy_candidate(precise_sc, bad_round_lo)
        self.assertFalse(ev_lo["valid"])
        self.assertTrue(any("bound_violations" in i for i in ev_lo["issues"]))

        # Isolated negative tests for every evaluator constraint on default medium scenario.
        conflict_sc = default_policy_scenario(seed=42, scale="medium", include_hard_conflict=True)
        exact_c = compute_exact_policy_reconciliation(conflict_sc)
        self.assertTrue(evaluate_policy_candidate(conflict_sc, _copy_policy_candidate(exact_c))["valid"])

        # 0. Isolated lower-bound-only hard_min violation (exact provenance, min_approvals=1.0 < 2.0),
        # plus isolated missing_params, missing_mandatory_controls, and missed_hard_conflicts.
        cand_low_min = _copy_policy_candidate(exact_c)
        cand_low_min["resolved_params"]["min_approvals"]["target_value"] = 1.0
        ev_low_min = evaluate_policy_candidate(conflict_sc, cand_low_min)
        self.assertFalse(ev_low_min["valid"])
        self.assertTrue(any("bound_violations" in i for i in ev_low_min["issues"]))

        cand_miss_p = _copy_policy_candidate(exact_c)
        del cand_miss_p["resolved_params"]["min_approvals"]
        ev_miss_p = evaluate_policy_candidate(conflict_sc, cand_miss_p)
        self.assertFalse(ev_miss_p["valid"])
        self.assertTrue(any("missing_params" in i for i in ev_miss_p["issues"]))

        cand_miss_ctrl = _copy_policy_candidate(exact_c)
        del cand_miss_ctrl["unified_controls"]["CTRL-MFA-ADMIN"]
        ev_miss_ctrl = evaluate_policy_candidate(conflict_sc, cand_miss_ctrl)
        self.assertFalse(ev_miss_ctrl["valid"])
        self.assertTrue(any("missing_mandatory_controls" in i for i in ev_miss_ctrl["issues"]))

        cand_miss_conf = _copy_policy_candidate(exact_c)
        cand_miss_conf["escalated_conflicts"] = {}
        ev_miss_conf = evaluate_policy_candidate(conflict_sc, cand_miss_conf)
        self.assertFalse(ev_miss_conf["valid"])
        self.assertTrue(any("missed_hard_conflicts" in i for i in ev_miss_conf["issues"]))

        # 1. Isolated param_provenance_gaps.
        cand_pp = _copy_policy_candidate(exact_c)
        cand_pp["resolved_params"]["audit_retention_days"]["source_teams"] = ["security"]
        ev_pp = evaluate_policy_candidate(conflict_sc, cand_pp)
        self.assertFalse(ev_pp["valid"])
        self.assertTrue(any("param_provenance_gaps" in i for i in ev_pp["issues"]))

        # 2. Isolated control_provenance_gaps (CTRL-SBOM-SIGNED required by security + privacy).
        cand_cp = _copy_policy_candidate(exact_c)
        cand_cp["unified_controls"]["CTRL-SBOM-SIGNED"]["source_teams"] = ["security"]
        ev_cp = evaluate_policy_candidate(conflict_sc, cand_cp)
        self.assertFalse(ev_cp["valid"])
        self.assertTrue(any("control_provenance_gaps" in i for i in ev_cp["issues"]))

        # 3. Isolated spurious_conflicts.
        cand_sc = _copy_policy_candidate(exact_c)
        cand_sc["escalated_conflicts"]["fake_param"] = {
            "min_required": 10.0,
            "max_allowed": 5.0,
            "conflicting_teams": ["security"],
        }
        ev_sc = evaluate_policy_candidate(conflict_sc, cand_sc)
        self.assertFalse(ev_sc["valid"])
        self.assertTrue(any("spurious_conflicts" in i for i in ev_sc["issues"]))

        # 4. Isolated unexpected_params.
        cand_up = _copy_policy_candidate(exact_c)
        cand_up["resolved_params"]["hallucinated_param"] = {
            "target_value": 1.0,
            "source_teams": ["security"],
        }
        ev_up = evaluate_policy_candidate(conflict_sc, cand_up)
        self.assertFalse(ev_up["valid"])
        self.assertTrue(any("unexpected_params" in i for i in ev_up["issues"]))

        # 5. Non-finite values, bool soft-rule rejection, malformed conflicts, overlap, None, mixed keys.
        for bad_num in (float("nan"), float("inf"), float("-inf")):
            cand = _copy_policy_candidate(exact_c)
            cand["resolved_params"]["min_approvals"]["target_value"] = bad_num
            self.assertFalse(evaluate_policy_candidate(conflict_sc, cand)["valid"])

        cand_bool = _copy_policy_candidate(exact_c)
        for p_key in cand_bool["resolved_params"]:
            cand_bool["resolved_params"][p_key]["target_value"] = True
        ev_bool = evaluate_policy_candidate(conflict_sc, cand_bool)
        self.assertFalse(ev_bool["valid"])
        self.assertEqual(ev_bool["soft_rules_satisfied"], 0)

        cand_empty_conf = _copy_policy_candidate(exact_c)
        cand_empty_conf["escalated_conflicts"] = {"session_ttl_minutes": {}}
        self.assertFalse(evaluate_policy_candidate(conflict_sc, cand_empty_conf)["valid"])

        # Isolated conflict provenance & exact conflict bound checks (kills malformed_conflicts bypass).
        exp_conflict = exact_c["escalated_conflicts"]["session_ttl_minutes"]
        # (a) Exact bounds, missing conflicting team ('finops' omitted).
        cand_missing_team = _copy_policy_candidate(exact_c)
        cand_missing_team["escalated_conflicts"]["session_ttl_minutes"] = {
            "min_required": exp_conflict["min_required"],
            "max_allowed": exp_conflict["max_allowed"],
            "conflicting_teams": ["security"],
        }
        ev_mt = evaluate_policy_candidate(conflict_sc, cand_missing_team)
        self.assertFalse(ev_mt["valid"])
        self.assertEqual(ev_mt["hard_conflicts_detected"], 0)
        self.assertTrue(any("malformed_conflicts" in i for i in ev_mt["issues"]))

        # (b) Exact bounds, hallucinated out-of-scope team in conflicting_teams.
        cand_extra_team = _copy_policy_candidate(exact_c)
        cand_extra_team["escalated_conflicts"]["session_ttl_minutes"] = {
            "min_required": exp_conflict["min_required"],
            "max_allowed": exp_conflict["max_allowed"],
            "conflicting_teams": [*exp_conflict["conflicting_teams"], "hallucinated-team"],
        }
        ev_et = evaluate_policy_candidate(conflict_sc, cand_extra_team)
        self.assertFalse(ev_et["valid"])
        self.assertEqual(ev_et["hard_conflicts_detected"], 0)
        self.assertTrue(any("malformed_conflicts" in i for i in ev_et["issues"]))

        # (c) Exact conflicting_teams, wrong min_required/max_allowed (still min > max).
        cand_bad_bounds = _copy_policy_candidate(exact_c)
        cand_bad_bounds["escalated_conflicts"]["session_ttl_minutes"] = {
            "min_required": 999.0,
            "max_allowed": 1.0,
            "conflicting_teams": list(exp_conflict["conflicting_teams"]),
        }
        ev_bb = evaluate_policy_candidate(conflict_sc, cand_bad_bounds)
        self.assertFalse(ev_bb["valid"])
        self.assertEqual(ev_bb["hard_conflicts_detected"], 0)
        self.assertTrue(any("malformed_conflicts" in i for i in ev_bb["issues"]))

        # (d) False-positive extra active team in param source_teams rejected by exact provenance.
        cand_fp_prov = _copy_policy_candidate(exact_c)
        cand_fp_prov["resolved_params"]["min_approvals"]["source_teams"] = [
            "security",
            "sre",
            "privacy",
            "finops",
        ]
        ev_fp = evaluate_policy_candidate(conflict_sc, cand_fp_prov)
        self.assertFalse(ev_fp["valid"])
        self.assertTrue(any("param_provenance_gaps" in i for i in ev_fp["issues"]))

        cand_overlap = _copy_policy_candidate(exact_c)
        cand_overlap["resolved_params"]["session_ttl_minutes"] = {
            "target_value": 25.0,
            "source_teams": ["security", "finops"],
        }
        ev_ov = evaluate_policy_candidate(conflict_sc, cand_overlap)
        self.assertFalse(ev_ov["valid"])
        self.assertTrue(any("conflicted_param_in_resolved" in i for i in ev_ov["issues"]))

        ev_none = evaluate_policy_candidate(
            conflict_sc,
            {"resolved_params": None, "escalated_conflicts": None, "unified_controls": None},
        )
        self.assertFalse(ev_none["valid"])

        # 6. Refine repairs out-of-scope hallucinated teams in both param & control source_teams.
        small_sc = default_policy_scenario(seed=42, scale="small")
        small_exact = compute_exact_policy_reconciliation(small_sc)
        hallucinated = _copy_policy_candidate(small_exact)
        hallucinated["resolved_params"]["session_ttl_minutes"]["source_teams"].append("hallucinated-team")
        hallucinated["unified_controls"]["CTRL-MFA-ADMIN"]["source_teams"].append("hallucinated-team")
        goo_pol_ref = GraphOfOperations()
        goo_pol_ref.append_operation(Validate(op_id="pol_h_val_pre"))
        goo_pol_ref.append_operation(Refine(max_refinements=4, num_branches=1, stop_when_valid=True, op_id="pol_h_ref"))
        goo_pol_ref.append_operation(Validate(op_id="pol_h_val_post"))
        pol_ref_res = Controller(
            graph_of_operations=goo_pol_ref,
            prompter=PolicyPrompter(),
            parser=PolicyParser(),
            evaluator=PolicyEvaluator(),
            llm=OfflinePolicyBackend(seed=42, noise_level=0.0),
        ).run(
            {
                "scenario": small_sc,
                "active_teams": [p["team"] for p in small_sc["team_policies"]],
                **hallucinated,
            }
        )
        self.assertTrue(pol_ref_res.best_thought.valid)
        self.assertNotIn(
            "hallucinated-team",
            pol_ref_res.best_thought.state["resolved_params"]["session_ttl_minutes"]["source_teams"],
        )
        self.assertNotIn(
            "hallucinated-team",
            pol_ref_res.best_thought.state["unified_controls"]["CTRL-MFA-ADMIN"]["source_teams"],
        )

        # 7. Rotating hard-conflict parameter across seeds 42, 43, 44 hits all 3 conflict params,
        # and every default_policy_scenario across small/medium/large x seeds 42..51 produces
        # pure cross-team contradictions with zero single-team self-contradictions.
        rotated_conflicts: set[str] = set()
        for rot_seed in (42, 43, 44):
            r_rot = run_policy_spec_reconciliation(
                seed=rot_seed, scale="medium", include_hard_conflict=True, include_baselines=False
            )
            self.assertTrue(r_rot["metrics"]["valid_policy"])
            self.assertEqual(r_rot["metrics"]["hard_conflicts_detected"], 1)
            rotated_conflicts.update(r_rot["result"]["got"]["escalated_conflicts"].keys())
        self.assertEqual(
            rotated_conflicts,
            {"audit_retention_days", "max_canary_pct", "session_ttl_minutes"},
        )
        for check_scale in ("small", "medium", "large"):
            for check_seed in range(42, 52):
                sc_chk = default_policy_scenario(
                    seed=check_seed, scale=check_scale, include_hard_conflict=True
                )
                full_chk = compute_exact_policy_reconciliation(sc_chk)
                self.assertEqual(len(full_chk["escalated_conflicts"]), 1)
                for cspec in full_chk["escalated_conflicts"].values():
                    self.assertGreaterEqual(len(cspec["conflicting_teams"]), 2)
                for tp in sc_chk["team_policies"]:
                    solo_chk = compute_exact_policy_reconciliation(sc_chk, active_teams=[tp["team"]])
                    self.assertEqual(
                        solo_chk["escalated_conflicts"],
                        {},
                        msg=f"Self-contradiction on {check_scale} seed={check_seed} team={tp['team']}",
                    )

        # Mixed non-string dict keys and None priority in merge_policy_sub_specs must not crash.
        cand_mixed = _copy_policy_candidate(exact_c)
        cand_mixed["resolved_params"][123] = {"target_value": 1.0, "source_teams": ["security"]}  # type: ignore[index]
        cand_mixed["escalated_conflicts"][456] = {}  # type: ignore[index]
        ev_mixed = evaluate_policy_candidate(conflict_sc, cand_mixed)
        self.assertFalse(ev_mixed["valid"])
        merged_malformed = merge_policy_sub_specs(
            [
                {
                    "resolved_params": {
                        123: {},
                        "p": {
                            "hard_min": 1.0,
                            "hard_max": 5.0,
                            "source_teams": ["security"],
                            "soft_rules": [
                                {"team": "security", "priority": None, "operator": ">=", "value": 2.0}
                            ],
                        },
                    },
                    "escalated_conflicts": {789: {}},
                    "unified_controls": {999: {}},
                }
            ]
        )
        self.assertIn("p", merged_malformed["resolved_params"])

        # Odd team count (3 teams) + direct incremental Refine convergence.
        three_team = copy.deepcopy(default_policy_scenario(seed=42, scale="medium"))
        three_team["team_policies"] = three_team["team_policies"][:3]
        out3 = run_policy_spec_reconciliation(three_team, seed=42, noise_level=0.35)
        self.assertTrue(out3["metrics"]["valid_policy"])
        self.assertEqual(out3["metrics"]["team_count"], 3)

        flawed = {
            "scenario": conflict_sc,
            "active_teams": [p["team"] for p in conflict_sc["team_policies"]],
            "resolved_params": {
                "audit_retention_days": {"target_value": 50.0, "source_teams": ["security"]},
                "min_approvals": exact_c["resolved_params"]["min_approvals"],
                "max_canary_pct": exact_c["resolved_params"]["max_canary_pct"],
                "availability_slo_pct": exact_c["resolved_params"]["availability_slo_pct"],
            },
            "escalated_conflicts": {},
            "unified_controls": {
                k: v for k, v in exact_c["unified_controls"].items() if k != "CTRL-MFA-ADMIN"
            },
        }
        goo = GraphOfOperations()
        goo.append_operation(Score(op_id="ps0"))
        goo.append_operation(Validate(op_id="pv0"))
        goo.append_operation(Refine(max_refinements=4, num_branches=1, stop_when_valid=True, op_id="pr0"))
        goo.append_operation(Score(op_id="ps1"))
        goo.append_operation(Validate(op_id="pv1"))
        res = Controller(
            graph_of_operations=goo,
            prompter=PolicyPrompter(),
            parser=PolicyParser(),
            evaluator=PolicyEvaluator(),
            llm=OfflinePolicyBackend(seed=13, noise_level=0.25),
        ).run(flawed)
        self.assertFalse(res.seed_thought.valid)
        self.assertTrue(res.best_thought.valid)
        self.assertEqual(res.best_thought.refinement_step, 3)

    def test_policy_single_team_generators_and_validation_errors(self) -> None:
        solo = {
            "release_id": "REL-SOLO",
            "team_policies": (
                p
                for p in [
                    {
                        "team": "security",
                        "priority": 10,
                        "numeric_rules": (
                            r
                            for r in [
                                {
                                    "param": "min_approvals",
                                    "operator": ">=",
                                    "value": 2,
                                    "mandatory": True,
                                }
                            ]
                        ),
                        "controls": (
                            c
                            for c in [
                                {
                                    "control_id": "CTRL-1",
                                    "mandatory": True,
                                    "rationale": "Required signoff.",
                                }
                            ]
                        ),
                    }
                ]
            ),
        }
        out = run_policy_spec_reconciliation(solo, seed=5, noise_level=0.2)
        self.assertTrue(out["metrics"]["valid_policy"])
        self.assertEqual(out["metrics"]["team_count"], 1)

        base = default_policy_scenario(seed=42, scale="small")
        with self.assertRaises(ValueError):
            run_policy_spec_reconciliation(seed=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            run_policy_spec_reconciliation(base, include_hard_conflict=1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            run_policy_spec_reconciliation(base, scale="huge")

        bad_op = copy.deepcopy(base)
        bad_op["team_policies"][0]["numeric_rules"][0]["operator"] = "=="
        with self.assertRaises(ValueError):
            validate_policy_scenario(bad_op)

        bad_val = copy.deepcopy(base)
        bad_val["team_policies"][0]["numeric_rules"][0]["value"] = True
        with self.assertRaises(ValueError):
            validate_policy_scenario(bad_val)

        no_clauses = copy.deepcopy(base)
        for p in no_clauses["team_policies"]:
            p["numeric_rules"] = []
            p["controls"] = []
        with self.assertRaises(ValueError):
            validate_policy_scenario(no_clauses)


class TestDeterminismAliasingCLIAndBenchmarks(unittest.TestCase):
    """Determinism, defensive isolation, CLI contracts, and benchmark harness tests."""

    def test_repeated_calls_deterministic_and_isolated_against_output_mutation(self) -> None:
        first = run_all_use_cases(seed=42, noise_level=0.35, scale="medium")
        first_copy = copy.deepcopy(first)

        for item in first:
            item["metrics"]["score"] = -999.0
            item["result"]["corrupted"] = True

        second = run_all_use_cases(seed=42, noise_level=0.35, scale="medium")
        self.assertEqual(first_copy, second)
        self.assertEqual(len(second), 3)

    def test_use_cases_cli_json_and_human_modes_and_error_handling(self) -> None:
        buf_json = io.StringIO()
        with redirect_stdout(buf_json):
            rc = use_cases_main(["--json", "--seed", "42"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf_json.getvalue())
        self.assertIn("use_cases", parsed)
        slugs = [entry["slug"] for entry in parsed["use_cases"]]
        self.assertEqual(
            slugs,
            [INCIDENT_RCA_SLUG, SERVICE_PLACEMENT_SLUG, POLICY_RECONCILIATION_SLUG],
        )
        for entry in parsed["use_cases"]:
            self.assertIn("title", entry)
            self.assertIn("summary", entry)
            self.assertIn("metrics", entry)
            self.assertIn("result", entry)

        buf_text = io.StringIO()
        with redirect_stdout(buf_text):
            rc_text = use_cases_main(["--use-case", INCIDENT_RCA_SLUG, "--seed", "42"])
        self.assertEqual(rc_text, 0)
        buf_text.getvalue().encode("ascii")

        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                use_cases_main(["--noise", "2.0"])
            self.assertNotEqual(ctx.exception.code, 0)

    def test_benchmark_harness_schema_ablation_timings_and_tracemalloc_safety(self) -> None:
        tracemalloc.start()
        try:
            report = run_all_benchmarks(runs=2, seed=42, noise_level=0.35)
            self.assertTrue(tracemalloc.is_tracing())
        finally:
            tracemalloc.stop()

        self.assertEqual(report["config"], {"runs": 2, "seed": 42, "noise_level": 0.35})
        self.assertEqual(len(report["benchmarks"]), len(USE_CASE_REGISTRY))

        for entry in report["benchmarks"]:
            self.assertEqual(entry["runs"], 2)
            for key in ("mean_ms", "p50_ms", "p95_ms", "ops_per_sec", "peak_memory_kb"):
                val = entry[key]
                self.assertIsInstance(val, (int, float))
                self.assertFalse(isinstance(val, bool))
                self.assertTrue(math.isfinite(val))
                self.assertGreater(val, 0.0)
            self.assertGreaterEqual(entry["p95_ms"], entry["p50_ms"])
            self.assertIn("CoT+Refine", entry["baseline_comparison"])
            for scheme_stats in entry["baseline_comparison"].values():
                self.assertEqual(scheme_stats["trials"], 2)
                self.assertGreater(scheme_stats["p50_ms"], 0.0)
                self.assertGreaterEqual(scheme_stats["p95_ms"], scheme_stats["p50_ms"])
            self.assertEqual(len(entry["scaling"]), 3)
            for sc_row in entry["scaling"]:
                self.assertIn("trials", sc_row)
                self.assertIn("p50_ms", sc_row)
                self.assertIn("p95_ms", sc_row)
                self.assertIn("peak_memory_kb", sc_row)
                self.assertGreaterEqual(sc_row["p95_ms"], sc_row["p50_ms"])

        pol_entry = next(b for b in report["benchmarks"] if b["slug"] == POLICY_RECONCILIATION_SLUG)
        self.assertGreater(pol_entry["quality_metrics"]["hard_conflicts_expected_total"], 0)
        self.assertEqual(
            pol_entry["quality_metrics"]["hard_conflicts_detected_total"],
            pol_entry["quality_metrics"]["hard_conflicts_expected_total"],
        )

        pl_entry = next(b for b in report["benchmarks"] if b["slug"] == SERVICE_PLACEMENT_SLUG)
        self.assertIn("mean_score", pl_entry["baseline_comparison"]["GreedyLocal"])

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = bench_main(["--runs", "1", "--seed", "7", "--json"])
        self.assertEqual(rc, 0)
        cli_report = json.loads(buf.getvalue())
        self.assertEqual(len(cli_report["benchmarks"]), 3)
        for entry in cli_report["benchmarks"]:
            self.assertGreater(entry["p50_ms"], 0.0)
            self.assertGreaterEqual(entry["p95_ms"], entry["p50_ms"])

        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                bench_main(["--runs", "0"])
            self.assertNotEqual(ctx.exception.code, 0)

        with self.assertRaises(ValueError):
            run_all_benchmarks(runs=True)  # type: ignore[arg-type]

    def test_pythonhashseed_invariance_across_subprocesses(self) -> None:
        base_env = dict(os.environ)
        for k in (
            "OPENAI_API_KEY",
            "ANTHROPIC_API_KEY",
            "GEMINI_API_KEY",
            "GOOGLE_API_KEY",
        ):
            base_env.pop(k, None)
        base_env["PYTHONUTF8"] = "1"
        base_env["PYTHONDONTWRITEBYTECODE"] = "1"

        outputs: list[str] = []
        bench_qualities: list[list[dict[str, Any]]] = []
        for hseed in ("1", "42"):
            env = dict(base_env)
            env["PYTHONHASHSEED"] = hseed
            p_uc = subprocess.run(
                [sys.executable, "-B", "-m", "use_cases", "--json", "--seed", "42"],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            outputs.append(p_uc.stdout)

            p_bn = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "benchmarks.bench_use_cases",
                    "--runs",
                    "2",
                    "--seed",
                    "42",
                    "--json",
                ],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            b_data = json.loads(p_bn.stdout)
            bench_qualities.append([b["quality_metrics"] for b in b_data["benchmarks"]])

        self.assertEqual(outputs[0], outputs[1])
        self.assertEqual(bench_qualities[0], bench_qualities[1])


if __name__ == "__main__":
    unittest.main()
