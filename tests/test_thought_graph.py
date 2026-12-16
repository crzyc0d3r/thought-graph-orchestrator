"""Comprehensive unit tests for thought-graph-orchestrator."""

from __future__ import annotations

import io
import json
import os
import unittest
from contextlib import redirect_stdout
from typing import Any
from unittest import mock

from thought_graph import (
    Aggregate,
    AnthropicUrllibBackend,
    Controller,
    Generate,
    GraphOfOperations,
    GraphReasoningState,
    GraphTopologyError,
    KeepBestN,
    OfflineTaskLanguageModel,
    OpenAIUrllibBackend,
    Refine,
    Score,
    Selector,
    Thought,
    Validate,
    build_cot_topology,
    build_got_topology,
    build_io_topology,
    build_language_model_backend,
    build_tot_topology,
    generate_set_intersection_instance,
    generate_sorting_instance,
    make_set_intersection_bundle,
    make_set_intersection_initial_state,
    make_sorting_bundle,
    make_sorting_initial_state,
    set_intersection_error_count,
    sorting_error_count,
    thought_latency,
    thought_volume,
)
from thought_graph.cli import main as cli_main


class TestSplitSolveAggregateSorting(unittest.TestCase):
    """Test 1: Decompose 32-element lists, sort branches, aggregate, and verify exact order."""

    def test_got_32_element_sorting_exact_match_across_seeds(self) -> None:
        bundle = make_sorting_bundle()
        for seed in (7, 19, 42, 101, 256):
            unsorted = generate_sorting_instance(seed=seed, length=32)
            self.assertEqual(len(unsorted), 32)
            self.assertNotEqual(unsorted, sorted(unsorted))

            goo = build_got_topology(
                num_splits=4,
                branch_candidates=4,
                merge_candidates=3,
                max_refinements=4,
            )
            llm = OfflineTaskLanguageModel(seed=seed + 11, noise_level=0.40)
            controller = Controller(
                graph_of_operations=goo,
                prompter=bundle.prompter,
                parser=bundle.parser,
                evaluator=bundle.evaluator,
                llm=llm,
            )
            result = controller.run(make_sorting_initial_state(unsorted))

            self.assertEqual(result.best_thought.state["current"], sorted(unsorted))
            self.assertEqual(
                sorting_error_count(unsorted, result.best_thought.state["current"]),
                0,
            )
            self.assertTrue(result.best_thought.valid)
            self.assertAlmostEqual(result.best_thought.score or 0.0, 1.0, places=6)

            # Verify multi-parent incoming edges on every Aggregate output vertex.
            agg_vertices = [
                v
                for v in result.grs.vertices.values()
                if v.operation_id.startswith("got_agg_L")
            ]
            self.assertGreaterEqual(len(agg_vertices), 3)
            for vertex in agg_vertices:
                self.assertEqual(len(vertex.parent_ids), 2)
                for pid in vertex.parent_ids:
                    self.assertIn((pid, vertex.thought_id), result.grs.edges)

    def test_selector_projection_and_non_power_of_two_splits(self) -> None:
        unsorted = generate_sorting_instance(seed=88, length=32)
        bundle = make_sorting_bundle()

        # Build custom GoO using Selector(project_fn=...) to slice 32 items into 3 sublists.
        def project_three_slices(parent: Thought) -> list[dict[str, Any]]:
            ref = list(parent.state["reference"])
            slices = [ref[0:11], ref[11:22], ref[22:32]]
            return [
                {
                    "task": "sorting",
                    "original": list(parent.state["original"]),
                    "reference": list(part),
                    "current": list(part),
                    "part_index": idx,
                }
                for idx, part in enumerate(slices)
            ]

        goo = GraphOfOperations()
        decompose = Selector(project_fn=project_three_slices, op_id="slice_projector")
        goo.add_operation(decompose)

        branch_ops = []
        for idx in range(3):
            route = Selector(
                predicate=lambda t, target=idx: t.state.get("part_index") == target,
                op_id=f"route_{idx}",
            )
            route.add_predecessor(decompose)
            goo.add_operation(route)

            solve = Generate(num_branches=4, phase="solve_subproblem", op_id=f"solve_{idx}")
            solve.add_predecessor(route)
            goo.add_operation(solve)

            keep = KeepBestN(n=1, op_id=f"keep_{idx}")
            keep.add_predecessor(solve)
            goo.add_operation(keep)
            branch_ops.append(keep)

        merge_all = Aggregate(num_responses=3, phase="merge", op_id="merge_3way")
        for bop in branch_ops:
            merge_all.add_predecessor(bop)
        goo.add_operation(merge_all)

        best_merge = KeepBestN(n=1, op_id="best_merge")
        best_merge.add_predecessor(merge_all)
        goo.add_operation(best_merge)

        refine = Refine(max_refinements=3, stop_when_valid=True, op_id="final_refine")
        refine.add_predecessor(best_merge)
        goo.add_operation(refine)

        validate = Validate(op_id="final_validate")
        validate.add_predecessor(refine)
        goo.add_operation(validate)

        controller = Controller(
            graph_of_operations=goo,
            prompter=bundle.prompter,
            parser=bundle.parser,
            evaluator=bundle.evaluator,
            llm=OfflineTaskLanguageModel(seed=55, noise_level=0.30),
        )
        res = controller.run(make_sorting_initial_state(unsorted))
        self.assertEqual(res.best_thought.state["current"], sorted(unsorted))
        self.assertTrue(res.best_thought.valid)

        # Verify 3-way Aggregate preserved 3 distinct parent incoming edges.
        three_way_vertices = res.operation_outputs["merge_3way"]
        self.assertEqual(len(three_way_vertices), 3)
        for v in three_way_vertices:
            self.assertEqual(len(v.parent_ids), 3)


class TestThoughtVolumeAndLatency(unittest.TestCase):
    """Test 2: Exact Volume(v) = |ancestors(v)| and Latency(v) tradeoffs across topologies."""

    def test_exact_diamond_and_asymmetric_dag_volume_latency(self) -> None:
        grs = GraphReasoningState()
        r = grs.create_thought({"val": 0}, operation_id="seed")
        a1 = grs.create_thought({"val": 1}, operation_id="left_1", parent_ids=(r.thought_id,))
        a2 = grs.create_thought({"val": 2}, operation_id="left_2", parent_ids=(a1.thought_id,))
        a3 = grs.create_thought({"val": 3}, operation_id="left_3", parent_ids=(a2.thought_id,))
        b1 = grs.create_thought({"val": 4}, operation_id="right_1", parent_ids=(r.thought_id,))
        m = grs.create_thought(
            {"val": 5},
            operation_id="agg",
            parent_ids=(a3.thought_id, b1.thought_id),
        )

        # Shared root r must be counted once: ancestors(m) = {r, a1, a2, a3, b1} -> 5.
        self.assertEqual(thought_volume(m), 5)
        self.assertEqual(thought_volume(grs, m), 5)
        self.assertEqual(thought_volume(grs, m.thought_id), 5)
        self.assertEqual(grs.thought_volume(m), 5)

        # Longest directed path r -> a1 -> a2 -> a3 -> m has length 4 (vs r -> b1 -> m length 2).
        self.assertEqual(thought_latency(m), 4)
        self.assertEqual(thought_latency(grs, m), 4)
        self.assertEqual(thought_latency(grs, m.thought_id), 4)
        self.assertEqual(grs.thought_latency(m), 4)

        self.assertEqual(thought_volume(r), 0)
        self.assertEqual(thought_latency(r), 0)

    def test_got_volume_latency_advantage_over_cot_and_tot(self) -> None:
        unsorted = generate_sorting_instance(seed=42, length=32)
        initial = make_sorting_initial_state(unsorted)
        bundle = make_sorting_bundle()

        # Run GoT and inspect both the final Aggregate vertex and terminal synthesis vertex.
        got_goo = build_got_topology(
            num_splits=4,
            branch_candidates=4,
            merge_candidates=3,
            max_refinements=3,
        )
        got_res = Controller(
            graph_of_operations=got_goo,
            prompter=bundle.prompter,
            parser=bundle.parser,
            evaluator=bundle.evaluator,
            llm=OfflineTaskLanguageModel(seed=100, noise_level=0.35),
        ).run(initial)

        agg_vertex = got_res.operation_outputs["got_agg_best_L2_0"][0]
        got_agg_vol = thought_volume(agg_vertex)
        got_agg_lat = thought_latency(agg_vertex)

        # 1 root + 4 split nodes + 4 branch winners + 2 L1 aggregates = 11 ancestors at depth 4.
        self.assertEqual(got_agg_vol, 11)
        self.assertEqual(got_agg_lat, 4)

        # Equivalent-volume linear CoT chain requires 11 sequential steps (Latency = 11).
        cot_equiv_goo = build_cot_topology(num_steps=got_agg_vol)
        cot_res = Controller(
            graph_of_operations=cot_equiv_goo,
            prompter=bundle.prompter,
            parser=bundle.parser,
            evaluator=bundle.evaluator,
            llm=OfflineTaskLanguageModel(seed=100, noise_level=0.35),
        ).run(initial)

        cot_vol = thought_volume(cot_res.best_thought)
        cot_lat = thought_latency(cot_res.best_thought)
        self.assertEqual(cot_vol, got_agg_vol)
        self.assertLess(got_agg_lat, cot_lat)
        self.assertLess(got_res.metrics.latency, cot_lat)

        # Single-branch ToT of depth 4 explores many vertices, yet final synthesis only reaches 4 ancestors.
        tot_goo = build_tot_topology(depth=4, num_branches=4, keep_best=2)
        tot_res = Controller(
            graph_of_operations=tot_goo,
            prompter=bundle.prompter,
            parser=bundle.parser,
            evaluator=bundle.evaluator,
            llm=OfflineTaskLanguageModel(seed=100, noise_level=0.35),
        ).run(initial)

        tot_vol = thought_volume(tot_res.best_thought)
        tot_lat = thought_latency(tot_res.best_thought)
        self.assertGreater(len(tot_res.grs.vertices), 20)
        self.assertEqual(tot_vol, 4)
        self.assertEqual(tot_lat, 4)
        self.assertGreater(got_res.metrics.volume, tot_vol)
        self.assertGreater(got_agg_vol, tot_vol)

        # Single-shot IO baseline has Volume = 1, Latency = 1.
        io_res = Controller(
            graph_of_operations=build_io_topology(),
            prompter=bundle.prompter,
            parser=bundle.parser,
            evaluator=bundle.evaluator,
            llm=OfflineTaskLanguageModel(seed=100, noise_level=0.35),
        ).run(initial)
        self.assertEqual(io_res.metrics.volume, 1)
        self.assertEqual(io_res.metrics.latency, 1)


class TestRefineLoopConvergence(unittest.TestCase):
    """Test 3: Iterative Refine + Validate converges from flawed state and keeps lineage."""

    def test_refine_converges_monotonically_from_corrupted_state(self) -> None:
        reference = [2, 5, 1, 9, 4, 8, 3, 7, 6, 0, 11, 10, 15, 12, 14, 13]
        # Severely flawed candidate: reversed order + missing {0, 1, 2} + duplicate {99, 99, 88}.
        corrupted = [99, 15, 14, 13, 12, 99, 11, 10, 9, 8, 88, 7, 6, 5, 4, 3]
        flawed_state = {
            "task": "sorting",
            "original": list(reference),
            "reference": list(reference),
            "current": list(corrupted),
            "part_index": 0,
        }

        bundle = make_sorting_bundle()
        goo = GraphOfOperations()
        goo.append_operation(Score(op_id="initial_score"))
        goo.append_operation(Validate(op_id="initial_validate"))
        goo.append_operation(
            Refine(
                max_refinements=6,
                num_branches=1,
                stop_when_valid=True,
                op_id="iterative_refine",
            )
        )
        goo.append_operation(Validate(op_id="post_validate"))

        controller = Controller(
            graph_of_operations=goo,
            prompter=bundle.prompter,
            parser=bundle.parser,
            evaluator=bundle.evaluator,
            llm=OfflineTaskLanguageModel(seed=7, noise_level=0.25),
        )
        res = controller.run(flawed_state)

        seed_vertex = res.seed_thought
        final_vertex = res.best_thought

        self.assertFalse(seed_vertex.valid)
        self.assertTrue(final_vertex.valid)
        self.assertEqual(final_vertex.state["current"], sorted(reference))
        self.assertGreater(final_vertex.score or 0.0, seed_vertex.score or 0.0)
        self.assertAlmostEqual(final_vertex.score or 0.0, 1.0, places=6)

        # Must require multiple refinement steps yet stop early before max_refinements=6.
        self.assertGreaterEqual(final_vertex.refinement_step, 2)
        self.assertLess(final_vertex.refinement_step, 6)

        # Trace ancestor lineage from final_vertex back to seed_vertex.
        ancestors = res.grs.ancestors(final_vertex)
        self.assertIn(seed_vertex.thought_id, ancestors)
        self.assertEqual(len(ancestors), final_vertex.refinement_step)

        lineage: list[Thought] = []
        cursor: Thought | None = final_vertex
        while cursor is not None:
            lineage.append(cursor)
            parents = res.grs.parents_of(cursor)
            cursor = parents[0] if parents else None
        lineage.reverse()

        self.assertEqual(lineage[0].thought_id, seed_vertex.thought_id)
        self.assertEqual(lineage[-1].thought_id, final_vertex.thought_id)
        for prev_v, next_v in zip(lineage, lineage[1:]):
            self.assertLess(prev_v.score or 0.0, next_v.score or 0.0)

    def test_refine_respects_max_refinements_cap(self) -> None:
        reference = [5, 4, 3, 2, 1]
        initial = make_sorting_initial_state(reference)
        bundle = make_sorting_bundle()

        goo = GraphOfOperations()
        goo.append_operation(
            Refine(
                max_refinements=2,
                num_branches=1,
                stop_when_valid=True,
                validate_fn=lambda _st: (False, "always_reject"),
                op_id="capped_refine",
            )
        )
        res = Controller(
            graph_of_operations=goo,
            prompter=bundle.prompter,
            parser=bundle.parser,
            evaluator=bundle.evaluator,
            llm=OfflineTaskLanguageModel(seed=1, noise_level=0.0),
        ).run(initial)

        self.assertEqual(res.best_thought.refinement_step, 2)
        self.assertFalse(res.best_thought.valid)


class TestSetIntersectionAndGraphSafety(unittest.TestCase):
    """Test 4 & 5: Multi-subset set intersection, DAG validation, and adapters."""

    def test_multi_subset_set_intersection_decomposition(self) -> None:
        subsets = generate_set_intersection_instance(
            seed=123,
            num_subsets=8,
            subset_size=28,
            guaranteed_common=6,
        )
        expected = sorted(set(subsets[0]).intersection(*(set(s) for s in subsets[1:])))
        self.assertGreaterEqual(len(expected), 6)

        bundle = make_set_intersection_bundle()
        goo = build_got_topology(
            num_splits=4,
            branch_candidates=4,
            merge_candidates=3,
            max_refinements=3,
        )
        res = Controller(
            graph_of_operations=goo,
            prompter=bundle.prompter,
            parser=bundle.parser,
            evaluator=bundle.evaluator,
            llm=OfflineTaskLanguageModel(seed=77, noise_level=0.40),
        ).run(make_set_intersection_initial_state(subsets))

        self.assertEqual(res.best_thought.state["current"], expected)
        self.assertEqual(
            set_intersection_error_count(subsets, res.best_thought.state["current"]),
            0,
        )
        self.assertTrue(res.best_thought.valid)

    def test_cycle_detection_in_goo_and_grs(self) -> None:
        op_a = Generate(op_id="op_a")
        op_b = Generate(op_id="op_b")
        op_b.add_predecessor(op_a)
        op_a.add_predecessor(op_b)

        cyclic_goo = GraphOfOperations([op_a, op_b])
        with self.assertRaises(GraphTopologyError):
            cyclic_goo.topological_order()

        with self.assertRaises(GraphTopologyError):
            op_a.add_predecessor(op_a)

        grs = GraphReasoningState()
        v0 = grs.create_thought({"x": 0}, operation_id="seed")
        v1 = grs.create_thought({"x": 1}, operation_id="step", parent_ids=(v0.thought_id,))
        with self.assertRaises(GraphTopologyError):
            grs.add_edge(v1.thought_id, v0.thought_id)
        with self.assertRaises(GraphTopologyError):
            grs.add_thought(
                Thought(
                    thought_id="orphan",
                    state={},
                    operation_id="bad",
                    parent_ids=("nonexistent",),
                )
            )

    def test_urllib_llm_adapters_and_cli_json_report(self) -> None:
        # Test OpenAIUrllibBackend via mocked urlopen.
        fake_openai_payload = json.dumps(
            {"choices": [{"message": {"content": '{"result": [1, 2, 3]}'}}]}
        ).encode("utf-8")
        mock_resp = mock.MagicMock()
        mock_resp.read.return_value = fake_openai_payload
        mock_resp.__enter__.return_value = mock_resp

        with mock.patch("urllib.request.urlopen", return_value=mock_resp) as patched_open:
            openai_backend = OpenAIUrllibBackend(api_key="sk-test", model="gpt-4o-mini")
            out = openai_backend.query("Sort [3, 1, 2]", num_responses=2)
            self.assertEqual(len(out), 2)
            self.assertEqual(json.loads(out[0])["result"], [1, 2, 3])
            self.assertTrue(patched_open.called)

        # Test AnthropicUrllibBackend via mocked urlopen and env resolution.
        fake_anthropic_payload = json.dumps(
            {"content": [{"type": "text", "text": '{"result": [4, 5, 6]}'}]}
        ).encode("utf-8")
        mock_anth_resp = mock.MagicMock()
        mock_anth_resp.read.return_value = fake_anthropic_payload
        mock_anth_resp.__enter__.return_value = mock_anth_resp

        with mock.patch.dict(
            os.environ,
            {
                "OPENAI_API_KEY": "",
                "ANTHROPIC_API_KEY": "ak-test",
                "ANTHROPIC_MODEL": "messages-model-v1",
            },
            clear=False,
        ):
            backend = build_language_model_backend(prefer_env_llm=True)
            self.assertIsInstance(backend, AnthropicUrllibBackend)
            with mock.patch("urllib.request.urlopen", return_value=mock_anth_resp):
                a_out = backend.query("Sort [6, 4, 5]", num_responses=1)
                self.assertEqual(json.loads(a_out[0])["result"], [4, 5, 6])

        # Verify CLI JSON mode runs end-to-end with 0 exit code.
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["--trials", "2", "--seed", "42", "--json"])
        self.assertEqual(rc, 0)
        parsed_report = json.loads(buf.getvalue())
        for task_key in ("sorting_32", "set_intersection_8x28"):
            rows_by_name = {r["topology"]: r for r in parsed_report["tasks"][task_key]}
            self.assertEqual(rows_by_name["GoT"]["exact_accuracy"], 1.0)
            self.assertEqual(rows_by_name["GoT"]["mean_error"], 0.0)
            self.assertGreater(rows_by_name["GoT"]["volume_latency_ratio"], 2.0)


if __name__ == "__main__":
    unittest.main()
