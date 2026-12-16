"""Controller executing a Graph of Operations (GoO) and reusable topology builders."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .graph import (
    GraphOfOperations,
    GraphReasoningState,
    GraphTopologyError,
    Thought,
    VolumeLatencyReport,
)
from .operations import (
    Aggregate,
    Evaluator,
    Generate,
    KeepBestN,
    LanguageModelBackend,
    Operation,
    OperationExecutionContext,
    Parser,
    Prompter,
    Refine,
    Score,
    Selector,
    Validate,
)


@dataclass
class ExecutionResult:
    """Complete output and structural telemetry of a GoO execution."""

    grs: GraphReasoningState
    seed_thought: Thought
    final_thoughts: list[Thought]
    best_thought: Thought
    operation_outputs: dict[str, list[Thought]]
    metrics: VolumeLatencyReport


class Controller:
    """Executes a GraphOfOperations DAG over pluggable Prompter, Parser, and Evaluator."""

    def __init__(
        self,
        graph_of_operations: GraphOfOperations,
        prompter: Prompter,
        parser: Parser,
        evaluator: Evaluator,
        llm: LanguageModelBackend,
        higher_is_better: bool = True,
    ) -> None:
        self.graph_of_operations = graph_of_operations
        self.prompter = prompter
        self.parser = parser
        self.evaluator = evaluator
        self.llm = llm
        self.higher_is_better = higher_is_better

    def run(self, initial_state: dict[str, Any]) -> ExecutionResult:
        """Execute all operations in topological order starting from initial_state."""
        ordered_operations = self.graph_of_operations.topological_order()
        for op in ordered_operations:
            op.reset()

        grs = GraphReasoningState()
        seed_thought = grs.create_thought(
            state=initial_state,
            operation_id="seed",
            parent_ids=(),
        )

        context = OperationExecutionContext(
            prompter=self.prompter,
            parser=self.parser,
            evaluator=self.evaluator,
            llm=self.llm,
        )

        operation_outputs: dict[str, list[Thought]] = {}
        for op in ordered_operations:
            outputs = op.execute(
                grs=grs,
                context=context,
                operation_outputs=operation_outputs,
                seed_thoughts=[seed_thought],
            )
            operation_outputs[op.op_id] = outputs

        grs.verify_dag()

        final_thoughts: list[Thought] = []
        seen_ids: set[str] = set()
        for leaf in self.graph_of_operations.leaves:
            for thought in operation_outputs.get(leaf.op_id, []):
                if thought.thought_id not in seen_ids:
                    seen_ids.add(thought.thought_id)
                    final_thoughts.append(thought)

        if not final_thoughts:
            raise GraphTopologyError("GraphOfOperations produced zero terminal Thought vertices.")

        for thought in final_thoughts:
            if not thought.scored or thought.score is None:
                thought.score = float(self.evaluator.score(thought.state))
                thought.scored = True
            if not thought.validated:
                val_res = self.evaluator.validate(thought.state)
                if isinstance(val_res, tuple):
                    thought.valid = bool(val_res[0])
                    thought.metadata["validation_feedback"] = str(val_res[1])
                else:
                    thought.valid = bool(val_res)
                    thought.metadata["validation_feedback"] = ""
                thought.validated = True

        def best_key(item: tuple[int, Thought]) -> tuple[int, float, int]:
            idx, cand = item
            raw_score = float(cand.score if cand.score is not None else 0.0)
            directed = raw_score if self.higher_is_better else -raw_score
            return (1 if cand.valid else 0, directed, -idx)

        _, best_thought = max(enumerate(final_thoughts), key=best_key)
        metrics = grs.analyze_vertex(best_thought)

        return ExecutionResult(
            grs=grs,
            seed_thought=seed_thought,
            final_thoughts=final_thoughts,
            best_thought=best_thought,
            operation_outputs=operation_outputs,
            metrics=metrics,
        )


def build_io_topology() -> GraphOfOperations:
    """Single-shot Input-Output (IO) topology: Volume = 1, Latency = 1."""
    goo = GraphOfOperations()
    goo.append_operation(Generate(num_branches=1, phase="direct", op_id="io_generate"))
    goo.append_operation(Score(op_id="io_score"))
    goo.append_operation(Validate(op_id="io_validate"))
    return goo


def build_cot_topology(num_steps: int = 4) -> GraphOfOperations:
    """Sequential Chain-of-Thought (CoT) topology: Volume = L, Latency = L."""
    if num_steps < 1:
        raise ValueError("num_steps must be >= 1.")
    goo = GraphOfOperations()
    for step_idx in range(1, num_steps + 1):
        goo.append_operation(
            Generate(
                num_branches=1,
                phase=f"cot_step:{step_idx}:{num_steps}",
                op_id=f"cot_step_{step_idx}",
            )
        )
    goo.append_operation(Score(op_id="cot_score"))
    goo.append_operation(Validate(op_id="cot_validate"))
    return goo


def build_tot_topology(
    depth: int = 4,
    num_branches: int = 4,
    keep_best: int = 2,
) -> GraphOfOperations:
    """Branching Tree-of-Thoughts (ToT) topology without cross-branch aggregation."""
    if depth < 1:
        raise ValueError("depth must be >= 1.")
    if num_branches < 1:
        raise ValueError("num_branches must be >= 1.")
    if keep_best < 1:
        raise ValueError("keep_best must be >= 1.")

    goo = GraphOfOperations()
    for level in range(1, depth + 1):
        goo.append_operation(
            Generate(
                num_branches=num_branches,
                phase=f"tot_step:{level}:{depth}",
                op_id=f"tot_gen_L{level}",
            )
        )
        goo.append_operation(Score(op_id=f"tot_score_L{level}"))
        keep_count = 1 if level == depth else keep_best
        goo.append_operation(KeepBestN(n=keep_count, op_id=f"tot_keep_L{level}"))

    goo.append_operation(Validate(op_id="tot_validate"))
    return goo


def build_got_topology(
    num_splits: int = 4,
    branch_candidates: int = 4,
    merge_candidates: int = 3,
    max_refinements: int = 3,
    include_refine: bool = True,
) -> GraphOfOperations:
    """Decompose-solve-aggregate-refine Graph-of-Thoughts (GoT) topology."""
    if num_splits < 2:
        raise ValueError("GoT decomposition requires num_splits >= 2.")
    if branch_candidates < 1 or merge_candidates < 1:
        raise ValueError("Candidate counts must be >= 1.")

    goo = GraphOfOperations()
    split_op = Generate(
        num_branches=1,
        phase=f"split:{num_splits}",
        op_id="got_split",
    )
    goo.add_operation(split_op)

    branch_winners: list[Operation] = []
    for idx in range(num_splits):
        sel = Selector(index=idx, op_id=f"got_select_{idx}")
        sel.add_predecessor(split_op)
        goo.add_operation(sel)

        solve = Generate(
            num_branches=branch_candidates,
            phase="solve_subproblem",
            op_id=f"got_solve_{idx}",
        )
        solve.add_predecessor(sel)
        goo.add_operation(solve)

        score = Score(op_id=f"got_branch_score_{idx}")
        score.add_predecessor(solve)
        goo.add_operation(score)

        best = KeepBestN(n=1, op_id=f"got_branch_best_{idx}")
        best.add_predecessor(score)
        goo.add_operation(best)
        branch_winners.append(best)

    merge_level = 1
    frontier_ops = branch_winners
    while len(frontier_ops) > 1:
        next_level_ops: list[Operation] = []
        pair_index = 0
        cursor = 0
        while cursor < len(frontier_ops):
            if cursor + 1 < len(frontier_ops):
                left_op = frontier_ops[cursor]
                right_op = frontier_ops[cursor + 1]
                agg = Aggregate(
                    num_responses=merge_candidates,
                    phase="merge",
                    op_id=f"got_agg_L{merge_level}_{pair_index}",
                )
                agg.add_predecessor(left_op)
                agg.add_predecessor(right_op)
                goo.add_operation(agg)

                agg_score = Score(op_id=f"got_agg_score_L{merge_level}_{pair_index}")
                agg_score.add_predecessor(agg)
                goo.add_operation(agg_score)

                agg_best = KeepBestN(n=1, op_id=f"got_agg_best_L{merge_level}_{pair_index}")
                agg_best.add_predecessor(agg_score)
                goo.add_operation(agg_best)

                next_level_ops.append(agg_best)
                cursor += 2
                pair_index += 1
            else:
                next_level_ops.append(frontier_ops[cursor])
                cursor += 1
        frontier_ops = next_level_ops
        merge_level += 1

    merged_root = frontier_ops[0]
    pre_val = Validate(op_id="got_pre_validate")
    pre_val.add_predecessor(merged_root)
    goo.add_operation(pre_val)

    if include_refine:
        refine_op = Refine(
            max_refinements=max_refinements,
            num_branches=2,
            stop_when_valid=True,
            phase="refine",
            op_id="got_refine",
        )
        refine_op.add_predecessor(pre_val)
        goo.add_operation(refine_op)

        final_score = Score(op_id="got_final_score")
        final_score.add_predecessor(refine_op)
        goo.add_operation(final_score)

        final_val = Validate(op_id="got_final_validate")
        final_val.add_predecessor(final_score)
        goo.add_operation(final_val)

    return goo
