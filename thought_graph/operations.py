"""Modular Graph-of-Thoughts transformations decoupled from task prompts and parsers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from itertools import count
from typing import Any, Callable, Optional, Protocol, Sequence, Union, runtime_checkable

from .graph import GraphReasoningState, GraphTopologyError, Thought


@runtime_checkable
class LanguageModelBackend(Protocol):
    """Pluggable language model or deterministic reasoning backend."""

    def query(self, prompt: str, num_responses: int = 1) -> list[str]:
        """Return num_responses completions for the given prompt."""


@runtime_checkable
class Prompter(Protocol):
    """Formats structured Thought state dictionaries into operation prompts."""

    def generate_prompt(
        self,
        state: dict[str, Any],
        num_branches: int = 1,
        phase: Optional[str] = None,
    ) -> str:
        """Build a generation or decomposition prompt for a single Thought state."""

    def aggregate_prompt(
        self,
        states: list[dict[str, Any]],
        phase: Optional[str] = None,
    ) -> str:
        """Build a merge/synthesis prompt across multiple frontier Thought states."""

    def refine_prompt(
        self,
        state: dict[str, Any],
        feedback: str = "",
        step: int = 1,
        phase: Optional[str] = None,
    ) -> str:
        """Build an iterative repair prompt incorporating validation feedback."""


@runtime_checkable
class Parser(Protocol):
    """Parses raw backend responses into typed Thought state dictionaries."""

    def parse_generate_answer(
        self,
        state: dict[str, Any],
        responses: list[str],
        phase: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """Parse generation or split responses into derived Thought state dicts."""

    def parse_aggregate_answer(
        self,
        states: list[dict[str, Any]],
        responses: list[str],
        phase: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """Parse aggregation responses into merged Thought state dicts."""

    def parse_refine_answer(
        self,
        state: dict[str, Any],
        responses: list[str],
        feedback: str = "",
        step: int = 1,
        phase: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """Parse refinement responses into improved Thought state dicts."""


@runtime_checkable
class Evaluator(Protocol):
    """Task-specific scalar scoring and validity checker for Thought states."""

    def score(self, state: dict[str, Any]) -> float:
        """Assign a scalar quality score to a Thought state."""

    def validate(self, state: dict[str, Any]) -> Union[bool, tuple[bool, str]]:
        """Check whether a Thought state satisfies task constraints."""


@dataclass
class OperationExecutionContext:
    """Runtime bundle injected by Controller when executing an Operation."""

    prompter: Prompter
    parser: Parser
    evaluator: Evaluator
    llm: LanguageModelBackend


def _unpack_validation(result: Union[bool, tuple[bool, str]]) -> tuple[bool, str]:
    if isinstance(result, tuple):
        is_valid, feedback = result
        return bool(is_valid), str(feedback)
    return bool(result), ""


class Operation(ABC):
    """Abstract base node in a Graph of Operations (GoO)."""

    _id_sequence = count(1)
    op_type: str = "operation"

    def __init__(self, op_id: Optional[str] = None) -> None:
        seq = next(Operation._id_sequence)
        self.op_id: str = op_id if op_id is not None else f"{self.op_type}_{seq}"
        self.predecessors: list[Operation] = []
        self.successors: list[Operation] = []
        self.executed: bool = False

    def reset(self) -> None:
        """Clear per-run execution state so GoO can be executed repeatedly."""
        self.executed = False

    def add_predecessor(self, operation: "Operation") -> "Operation":
        """Register an upstream dependency operation -> self."""
        if operation is self:
            raise GraphTopologyError(f"Operation '{self.op_id}' cannot depend on itself.")
        if operation not in self.predecessors:
            self.predecessors.append(operation)
        if self not in operation.successors:
            operation.successors.append(self)
        return self

    def add_successor(self, operation: "Operation") -> "Operation":
        """Register a downstream dependent operation self -> operation."""
        operation.add_predecessor(self)
        return operation

    def can_execute(self) -> bool:
        """Return True iff every predecessor operation has completed execution."""
        return all(pred.executed for pred in self.predecessors)

    def collect_inputs(
        self,
        operation_outputs: dict[str, list[Thought]],
        seed_thoughts: list[Thought],
    ) -> list[Thought]:
        """Gather deduplicated input frontier thoughts in deterministic order."""
        if not self.predecessors:
            return list(seed_thoughts)

        collected: list[Thought] = []
        seen_ids: set[str] = set()
        for pred in self.predecessors:
            for thought in operation_outputs.get(pred.op_id, []):
                if thought.thought_id not in seen_ids:
                    seen_ids.add(thought.thought_id)
                    collected.append(thought)
        return collected

    def execute(
        self,
        grs: GraphReasoningState,
        context: OperationExecutionContext,
        operation_outputs: dict[str, list[Thought]],
        seed_thoughts: list[Thought],
    ) -> list[Thought]:
        """Verify readiness, transform frontier thoughts, and log execution in GRS."""
        if not self.can_execute():
            pending = [p.op_id for p in self.predecessors if not p.executed]
            raise RuntimeError(
                f"Operation '{self.op_id}' cannot execute before predecessors: {pending}"
            )

        inputs = self.collect_inputs(operation_outputs, seed_thoughts)
        outputs = self._execute(grs, context, inputs)
        self.executed = True
        grs.record_operation(
            operation_id=self.op_id,
            operation_type=self.op_type,
            input_ids=[t.thought_id for t in inputs],
            output_ids=[t.thought_id for t in outputs],
        )
        return outputs

    @abstractmethod
    def _execute(
        self,
        grs: GraphReasoningState,
        context: OperationExecutionContext,
        inputs: list[Thought],
    ) -> list[Thought]:
        """Perform concrete thought transformation over input frontier vertices."""


class Generate(Operation):
    """One-to-many branching or sequential step generation transformation."""

    op_type = "generate"

    def __init__(
        self,
        num_branches: int = 1,
        steps: int = 1,
        phase: Optional[str] = None,
        op_id: Optional[str] = None,
    ) -> None:
        if num_branches < 1:
            raise ValueError("num_branches must be >= 1.")
        if steps < 1:
            raise ValueError("steps must be >= 1.")
        super().__init__(op_id=op_id)
        self.num_branches = num_branches
        self.steps = steps
        self.phase = phase

    def _execute(
        self,
        grs: GraphReasoningState,
        context: OperationExecutionContext,
        inputs: list[Thought],
    ) -> list[Thought]:
        frontier = list(inputs)
        for _ in range(self.steps):
            next_frontier: list[Thought] = []
            for parent in frontier:
                prompt = context.prompter.generate_prompt(
                    parent.state,
                    num_branches=self.num_branches,
                    phase=self.phase,
                )
                responses = context.llm.query(prompt, num_responses=self.num_branches)
                parsed_states = context.parser.parse_generate_answer(
                    parent.state,
                    responses,
                    phase=self.phase,
                )
                for child_state in parsed_states:
                    vertex = grs.create_thought(
                        state=child_state,
                        operation_id=self.op_id,
                        parent_ids=(parent.thought_id,),
                        metadata={"phase": self.phase} if self.phase else {},
                    )
                    next_frontier.append(vertex)
            frontier = next_frontier
        return frontier


class Selector(Operation):
    """Selects, routes, or projects subsets of frontier thoughts into sub-branches."""

    op_type = "selector"

    def __init__(
        self,
        selector_fn: Optional[Callable[[list[Thought]], Sequence[Thought]]] = None,
        predicate: Optional[Callable[[Thought], bool]] = None,
        index: Optional[int] = None,
        indices: Optional[Sequence[int]] = None,
        project_fn: Optional[Callable[[Thought], Sequence[dict[str, Any]]]] = None,
        op_id: Optional[str] = None,
    ) -> None:
        super().__init__(op_id=op_id)
        self.selector_fn = selector_fn
        self.predicate = predicate
        self.index = index
        self.indices = tuple(indices) if indices is not None else None
        self.project_fn = project_fn

    def _execute(
        self,
        grs: GraphReasoningState,
        context: OperationExecutionContext,
        inputs: list[Thought],
    ) -> list[Thought]:
        del context
        if self.selector_fn is not None:
            selected = list(self.selector_fn(inputs))
        elif self.predicate is not None:
            selected = [t for t in inputs if self.predicate(t)]
        elif self.index is not None:
            if -len(inputs) <= self.index < len(inputs):
                selected = [inputs[self.index]]
            else:
                selected = []
        elif self.indices is not None:
            selected = [inputs[i] for i in self.indices if -len(inputs) <= i < len(inputs)]
        else:
            selected = list(inputs)

        if self.project_fn is None:
            return selected

        projected: list[Thought] = []
        for parent in selected:
            for sub_state in self.project_fn(parent):
                vertex = grs.create_thought(
                    state=sub_state,
                    operation_id=self.op_id,
                    parent_ids=(parent.thought_id,),
                )
                projected.append(vertex)
        return projected


class Score(Operation):
    """Evaluates frontier Thought states and assigns scalar quality scores."""

    op_type = "score"

    def __init__(
        self,
        score_fn: Optional[Callable[[dict[str, Any]], float]] = None,
        op_id: Optional[str] = None,
    ) -> None:
        super().__init__(op_id=op_id)
        self.score_fn = score_fn

    def _execute(
        self,
        grs: GraphReasoningState,
        context: OperationExecutionContext,
        inputs: list[Thought],
    ) -> list[Thought]:
        del grs
        scorer = self.score_fn if self.score_fn is not None else context.evaluator.score
        for thought in inputs:
            thought.score = float(scorer(thought.state))
            thought.scored = True
        return list(inputs)


class Validate(Operation):
    """Evaluates validity predicates and attaches diagnostic feedback to Thought vertices."""

    op_type = "validate"

    def __init__(
        self,
        validate_fn: Optional[Callable[[dict[str, Any]], Union[bool, tuple[bool, str]]]] = None,
        filter_invalid: bool = False,
        op_id: Optional[str] = None,
    ) -> None:
        super().__init__(op_id=op_id)
        self.validate_fn = validate_fn
        self.filter_invalid = filter_invalid

    def _execute(
        self,
        grs: GraphReasoningState,
        context: OperationExecutionContext,
        inputs: list[Thought],
    ) -> list[Thought]:
        del grs
        validator = (
            self.validate_fn if self.validate_fn is not None else context.evaluator.validate
        )
        for thought in inputs:
            is_valid, feedback = _unpack_validation(validator(thought.state))
            thought.valid = is_valid
            thought.validated = True
            thought.metadata["validation_feedback"] = feedback

        if self.filter_invalid:
            return [t for t in inputs if t.valid]
        return list(inputs)


class KeepBestN(Operation):
    """Prunes frontier to top-N highest-scoring Thought vertices."""

    op_type = "keep_best_n"

    def __init__(
        self,
        n: int = 1,
        higher_is_better: bool = True,
        prefer_valid: bool = False,
        op_id: Optional[str] = None,
    ) -> None:
        if n < 1:
            raise ValueError("KeepBestN requires n >= 1.")
        super().__init__(op_id=op_id)
        self.n = n
        self.higher_is_better = higher_is_better
        self.prefer_valid = prefer_valid

    def _execute(
        self,
        grs: GraphReasoningState,
        context: OperationExecutionContext,
        inputs: list[Thought],
    ) -> list[Thought]:
        del grs
        for thought in inputs:
            if not thought.scored or thought.score is None:
                thought.score = float(context.evaluator.score(thought.state))
                thought.scored = True

        def rank_key(item: tuple[int, Thought]) -> tuple[float, float, int]:
            idx, thought = item
            raw_score = float(thought.score if thought.score is not None else 0.0)
            directed_score = raw_score if self.higher_is_better else -raw_score
            validity_rank = (1.0 if thought.valid else 0.0) if self.prefer_valid else 0.0
            # Negate index so earlier candidates win exact ties when sorting descending.
            return (validity_rank, directed_score, -idx)

        ranked = sorted(enumerate(inputs), key=rank_key, reverse=True)
        return [thought for _, thought in ranked[: self.n]]


class Aggregate(Operation):
    """Synergistically merges k distinct frontier thoughts while preserving multi-parent edges."""

    op_type = "aggregate"

    def __init__(
        self,
        num_responses: int = 1,
        group_size: Optional[int] = None,
        phase: Optional[str] = None,
        op_id: Optional[str] = None,
    ) -> None:
        if num_responses < 1:
            raise ValueError("num_responses must be >= 1.")
        if group_size is not None and group_size < 1:
            raise ValueError("group_size must be >= 1 when specified.")
        super().__init__(op_id=op_id)
        self.num_responses = num_responses
        self.group_size = group_size
        self.phase = phase

    def _execute(
        self,
        grs: GraphReasoningState,
        context: OperationExecutionContext,
        inputs: list[Thought],
    ) -> list[Thought]:
        if not inputs:
            return []

        if self.group_size is None:
            groups = [inputs]
        else:
            groups = [
                inputs[idx : idx + self.group_size]
                for idx in range(0, len(inputs), self.group_size)
            ]

        merged_vertices: list[Thought] = []
        for group in groups:
            parent_ids = tuple(t.thought_id for t in group)
            parent_states = [t.state for t in group]
            prompt = context.prompter.aggregate_prompt(parent_states, phase=self.phase)
            responses = context.llm.query(prompt, num_responses=self.num_responses)
            parsed_states = context.parser.parse_aggregate_answer(
                parent_states,
                responses,
                phase=self.phase,
            )
            for merged_state in parsed_states:
                vertex = grs.create_thought(
                    state=merged_state,
                    operation_id=self.op_id,
                    parent_ids=parent_ids,
                    metadata={
                        "aggregated_count": len(parent_ids),
                        "phase": self.phase,
                    },
                )
                merged_vertices.append(vertex)
        return merged_vertices


class Refine(Operation):
    """Iterative feedback transformation improving thoughts until valid or max_refinements."""

    op_type = "refine"

    def __init__(
        self,
        max_refinements: int = 3,
        num_branches: int = 1,
        stop_when_valid: bool = True,
        higher_is_better: bool = True,
        score_fn: Optional[Callable[[dict[str, Any]], float]] = None,
        validate_fn: Optional[Callable[[dict[str, Any]], Union[bool, tuple[bool, str]]]] = None,
        phase: Optional[str] = None,
        op_id: Optional[str] = None,
    ) -> None:
        if max_refinements < 1:
            raise ValueError("max_refinements must be >= 1.")
        if num_branches < 1:
            raise ValueError("num_branches must be >= 1.")
        super().__init__(op_id=op_id)
        self.max_refinements = max_refinements
        self.num_branches = num_branches
        self.stop_when_valid = stop_when_valid
        self.higher_is_better = higher_is_better
        self.score_fn = score_fn
        self.validate_fn = validate_fn
        self.phase = phase

    def _evaluate(self, thought: Thought, context: OperationExecutionContext) -> None:
        scorer = self.score_fn if self.score_fn is not None else context.evaluator.score
        validator = (
            self.validate_fn if self.validate_fn is not None else context.evaluator.validate
        )
        thought.score = float(scorer(thought.state))
        thought.scored = True
        is_valid, feedback = _unpack_validation(validator(thought.state))
        thought.valid = is_valid
        thought.validated = True
        thought.metadata["validation_feedback"] = feedback

    def _execute(
        self,
        grs: GraphReasoningState,
        context: OperationExecutionContext,
        inputs: list[Thought],
    ) -> list[Thought]:
        refined_outputs: list[Thought] = []

        for initial_thought in inputs:
            current = initial_thought
            if not current.scored or not current.validated:
                self._evaluate(current, context)

            if self.stop_when_valid and current.valid:
                refined_outputs.append(current)
                continue

            for iteration in range(1, self.max_refinements + 1):
                feedback = str(current.metadata.get("validation_feedback", ""))
                prompt = context.prompter.refine_prompt(
                    current.state,
                    feedback=feedback,
                    step=iteration,
                    phase=self.phase,
                )
                responses = context.llm.query(prompt, num_responses=self.num_branches)
                candidate_states = context.parser.parse_refine_answer(
                    current.state,
                    responses,
                    feedback=feedback,
                    step=iteration,
                    phase=self.phase,
                )
                if not candidate_states:
                    break

                candidates: list[Thought] = []
                for c_state in candidate_states:
                    candidate = grs.create_thought(
                        state=c_state,
                        operation_id=self.op_id,
                        parent_ids=(current.thought_id,),
                        refinement_step=current.refinement_step + 1,
                        metadata={
                            "refined_from": current.thought_id,
                            "refinement_iteration": iteration,
                        },
                    )
                    self._evaluate(candidate, context)
                    candidates.append(candidate)

                def candidate_key(item: tuple[int, Thought]) -> tuple[int, float, int]:
                    idx, cand = item
                    raw = float(cand.score if cand.score is not None else 0.0)
                    directed = raw if self.higher_is_better else -raw
                    return (1 if cand.valid else 0, directed, -idx)

                _, best_candidate = max(enumerate(candidates), key=candidate_key)
                current = best_candidate

                if self.stop_when_valid and current.valid:
                    break

            refined_outputs.append(current)

        return refined_outputs
