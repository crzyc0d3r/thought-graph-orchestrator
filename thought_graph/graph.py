"""Core Graph Reasoning State (GRS), Thought vertex model, and volume/latency analyzers.

Implements the directed reasoning graph G = (V, E) and Graph of Operations (GoO)
execution DAG following Besta et al., "Graph of Thoughts: Solving Elaborate Problems
with Large Language Models" (https://arxiv.org/abs/2308.09687).
"""

from __future__ import annotations

import copy
import weakref
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional, Sequence, Union

if TYPE_CHECKING:
    from .operations import Operation


class GraphTopologyError(ValueError):
    """Raised when a reasoning graph or operation graph violates DAG constraints."""


@dataclass
class Thought:
    """A single reasoning vertex in the Graph Reasoning State G = (V, E)."""

    thought_id: str
    state: dict[str, Any]
    operation_id: str
    parent_ids: tuple[str, ...] = ()
    score: Optional[float] = None
    scored: bool = False
    valid: bool = False
    validated: bool = False
    refinement_step: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)
    _grs_ref: Optional[weakref.ReferenceType["GraphReasoningState"]] = field(
        default=None, repr=False, compare=False
    )

    def attach_graph(self, grs: "GraphReasoningState") -> None:
        """Bind a weak reference to the owning GraphReasoningState."""
        self._grs_ref = weakref.ref(grs)

    @property
    def attached_graph(self) -> Optional["GraphReasoningState"]:
        """Return the owning GraphReasoningState if still alive."""
        return self._grs_ref() if self._grs_ref is not None else None

    def to_dict(self) -> dict[str, Any]:
        """Serialize the vertex metadata and state into a plain dictionary."""
        return {
            "thought_id": self.thought_id,
            "state": copy.deepcopy(self.state),
            "operation_id": self.operation_id,
            "parent_ids": list(self.parent_ids),
            "score": self.score,
            "scored": self.scored,
            "valid": self.valid,
            "validated": self.validated,
            "refinement_step": self.refinement_step,
            "metadata": copy.deepcopy(self.metadata),
        }


@dataclass(frozen=True)
class VolumeLatencyReport:
    """Quantitative structural summary of a Thought vertex inside G = (V, E)."""

    thought_id: str
    volume: int
    latency: int
    total_vertices: int
    total_edges: int
    volume_per_latency: float
    ancestor_ids: tuple[str, ...]


class GraphReasoningState:
    """Stores full directed reasoning history G = (V, E) across operations."""

    def __init__(self) -> None:
        self.vertices: dict[str, Thought] = {}
        self.edges: list[tuple[str, str]] = []
        self._parents: dict[str, list[str]] = {}
        self._children: dict[str, list[str]] = {}
        self.operation_log: list[dict[str, Any]] = []
        self._next_index: int = 0

    def _allocate_id(self) -> str:
        while True:
            candidate = f"t{self._next_index}"
            self._next_index += 1
            if candidate not in self.vertices:
                return candidate

    def create_thought(
        self,
        state: dict[str, Any],
        operation_id: str,
        parent_ids: Sequence[str] = (),
        score: Optional[float] = None,
        valid: Optional[bool] = None,
        refinement_step: int = 0,
        metadata: Optional[dict[str, Any]] = None,
    ) -> Thought:
        """Create, register, and link a new Thought vertex in G = (V, E)."""
        dedup_parents = tuple(dict.fromkeys(parent_ids))
        thought = Thought(
            thought_id=self._allocate_id(),
            state=copy.deepcopy(state),
            operation_id=operation_id,
            parent_ids=dedup_parents,
            score=score,
            scored=score is not None,
            valid=bool(valid) if valid is not None else False,
            validated=valid is not None,
            refinement_step=refinement_step,
            metadata=copy.deepcopy(metadata) if metadata is not None else {},
        )
        return self.add_thought(thought)

    def add_thought(self, thought: Thought) -> Thought:
        """Register an explicit Thought vertex and record incoming parent edges."""
        tid = thought.thought_id
        if tid in self.vertices:
            raise GraphTopologyError(f"Duplicate Thought ID '{tid}' in GraphReasoningState.")
        dedup_parents: list[str] = []
        for pid in thought.parent_ids:
            if pid == tid:
                raise GraphTopologyError(f"Self-loop edge '{tid} -> {tid}' is not permitted.")
            if pid not in self.vertices:
                raise GraphTopologyError(
                    f"Parent Thought ID '{pid}' for vertex '{tid}' does not exist in GRS."
                )
            if pid not in dedup_parents:
                dedup_parents.append(pid)

        thought.parent_ids = tuple(dedup_parents)
        thought.attach_graph(self)
        self.vertices[tid] = thought
        self._parents[tid] = list(dedup_parents)
        self._children[tid] = []

        for pid in dedup_parents:
            self._children[pid].append(tid)
            self.edges.append((pid, tid))

        return thought

    def add_edge(self, parent_id: str, child_id: str) -> None:
        """Add a directed edge parent_id -> child_id while preserving DAG structure."""
        if parent_id not in self.vertices:
            raise GraphTopologyError(f"Unknown parent Thought ID '{parent_id}'.")
        if child_id not in self.vertices:
            raise GraphTopologyError(f"Unknown child Thought ID '{child_id}'.")
        if parent_id == child_id:
            raise GraphTopologyError(f"Self-loop edge '{parent_id} -> {child_id}' is invalid.")
        if parent_id in self._parents[child_id]:
            return

        # Check whether child_id can already reach parent_id (which would form a cycle).
        if child_id in self.ancestors(parent_id):
            raise GraphTopologyError(
                f"Adding edge '{parent_id} -> {child_id}' would create a cycle in GRS."
            )

        self._parents[child_id].append(parent_id)
        self._children[parent_id].append(child_id)
        self.edges.append((parent_id, child_id))
        child = self.vertices[child_id]
        child.parent_ids = tuple(self._parents[child_id])

    def resolve_id(self, thought_or_id: Union[Thought, str]) -> str:
        """Resolve a Thought instance or vertex ID string and verify membership."""
        tid = thought_or_id.thought_id if isinstance(thought_or_id, Thought) else str(thought_or_id)
        if tid not in self.vertices:
            raise KeyError(f"Thought vertex '{tid}' is not present in this GraphReasoningState.")
        return tid

    def get_thought(self, thought_or_id: Union[Thought, str]) -> Thought:
        """Retrieve a Thought vertex by instance or ID."""
        return self.vertices[self.resolve_id(thought_or_id)]

    def parents_of(self, thought_or_id: Union[Thought, str]) -> list[Thought]:
        """Return direct parent Thought vertices in G = (V, E)."""
        tid = self.resolve_id(thought_or_id)
        return [self.vertices[pid] for pid in self._parents[tid]]

    def children_of(self, thought_or_id: Union[Thought, str]) -> list[Thought]:
        """Return direct child Thought vertices in G = (V, E)."""
        tid = self.resolve_id(thought_or_id)
        return [self.vertices[cid] for cid in self._children[tid]]

    def record_operation(
        self,
        operation_id: str,
        operation_type: str,
        input_ids: Sequence[str],
        output_ids: Sequence[str],
        details: Optional[dict[str, Any]] = None,
    ) -> None:
        """Append an operation execution record to the reasoning trace."""
        self.operation_log.append(
            {
                "step": len(self.operation_log),
                "operation_id": operation_id,
                "operation_type": operation_type,
                "input_ids": list(input_ids),
                "output_ids": list(output_ids),
                "details": copy.deepcopy(details) if details is not None else {},
            }
        )

    def verify_dag(self) -> list[str]:
        """Verify G = (V, E) has valid endpoints and zero cycles; return topological order."""
        in_degree: dict[str, int] = {vid: 0 for vid in self.vertices}
        for pid, cid in self.edges:
            if pid not in self.vertices or cid not in self.vertices:
                raise GraphTopologyError(
                    f"Edge '{pid} -> {cid}' references a missing Thought vertex."
                )
            in_degree[cid] += 1

        ready: list[str] = [vid for vid, deg in in_degree.items() if deg == 0]
        cursor = 0
        while cursor < len(ready):
            current = ready[cursor]
            cursor += 1
            for child_id in self._children[current]:
                in_degree[child_id] -= 1
                if in_degree[child_id] == 0:
                    ready.append(child_id)

        if len(ready) != len(self.vertices):
            cyclic = [vid for vid, deg in in_degree.items() if deg > 0]
            raise GraphTopologyError(
                f"Cycle detected in GraphReasoningState involving vertices: {cyclic}"
            )
        return ready

    def ancestors(self, thought_or_id: Union[Thought, str]) -> set[str]:
        """Return exact set of preceding vertex IDs with a directed path to v in G."""
        target_id = self.resolve_id(thought_or_id)
        self.verify_dag()
        visited: set[str] = set()
        stack: list[str] = list(self._parents[target_id])
        while stack:
            curr = stack.pop()
            if curr not in visited:
                visited.add(curr)
                stack.extend(self._parents[curr])
        return visited

    def thought_volume(self, thought_or_id: Union[Thought, str]) -> int:
        """Compute Volume(v) = |ancestors(v)|, number of preceding thoughts reaching v."""
        return len(self.ancestors(thought_or_id))

    def thought_latency(self, thought_or_id: Union[Thought, str]) -> int:
        """Compute Latency(v), longest directed path length (in edges) from any root to v."""
        target_id = self.resolve_id(thought_or_id)
        topo_order = self.verify_dag()
        depth: dict[str, int] = {}
        for vid in topo_order:
            parents = self._parents[vid]
            if not parents:
                depth[vid] = 0
            else:
                depth[vid] = 1 + max(depth[pid] for pid in parents)
            if vid == target_id:
                return depth[vid]
        return depth[target_id]

    def analyze_vertex(self, thought_or_id: Union[Thought, str]) -> VolumeLatencyReport:
        """Compute a complete VolumeLatencyReport for vertex v."""
        tid = self.resolve_id(thought_or_id)
        topo_order = self.verify_dag()
        anc = self.ancestors(tid)
        ordered_anc = tuple(vid for vid in topo_order if vid in anc)
        vol = len(ordered_anc)
        lat = self.thought_latency(tid)
        ratio = float(vol) / float(lat) if lat > 0 else float(vol)
        return VolumeLatencyReport(
            thought_id=tid,
            volume=vol,
            latency=lat,
            total_vertices=len(self.vertices),
            total_edges=len(self.edges),
            volume_per_latency=ratio,
            ancestor_ids=ordered_anc,
        )


class GraphOfOperations:
    """Arbitrary directed acyclic execution graph (GoO) of thought operations."""

    def __init__(self, operations: Optional[Sequence["Operation"]] = None) -> None:
        self.operations: list["Operation"] = []
        self._op_by_id: dict[str, "Operation"] = {}
        if operations is not None:
            for op in operations:
                self.add_operation(op)

    def add_operation(self, operation: "Operation") -> "Operation":
        """Register an operation node in GoO."""
        if operation.op_id in self._op_by_id:
            if self._op_by_id[operation.op_id] is operation:
                return operation
            raise GraphTopologyError(
                f"Duplicate operation ID '{operation.op_id}' in GraphOfOperations."
            )
        self.operations.append(operation)
        self._op_by_id[operation.op_id] = operation
        return operation

    def append_operation(self, operation: "Operation") -> "Operation":
        """Wire all current leaf operations as predecessors of operation, then add it."""
        current_leaves = self.leaves
        for leaf in current_leaves:
            operation.add_predecessor(leaf)
        return self.add_operation(operation)

    @property
    def roots(self) -> list["Operation"]:
        """Return entry operations with no predecessors."""
        return [op for op in self.operations if not op.predecessors]

    @property
    def leaves(self) -> list["Operation"]:
        """Return terminal operations with no successors."""
        return [op for op in self.operations if not op.successors]

    def topological_order(self) -> list["Operation"]:
        """Validate the GoO DAG and return operations in deterministic execution order."""
        if not self.operations:
            raise GraphTopologyError("GraphOfOperations contains no operations.")

        in_degree: dict[str, int] = {}
        for op in self.operations:
            for pred in op.predecessors:
                if pred.op_id not in self._op_by_id or self._op_by_id[pred.op_id] is not pred:
                    raise GraphTopologyError(
                        f"Operation '{op.op_id}' depends on unregistered predecessor "
                        f"'{pred.op_id}'."
                    )
            for succ in op.successors:
                if succ.op_id not in self._op_by_id or self._op_by_id[succ.op_id] is not succ:
                    raise GraphTopologyError(
                        f"Operation '{op.op_id}' links to unregistered successor "
                        f"'{succ.op_id}'."
                    )
            in_degree[op.op_id] = len(op.predecessors)

        ready: list["Operation"] = [op for op in self.operations if in_degree[op.op_id] == 0]
        cursor = 0
        while cursor < len(ready):
            current = ready[cursor]
            cursor += 1
            for succ in current.successors:
                in_degree[succ.op_id] -= 1
                if in_degree[succ.op_id] == 0:
                    ready.append(succ)

        if len(ready) != len(self.operations):
            cyclic = [op.op_id for op in self.operations if in_degree[op.op_id] > 0]
            raise GraphTopologyError(
                f"Cycle detected in GraphOfOperations involving operations: {cyclic}"
            )
        return ready


def _resolve_graph_and_vertex(
    target: Union[Thought, str, GraphReasoningState],
    grs: Optional[Union[GraphReasoningState, Thought, str]] = None,
) -> tuple[GraphReasoningState, Union[Thought, str]]:
    if isinstance(target, GraphReasoningState):
        if grs is None or isinstance(grs, GraphReasoningState):
            raise ValueError("Expected a Thought vertex or vertex ID alongside GraphReasoningState.")
        return target, grs

    vertex: Union[Thought, str] = target
    if isinstance(grs, GraphReasoningState):
        return grs, vertex
    if grs is not None:
        raise TypeError("Second argument must be a GraphReasoningState instance when provided.")
    if isinstance(vertex, Thought) and vertex.attached_graph is not None:
        return vertex.attached_graph, vertex
    raise ValueError(
        "A GraphReasoningState must be supplied when analyzing a vertex ID or detached Thought."
    )


def thought_volume(
    target: Union[Thought, str, GraphReasoningState],
    grs: Optional[Union[GraphReasoningState, Thought, str]] = None,
) -> int:
    """Compute Volume(v) = |ancestors(v)| for vertex v in G = (V, E)."""
    resolved_grs, vertex = _resolve_graph_and_vertex(target, grs)
    return resolved_grs.thought_volume(vertex)


def thought_latency(
    target: Union[Thought, str, GraphReasoningState],
    grs: Optional[Union[GraphReasoningState, Thought, str]] = None,
) -> int:
    """Compute Latency(v), longest directed path length to vertex v in G = (V, E)."""
    resolved_grs, vertex = _resolve_graph_and_vertex(target, grs)
    return resolved_grs.thought_latency(vertex)
