"""Shared validation, deterministic RNG, payload codec, and graph metrics for use cases."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import re
from collections.abc import Iterable
from typing import Any, Optional

from thought_graph import ExecutionResult, thought_latency, thought_volume

_PAYLOAD_RE = re.compile(r"<USE_CASE_PAYLOAD>(.*?)</USE_CASE_PAYLOAD>", re.DOTALL)


def require_int(
    value: Any,
    name: str,
    *,
    min_value: Optional[int] = None,
    max_value: Optional[int] = None,
) -> int:
    """Validate an integer parameter, explicitly rejecting booleans and floats."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}.")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}.")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {value}.")
    return value


def require_float(
    value: Any,
    name: str,
    *,
    min_value: Optional[float] = None,
    max_value: Optional[float] = None,
    strictly_positive: bool = False,
) -> float:
    """Validate a finite numeric parameter, explicitly rejecting booleans and NaN/inf."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {type(value).__name__}.")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    if strictly_positive and val <= 0.0:
        raise ValueError(f"{name} must be > 0, got {val}.")
    if min_value is not None and val < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {val}.")
    if max_value is not None and val > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {val}.")
    return val


def require_bool(value: Any, name: str) -> bool:
    """Validate a strict boolean parameter."""
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool, got {type(value).__name__}.")
    return value


def require_non_empty_str(value: Any, name: str) -> str:
    """Validate a non-empty, non-whitespace string and return its stripped value."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string.")
    return value.strip()


def require_sequence(
    value: Any,
    name: str,
    *,
    min_len: int = 1,
) -> list[Any]:
    """Materialize an iterable (including generators/sets) into a deterministic list."""
    if isinstance(value, (str, bytes, bytearray, dict)) or not isinstance(value, Iterable):
        raise ValueError(f"{name} must be a sequence or iterable of items.")
    if isinstance(value, (set, frozenset)):
        items = sorted(
            value,
            key=lambda x: json.dumps(x, sort_keys=True, ensure_ascii=True, default=str),
        )
    else:
        items = list(value)
    if len(items) < min_len:
        raise ValueError(f"{name} must contain at least {min_len} item(s), got {len(items)}.")
    return items


def require_mapping(value: Any, name: str) -> dict[str, Any]:
    """Validate that value is a dictionary."""
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a mapping/dict, got {type(value).__name__}.")
    return value


def deterministic_rng(seed: int, *parts: Any) -> random.Random:
    """Derive a PYTHONHASHSEED-independent Random instance using SHA-256."""
    serialized = json.dumps(
        [seed, *parts],
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    digest = hashlib.sha256(serialized.encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def encode_payload(payload: dict[str, Any]) -> str:
    """Encode a canonical JSON payload inside prompt tags."""
    body = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return f"<USE_CASE_PAYLOAD>{body}</USE_CASE_PAYLOAD>"


def extract_payload(prompt: str) -> dict[str, Any]:
    """Decode a canonical JSON payload from prompt tags."""
    match = _PAYLOAD_RE.search(prompt)
    if not match:
        raise ValueError("Prompt does not contain a <USE_CASE_PAYLOAD> block.")
    data = json.loads(match.group(1))
    if not isinstance(data, dict):
        raise ValueError("Decoded <USE_CASE_PAYLOAD> must be a JSON object.")
    return data


def summarize_execution(execution: ExecutionResult) -> dict[str, Any]:
    """Extract deterministic GRS structural telemetry from an ExecutionResult."""
    best = execution.best_thought
    grs = execution.grs
    topo_order = grs.verify_dag()
    agg_vertices = [
        v
        for v in grs.vertices.values()
        if len(v.parent_ids) >= 2
    ]
    max_parents = max((len(v.parent_ids) for v in grs.vertices.values()), default=0)
    vol = thought_volume(grs, best)
    lat = thought_latency(grs, best)
    ratio = round(float(vol) / float(lat), 4) if lat > 0 else float(vol)
    return {
        "best_thought_id": best.thought_id,
        "valid": bool(best.valid),
        "score": round(float(best.score if best.score is not None else 0.0), 6),
        "volume": int(vol),
        "latency": int(lat),
        "volume_per_latency": ratio,
        "total_vertices": int(len(grs.vertices)),
        "total_edges": int(len(grs.edges)),
        "multi_parent_vertices": int(len(agg_vertices)),
        "max_in_degree": int(max_parents),
        "refinement_steps": int(best.refinement_step),
        "dag_topological_count": int(len(topo_order)),
    }


def deep_copy_json(obj: Any) -> Any:
    """Return an isolated deep copy of a JSON-compatible structure."""
    return copy.deepcopy(obj)
