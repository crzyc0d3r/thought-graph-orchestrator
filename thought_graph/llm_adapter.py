"""Optional stdlib urllib LLM adapters and deterministic offline decomposable task engines."""

from __future__ import annotations

import collections
import hashlib
import json
import math
import os
import random
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Optional, Union

PAYLOAD_PATTERN = re.compile(r"<TASK_PAYLOAD>(.*?)</TASK_PAYLOAD>", re.DOTALL)
JSON_OBJECT_PATTERN = re.compile(r"\{.*\}", re.DOTALL)


def _encode_payload(payload: dict[str, Any]) -> str:
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return f"<TASK_PAYLOAD>{serialized}</TASK_PAYLOAD>"


def _extract_payload(prompt: str) -> dict[str, Any]:
    match = PAYLOAD_PATTERN.search(prompt)
    if not match:
        raise ValueError("Prompt does not contain a <TASK_PAYLOAD> block.")
    data = json.loads(match.group(1))
    if not isinstance(data, dict):
        raise ValueError("Decoded <TASK_PAYLOAD> must be a JSON object.")
    return data


def _extract_json_dict(response: str) -> dict[str, Any]:
    stripped = response.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        inner = [ln for ln in lines if not ln.strip().startswith("```")]
        stripped = "\n".join(inner).strip()
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    match = JSON_OBJECT_PATTERN.search(stripped)
    if match:
        parsed = json.loads(match.group(0))
        if isinstance(parsed, dict):
            return parsed
    raise ValueError(f"Unable to parse JSON object from response: {response[:120]!r}")


class OpenAIUrllibBackend:
    """Zero-dependency OpenAI Chat Completions adapter using stdlib urllib.request."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        endpoint: str = "https://api.openai.com/v1/chat/completions",
        temperature: float = 0.7,
        timeout_seconds: float = 45.0,
    ) -> None:
        resolved_key = api_key or os.environ.get("OPENAI_API_KEY", "").strip()
        if not resolved_key:
            raise ValueError("OPENAI_API_KEY is required for OpenAIUrllibBackend.")
        self.api_key = resolved_key
        self.model = (model or os.environ.get("OPENAI_MODEL", "gpt-4o-mini")).strip()
        self.endpoint = endpoint
        self.temperature = temperature
        self.timeout_seconds = timeout_seconds

    def query(self, prompt: str, num_responses: int = 1) -> list[str]:
        if num_responses < 1:
            raise ValueError("num_responses must be >= 1.")
        body = json.dumps(
            {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": self.temperature,
                "n": num_responses,
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            self.endpoint,
            data=body,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout_seconds) as resp:
            payload = json.loads(resp.read().decode("utf-8"))

        choices = payload.get("choices", [])
        outputs = [str(choice["message"]["content"]) for choice in choices]
        if not outputs:
            raise RuntimeError("OpenAI endpoint returned zero completion choices.")
        while len(outputs) < num_responses:
            outputs.append(outputs[-1])
        return outputs[:num_responses]


class AnthropicUrllibBackend:
    """Zero-dependency Anthropic Messages API adapter using stdlib urllib.request."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        endpoint: str = "https://api.anthropic.com/v1/messages",
        max_tokens: int = 1024,
        temperature: float = 0.7,
        timeout_seconds: float = 45.0,
    ) -> None:
        resolved_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "").strip()
        if not resolved_key:
            raise ValueError("ANTHROPIC_API_KEY is required for AnthropicUrllibBackend.")
        resolved_model = (model or os.environ.get("ANTHROPIC_MODEL", "")).strip()
        if not resolved_model:
            raise ValueError(
                "ANTHROPIC_MODEL environment variable must be set when using ANTHROPIC_API_KEY."
            )
        self.api_key = resolved_key
        self.model = resolved_model
        self.endpoint = endpoint
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.timeout_seconds = timeout_seconds

    def _single_call(self, prompt: str) -> str:
        body = json.dumps(
            {
                "model": self.model,
                "max_tokens": self.max_tokens,
                "temperature": self.temperature,
                "messages": [{"role": "user", "content": prompt}],
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            self.endpoint,
            data=body,
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout_seconds) as resp:
            payload = json.loads(resp.read().decode("utf-8"))

        blocks = payload.get("content", [])
        texts = [str(b.get("text", "")) for b in blocks if b.get("type") == "text"]
        if not texts:
            raise RuntimeError("Anthropic endpoint returned no text content blocks.")
        return "\n".join(texts)

    def query(self, prompt: str, num_responses: int = 1) -> list[str]:
        if num_responses < 1:
            raise ValueError("num_responses must be >= 1.")
        return [self._single_call(prompt) for _ in range(num_responses)]


def count_inversions(values: list[int]) -> int:
    """Compute exact Kendall tau inversion count (0 iff sequence is non-decreasing)."""
    inversions = 0
    length = len(values)
    for i in range(length):
        vi = values[i]
        for j in range(i + 1, length):
            if vi > values[j]:
                inversions += 1
    return inversions


def multiset_discrepancy(reference: list[int], candidate: list[int]) -> int:
    """Compute exact L1 frequency difference across all distinct integers."""
    ref_counts = collections.Counter(reference)
    cand_counts = collections.Counter(candidate)
    all_keys = set(ref_counts) | set(cand_counts)
    return sum(abs(ref_counts[k] - cand_counts[k]) for k in all_keys)


def sorting_error_count(reference: list[int], candidate: list[int]) -> int:
    """Total sorting error: inversions + multiset discrepancy (0 iff candidate == sorted(reference))."""
    return count_inversions(candidate) + multiset_discrepancy(reference, candidate)


def set_intersection_error_count(
    active_sets: list[list[int]],
    candidate: list[int],
) -> int:
    """Symmetric-difference cardinality plus duplicate penalty (0 iff exact sorted unique intersection)."""
    if not active_sets:
        return len(candidate)
    expected = set(active_sets[0]).intersection(*(set(s) for s in active_sets[1:]))
    cand_set = set(candidate)
    duplicate_penalty = len(candidate) - len(cand_set)
    order_penalty = count_inversions(candidate)
    return len(cand_set ^ expected) + duplicate_penalty + order_penalty


class OfflineTaskLanguageModel:
    """Deterministic seeded reasoning engine simulating length-dependent generation noise.

    Large single-pass problems suffer realistic transpositions, omitted items, or
    membership errors, whereas GoT decomposition shrinks subproblem complexity,
    KeepBestN filters noisy branches, Aggregate merges sub-solutions, and Refine
    repairs remaining defects using validation feedback.
    """

    def __init__(self, seed: int = 42, noise_level: float = 0.35) -> None:
        if noise_level < 0.0:
            raise ValueError("noise_level must be >= 0.0.")
        self.seed = seed
        self.noise_level = noise_level
        self._call_counter = 0

    def _rng_for(self, prompt: str, sample_idx: int) -> random.Random:
        self._call_counter += 1
        digest = hashlib.sha256(
            f"{self.seed}:{self._call_counter}:{sample_idx}:{prompt}".encode("utf-8")
        ).digest()
        derived_seed = int.from_bytes(digest[:8], "big")
        return random.Random(derived_seed)

    def _sample_count(self, rng: random.Random, expected_rate: float) -> int:
        if expected_rate <= 0.0:
            return 0
        whole = int(math.floor(expected_rate))
        frac = expected_rate - whole
        extra = 1 if rng.random() < frac else 0
        jitter = 1 if (expected_rate > 0.25 and rng.random() < min(0.45, expected_rate * 0.25)) else 0
        return whole + extra + jitter

    def query(self, prompt: str, num_responses: int = 1) -> list[str]:
        if num_responses < 1:
            raise ValueError("num_responses must be >= 1.")
        payload = _extract_payload(prompt)
        task = str(payload.get("task", ""))
        outputs: list[str] = []
        for idx in range(num_responses):
            rng = self._rng_for(prompt, idx)
            if task == "sorting":
                result_obj = self._handle_sorting(payload, rng)
            elif task == "set_intersection":
                result_obj = self._handle_set_intersection(payload, rng)
            else:
                raise ValueError(f"Unsupported offline task type '{task}'.")
            outputs.append(json.dumps(result_obj))
        return outputs

    def _perturb_sorted_list(
        self,
        items: list[int],
        rng: random.Random,
        expected_swaps: float,
        corruption_prob: float,
    ) -> list[int]:
        arr = list(items)
        n = len(arr)
        if n <= 1:
            return arr

        num_swaps = self._sample_count(rng, expected_swaps)
        for _ in range(num_swaps):
            pos = rng.randrange(0, n - 1)
            span = min(n - 1, pos + rng.randint(1, min(3, n - 1 - pos)))
            arr[pos], arr[span] = arr[span], arr[pos]

        if self.noise_level > 0.0 and rng.random() < corruption_prob and n >= 4:
            replace_idx = rng.randrange(0, n)
            donor_idx = rng.randrange(0, n)
            arr[replace_idx] = arr[donor_idx]
        return arr

    def _handle_sorting(self, payload: dict[str, Any], rng: random.Random) -> dict[str, Any]:
        op = str(payload["op"])
        phase = str(payload.get("phase") or "direct")

        if op == "generate":
            reference = [int(x) for x in payload["reference"]]
            current = [int(x) for x in payload["current"]]
            n = len(current)

            if phase.startswith("split"):
                parts_spec = phase.split(":")
                num_splits = int(parts_spec[1]) if len(parts_spec) > 1 else 4
                num_splits = max(1, min(num_splits, max(1, len(reference))))
                parts: list[list[int]] = []
                total = len(reference)
                for idx in range(num_splits):
                    start = (idx * total) // num_splits
                    end = ((idx + 1) * total) // num_splits
                    parts.append(reference[start:end])
                return {"parts": parts}

            if phase.startswith("cot_step"):
                # Sequential pass: performs bounded adjacent bubble sweeps with length-32 slip noise.
                arr = list(current)
                sweeps = max(2, n // 5)
                for _ in range(sweeps):
                    for idx in range(len(arr) - 1):
                        if arr[idx] > arr[idx + 1] and rng.random() > 0.15 * self.noise_level:
                            arr[idx], arr[idx + 1] = arr[idx + 1], arr[idx]
                slip_rate = ((n / 12.0) ** 1.35) * self.noise_level * 0.45
                arr = self._perturb_sorted_list(
                    arr,
                    rng=rng,
                    expected_swaps=slip_rate,
                    corruption_prob=min(0.35, 0.08 * self.noise_level * (n / 16.0)),
                )
                return {"result": arr}

            if phase.startswith("tot_step"):
                # Tree expansion step on full unsplit sequence: improves order but retains
                # length-dependent transcription floor on large monolith lists.
                parts_spec = phase.split(":")
                level = int(parts_spec[1]) if len(parts_spec) > 1 else 1
                depth = int(parts_spec[2]) if len(parts_spec) > 2 else 4
                arr = list(current)
                sweeps = max(2, (n * level) // (2 * max(1, depth)))
                for _ in range(sweeps):
                    for idx in range(len(arr) - 1):
                        if arr[idx] > arr[idx + 1]:
                            arr[idx], arr[idx + 1] = arr[idx + 1], arr[idx]
                residual_rate = ((max(1, n) / 8.0) ** 1.35) * self.noise_level * 0.85
                arr = self._perturb_sorted_list(
                    arr,
                    rng=rng,
                    expected_swaps=residual_rate,
                    corruption_prob=min(0.45, 0.14 * self.noise_level * (n / 16.0)),
                )
                return {"result": arr}

            # Direct ('direct' for IO, 'solve_subproblem' for GoT 8-element slices)
            exact_sorted = sorted(reference)
            expected_swaps = ((max(1, len(reference)) / 8.0) ** 1.8) * self.noise_level * 0.85
            corruption_prob = (
                min(0.65, 0.22 * self.noise_level * (len(reference) / 8.0))
                if len(reference) > 10
                else 0.02 * self.noise_level
            )
            noisy = self._perturb_sorted_list(
                exact_sorted,
                rng=rng,
                expected_swaps=expected_swaps,
                corruption_prob=corruption_prob,
            )
            return {"result": noisy}

        if op == "aggregate":
            inputs = [[int(x) for x in seq] for seq in payload["inputs"]]
            merged = self._multiway_merge(inputs)
            merge_slip = ((len(merged) / 16.0) ** 1.25) * self.noise_level * 1.15
            noisy_merged = self._perturb_sorted_list(
                merged,
                rng=rng,
                expected_swaps=merge_slip,
                corruption_prob=0.0,
            )
            return {"result": noisy_merged}

        if op == "refine":
            reference = [int(x) for x in payload["reference"]]
            current = [int(x) for x in payload["current"]]
            repaired = self._progressive_sort_repair(reference, current)
            return {"result": repaired}

        raise ValueError(f"Unknown sorting operation '{op}'.")

    @staticmethod
    def _multiway_merge(sequences: list[list[int]]) -> list[int]:
        pointers = [0] * len(sequences)
        merged: list[int] = []
        while True:
            best_seq = -1
            best_val = 0
            for seq_idx, seq in enumerate(sequences):
                ptr = pointers[seq_idx]
                if ptr < len(seq):
                    val = seq[ptr]
                    if best_seq == -1 or val < best_val:
                        best_seq = seq_idx
                        best_val = val
            if best_seq == -1:
                break
            merged.append(best_val)
            pointers[best_seq] += 1
        return merged

    @staticmethod
    def _progressive_sort_repair(reference: list[int], current: list[int]) -> list[int]:
        """Deterministically repair a bounded batch of multiset and ordering defects per step."""
        arr = list(current)
        ref_counts = collections.Counter(reference)
        cur_counts = collections.Counter(arr)

        extras: list[int] = []
        missing: list[int] = []
        for val in sorted(set(ref_counts) | set(cur_counts)):
            diff = cur_counts[val] - ref_counts[val]
            if diff > 0:
                extras.extend([val] * diff)
            elif diff < 0:
                missing.extend([val] * (-diff))

        total_multiset_defects = len(extras) + len(missing)
        if total_multiset_defects > 0:
            # Fix up to ceil(defects / 2) (minimum 2) element discrepancies per iteration.
            budget = max(2, (total_multiset_defects + 1) // 2)
            used = 0
            for extra_val in extras:
                if used >= budget:
                    break
                if extra_val in arr:
                    arr.remove(extra_val)
                    used += 1
            for miss_val in missing:
                if used >= budget:
                    break
                # Insert miss_val near its sorted position.
                insert_at = 0
                while insert_at < len(arr) and arr[insert_at] <= miss_val:
                    insert_at += 1
                arr.insert(insert_at, miss_val)
                used += 1

        # Perform bounded bubble-repair sweeps so severe disorder converges over 2-3 steps,
        # while mild merge slips converge in 1 step.
        inv_before = count_inversions(arr)
        if inv_before > 0:
            sweep_budget = 3 if inv_before <= 5 else max(2, len(arr) // 4)
            for _ in range(sweep_budget):
                swapped = False
                for idx in range(len(arr) - 1):
                    if arr[idx] > arr[idx + 1]:
                        arr[idx], arr[idx + 1] = arr[idx + 1], arr[idx]
                        swapped = True
                if not swapped:
                    break

        return arr

    def _handle_set_intersection(
        self,
        payload: dict[str, Any],
        rng: random.Random,
    ) -> dict[str, Any]:
        op = str(payload["op"])
        phase = str(payload.get("phase") or "direct")

        if op == "generate":
            active_sets = [[int(x) for x in s] for s in payload["active_sets"]]
            has_candidate = bool(payload.get("has_candidate", False))
            current = [int(x) for x in payload.get("current", [])]

            if phase.startswith("split"):
                parts_spec = phase.split(":")
                num_splits = int(parts_spec[1]) if len(parts_spec) > 1 else 4
                if len(active_sets) >= num_splits and num_splits >= 2:
                    grouped: list[list[list[int]]] = []
                    total = len(active_sets)
                    for idx in range(num_splits):
                        start = (idx * total) // num_splits
                        end = ((idx + 1) * total) // num_splits
                        chunk = active_sets[start:end]
                        if chunk:
                            grouped.append(chunk)
                    return {"subset_groups": grouped}
                if len(active_sets) == 2:
                    first, second = active_sets[0], active_sets[1]
                    grouped = []
                    total = len(second)
                    for idx in range(num_splits):
                        start = (idx * total) // num_splits
                        end = ((idx + 1) * total) // num_splits
                        grouped.append([first, second[start:end]])
                    return {"subset_groups": grouped}
                return {"subset_groups": [active_sets]}

            exact = (
                sorted(set(active_sets[0]).intersection(*(set(s) for s in active_sets[1:])))
                if active_sets
                else []
            )
            universe = sorted({x for s in active_sets for x in s})
            freq = collections.Counter(x for s in active_sets for x in s)
            num_sets = len(active_sets)
            avg_size = (
                sum(len(s) for s in active_sets) / float(max(1, num_sets))
                if active_sets
                else 0.0
            )

            if phase.startswith("cot_step"):
                parts_spec = phase.split(":")
                step_idx = int(parts_spec[1]) if len(parts_spec) > 1 else 1
                total_steps = int(parts_spec[2]) if len(parts_spec) > 2 else 4
                # Progressive fold across subsets with carry-over noise.
                upto = max(2, min(num_sets, int(math.ceil((step_idx / total_steps) * num_sets))))
                running = set( current ) if (has_candidate and step_idx > 1) else set(active_sets[0])
                start_s = max(1, int(math.floor(((step_idx - 1) / total_steps) * num_sets)))
                for s in active_sets[start_s:upto]:
                    running &= set(s)
                noisy = self._corrupt_intersection_set(
                    candidate_set=running,
                    near_misses=[x for x in universe if x not in running and freq[x] >= max(2, num_sets - 2)],
                    rng=rng,
                    noise_rate=self.noise_level * (avg_size / 18.0) * 0.65,
                )
                return {"result": sorted(noisy)}

            if phase.startswith("tot_step"):
                base = set(current) if has_candidate else set(exact)
                near_misses = [
                    x for x in universe if x not in exact and freq[x] >= max(2, num_sets - 2)
                ]
                arities_rate = (
                    ((max(1, num_sets - 1) / 2.0) ** 1.35)
                    * (avg_size / 18.0)
                    * self.noise_level
                    * 0.85
                )
                if not has_candidate:
                    noisy = self._corrupt_intersection_set(base, near_misses, rng, arities_rate)
                else:
                    improved = set(base)
                    fps = sorted(improved - set(exact))
                    fns = sorted(set(exact) - improved)
                    if fps:
                        improved.remove(rng.choice(fps))
                    if fns and rng.random() > 0.25 * self.noise_level:
                        improved.add(rng.choice(fns))
                    noisy = self._corrupt_intersection_set(
                        improved,
                        near_misses,
                        rng,
                        noise_rate=arities_rate * 0.72,
                    )
                return {"result": sorted(noisy)}

            # Direct ('direct' for IO on 8 sets vs 'solve_subproblem' on 2 sets in GoT)
            near_misses = [
                x for x in universe if x not in exact and freq[x] >= max(1, num_sets - 2)
            ]
            difficulty = ((max(1, num_sets - 1)) ** 1.45) * (avg_size / 20.0) * self.noise_level * 0.55
            if num_sets <= 2:
                difficulty = (avg_size / 28.0) * self.noise_level * 0.28
            noisy = self._corrupt_intersection_set(set(exact), near_misses, rng, difficulty)
            return {"result": sorted(noisy)}

        if op == "aggregate":
            inputs = [[int(x) for x in seq] for seq in payload["inputs"]]
            merge_mode = str(payload.get("merge_mode", "intersect"))
            if not inputs:
                return {"result": []}
            if merge_mode == "union":
                combined = set().union(*(set(s) for s in inputs))
            else:
                combined = set(inputs[0]).intersection(*(set(s) for s in inputs[1:]))
            pool = sorted({x for s in inputs for x in s} - combined)
            slip_rate = (len(pool) / 24.0) * self.noise_level * 0.25
            noisy = self._corrupt_intersection_set(combined, pool, rng, slip_rate)
            return {"result": sorted(noisy)}

        if op == "refine":
            active_sets = [[int(x) for x in s] for s in payload["active_sets"]]
            current = [int(x) for x in payload["current"]]
            repaired = self._progressive_intersection_repair(active_sets, current)
            return {"result": repaired}

        raise ValueError(f"Unknown set_intersection operation '{op}'.")

    def _corrupt_intersection_set(
        self,
        candidate_set: set[int],
        near_misses: list[int],
        rng: random.Random,
        noise_rate: float,
    ) -> set[int]:
        mutated = set(candidate_set)
        flips = self._sample_count(rng, noise_rate)
        for _ in range(flips):
            if near_misses and (not mutated or rng.random() < 0.6):
                mutated.add(rng.choice(near_misses))
            elif mutated:
                victim = rng.choice(sorted(mutated))
                mutated.remove(victim)
        return mutated

    @staticmethod
    def _progressive_intersection_repair(
        active_sets: list[list[int]],
        current: list[int],
    ) -> list[int]:
        if not active_sets:
            return []
        expected = set(active_sets[0]).intersection(*(set(s) for s in active_sets[1:]))
        deduped = set(current)
        false_positives = sorted(deduped - expected)
        false_negatives = sorted(expected - deduped)
        total_defects = len(false_positives) + len(false_negatives)
        if total_defects == 0:
            return sorted(deduped)

        budget = max(2, (total_defects + 1) // 2)
        used = 0
        for fp in false_positives:
            if used >= budget:
                break
            deduped.discard(fp)
            used += 1
        for fn in false_negatives:
            if used >= budget:
                break
            deduped.add(fn)
            used += 1
        return sorted(deduped)


class SortingPrompter:
    """Task Prompter for decomposable integer list sorting."""

    def generate_prompt(
        self,
        state: dict[str, Any],
        num_branches: int = 1,
        phase: Optional[str] = None,
    ) -> str:
        del num_branches
        payload = {
            "task": "sorting",
            "op": "generate",
            "phase": phase or "direct",
            "current": list(state["current"]),
            "reference": list(state["reference"]),
        }
        if (phase or "").startswith("split"):
            parts_spec = (phase or "split:4").split(":")
            k = int(parts_spec[1]) if len(parts_spec) > 1 else 4
            instruction = (
                f"Partition the list into {k} contiguous sublists and return JSON "
                f'{{"parts": [[...], ...]}}.'
            )
        else:
            instruction = (
                "Sort the integer list in non-decreasing order preserving all duplicates, "
                'and return JSON {"result": [...]}.'
            )
        return f"{instruction}\n{_encode_payload(payload)}"

    def aggregate_prompt(
        self,
        states: list[dict[str, Any]],
        phase: Optional[str] = None,
    ) -> str:
        payload = {
            "task": "sorting",
            "op": "aggregate",
            "phase": phase or "merge",
            "inputs": [list(s["current"]) for s in states],
        }
        instruction = (
            "Merge the sorted integer sublists into one combined non-decreasing list "
            'preserving every element multiplicity, and return JSON {"result": [...]}.'
        )
        return f"{instruction}\n{_encode_payload(payload)}"

    def refine_prompt(
        self,
        state: dict[str, Any],
        feedback: str = "",
        step: int = 1,
        phase: Optional[str] = None,
    ) -> str:
        payload = {
            "task": "sorting",
            "op": "refine",
            "phase": phase or "refine",
            "step": step,
            "current": list(state["current"]),
            "reference": list(state["reference"]),
            "feedback": feedback,
        }
        instruction = (
            f"Repair the candidate sorted list using diagnostic feedback ({feedback}) "
            'and return JSON {"result": [...]}.'
        )
        return f"{instruction}\n{_encode_payload(payload)}"


class SortingParser:
    """Task Parser converting JSON sorting completions into Thought states."""

    def parse_generate_answer(
        self,
        state: dict[str, Any],
        responses: list[str],
        phase: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        if (phase or "").startswith("split"):
            parsed = _extract_json_dict(responses[0])
            parts = parsed.get("parts", [])
            states: list[dict[str, Any]] = []
            for idx, part in enumerate(parts):
                int_part = [int(x) for x in part]
                states.append(
                    {
                        "task": "sorting",
                        "original": list(state["original"]),
                        "reference": list(int_part),
                        "current": list(int_part),
                        "part_index": idx,
                    }
                )
            return states

        out: list[dict[str, Any]] = []
        for resp in responses:
            parsed = _extract_json_dict(resp)
            seq = [int(x) for x in parsed["result"]]
            out.append(
                {
                    "task": "sorting",
                    "original": list(state["original"]),
                    "reference": list(state["reference"]),
                    "current": seq,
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
        combined_ref: list[int] = []
        for st in states:
            combined_ref.extend(int(x) for x in st["reference"])
        original = list(states[0]["original"]) if states else list(combined_ref)

        merged_states: list[dict[str, Any]] = []
        for resp in responses:
            parsed = _extract_json_dict(resp)
            seq = [int(x) for x in parsed["result"]]
            merged_states.append(
                {
                    "task": "sorting",
                    "original": original,
                    "reference": list(combined_ref),
                    "current": seq,
                    "part_index": 0,
                }
            )
        return merged_states

    def parse_refine_answer(
        self,
        state: dict[str, Any],
        responses: list[str],
        feedback: str = "",
        step: int = 1,
        phase: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        del feedback, step, phase
        refined: list[dict[str, Any]] = []
        for resp in responses:
            parsed = _extract_json_dict(resp)
            seq = [int(x) for x in parsed["result"]]
            refined.append(
                {
                    "task": "sorting",
                    "original": list(state["original"]),
                    "reference": list(state["reference"]),
                    "current": seq,
                    "part_index": state.get("part_index", 0),
                }
            )
        return refined


class SortingEvaluator:
    """Exact inversion + multiset evaluator for sorting Thought states."""

    def score(self, state: dict[str, Any]) -> float:
        err = sorting_error_count(state["reference"], state["current"])
        return 1.0 / (1.0 + float(err))

    def validate(self, state: dict[str, Any]) -> tuple[bool, str]:
        reference = [int(x) for x in state["reference"]]
        current = [int(x) for x in state["current"]]
        inv = count_inversions(current)
        ref_counts = collections.Counter(reference)
        cur_counts = collections.Counter(current)

        missing = {
            k: ref_counts[k] - cur_counts[k]
            for k in sorted(ref_counts)
            if ref_counts[k] > cur_counts[k]
        }
        extras = {
            k: cur_counts[k] - ref_counts[k]
            for k in sorted(cur_counts)
            if cur_counts[k] > ref_counts[k]
        }

        if inv == 0 and not missing and not extras:
            return True, "valid_sorted_sequence"

        issues: list[str] = []
        if missing:
            issues.append(f"missing={missing}")
        if extras:
            issues.append(f"extras={extras}")
        if inv > 0:
            bad_positions = [
                idx for idx in range(len(current) - 1) if current[idx] > current[idx + 1]
            ][:5]
            issues.append(f"inversions={inv};adjacent_breaks={bad_positions}")
        return False, "; ".join(issues)


class SetIntersectionPrompter:
    """Task Prompter for multi-subset set-intersection decomposition."""

    def generate_prompt(
        self,
        state: dict[str, Any],
        num_branches: int = 1,
        phase: Optional[str] = None,
    ) -> str:
        del num_branches
        payload = {
            "task": "set_intersection",
            "op": "generate",
            "phase": phase or "direct",
            "active_sets": [list(s) for s in state["active_sets"]],
            "current": list(state.get("current", [])),
            "has_candidate": bool(state.get("has_candidate", False)),
        }
        if (phase or "").startswith("split"):
            parts_spec = (phase or "split:4").split(":")
            k = int(parts_spec[1]) if len(parts_spec) > 1 else 4
            instruction = (
                f"Partition the subsets into {k} disjoint groups for parallel pairwise "
                'intersection and return JSON {"subset_groups": [[[...], [...]], ...]}.'
            )
        else:
            instruction = (
                "Compute the sorted set intersection of all active integer sets "
                'and return JSON {"result": [...]}.'
            )
        return f"{instruction}\n{_encode_payload(payload)}"

    def aggregate_prompt(
        self,
        states: list[dict[str, Any]],
        phase: Optional[str] = None,
    ) -> str:
        merge_mode = "union" if any(s.get("merge_mode") == "union" for s in states) else "intersect"
        payload = {
            "task": "set_intersection",
            "op": "aggregate",
            "phase": phase or "merge",
            "merge_mode": merge_mode,
            "inputs": [list(s["current"]) for s in states],
        }
        instruction = (
            f"Combine partial set results via {merge_mode} in sorted unique order "
            'and return JSON {"result": [...]}.'
        )
        return f"{instruction}\n{_encode_payload(payload)}"

    def refine_prompt(
        self,
        state: dict[str, Any],
        feedback: str = "",
        step: int = 1,
        phase: Optional[str] = None,
    ) -> str:
        payload = {
            "task": "set_intersection",
            "op": "refine",
            "phase": phase or "refine",
            "step": step,
            "active_sets": [list(s) for s in state["active_sets"]],
            "current": list(state["current"]),
            "feedback": feedback,
        }
        instruction = (
            f"Repair the candidate intersection set using validation feedback ({feedback}) "
            'and return JSON {"result": [...]}.'
        )
        return f"{instruction}\n{_encode_payload(payload)}"


class SetIntersectionParser:
    """Task Parser converting JSON set-intersection completions into Thought states."""

    def parse_generate_answer(
        self,
        state: dict[str, Any],
        responses: list[str],
        phase: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        if (phase or "").startswith("split"):
            parsed = _extract_json_dict(responses[0])
            groups = parsed.get("subset_groups", [])
            merge_mode = "union" if len(state["active_sets"]) == 2 and len(groups) > 1 else "intersect"
            out_groups: list[dict[str, Any]] = []
            for idx, grp in enumerate(groups):
                int_sets = [[int(x) for x in subset] for subset in grp]
                out_groups.append(
                    {
                        "task": "set_intersection",
                        "all_sets": [list(s) for s in state["all_sets"]],
                        "active_sets": int_sets,
                        "current": [],
                        "has_candidate": False,
                        "merge_mode": merge_mode,
                        "part_index": idx,
                    }
                )
            return out_groups

        results: list[dict[str, Any]] = []
        for resp in responses:
            parsed = _extract_json_dict(resp)
            seq = [int(x) for x in parsed["result"]]
            results.append(
                {
                    "task": "set_intersection",
                    "all_sets": [list(s) for s in state["all_sets"]],
                    "active_sets": [list(s) for s in state["active_sets"]],
                    "current": seq,
                    "has_candidate": True,
                    "merge_mode": state.get("merge_mode", "intersect"),
                    "part_index": state.get("part_index", 0),
                }
            )
        return results

    def parse_aggregate_answer(
        self,
        states: list[dict[str, Any]],
        responses: list[str],
        phase: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        del phase
        merge_mode = "union" if any(s.get("merge_mode") == "union" for s in states) else "intersect"
        if merge_mode == "union" and states:
            first_set = list(states[0]["active_sets"][0])
            union_second: list[int] = []
            for st in states:
                if len(st["active_sets"]) > 1:
                    union_second.extend(int(x) for x in st["active_sets"][1])
            combined_active = [first_set, sorted(set(union_second))]
        else:
            combined_active = []
            for st in states:
                for subset in st["active_sets"]:
                    combined_active.append([int(x) for x in subset])

        all_sets = [list(s) for s in states[0]["all_sets"]] if states else combined_active
        merged: list[dict[str, Any]] = []
        for resp in responses:
            parsed = _extract_json_dict(resp)
            seq = [int(x) for x in parsed["result"]]
            merged.append(
                {
                    "task": "set_intersection",
                    "all_sets": all_sets,
                    "active_sets": combined_active,
                    "current": seq,
                    "has_candidate": True,
                    "merge_mode": merge_mode,
                    "part_index": 0,
                }
            )
        return merged

    def parse_refine_answer(
        self,
        state: dict[str, Any],
        responses: list[str],
        feedback: str = "",
        step: int = 1,
        phase: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        del feedback, step, phase
        refined: list[dict[str, Any]] = []
        for resp in responses:
            parsed = _extract_json_dict(resp)
            seq = [int(x) for x in parsed["result"]]
            refined.append(
                {
                    "task": "set_intersection",
                    "all_sets": [list(s) for s in state["all_sets"]],
                    "active_sets": [list(s) for s in state["active_sets"]],
                    "current": seq,
                    "has_candidate": True,
                    "merge_mode": state.get("merge_mode", "intersect"),
                    "part_index": state.get("part_index", 0),
                }
            )
        return refined


class SetIntersectionEvaluator:
    """Exact symmetric-difference and ordering evaluator for set intersection."""

    def score(self, state: dict[str, Any]) -> float:
        if not state.get("has_candidate", False):
            return 0.0
        err = set_intersection_error_count(state["active_sets"], state["current"])
        return 1.0 / (1.0 + float(err))

    def validate(self, state: dict[str, Any]) -> tuple[bool, str]:
        if not state.get("has_candidate", False):
            return False, "no_candidate_computed"

        active_sets = [[int(x) for x in s] for s in state["active_sets"]]
        candidate = [int(x) for x in state["current"]]
        expected = (
            set(active_sets[0]).intersection(*(set(s) for s in active_sets[1:]))
            if active_sets
            else set()
        )
        cand_set = set(candidate)
        fps = sorted(cand_set - expected)
        fns = sorted(expected - cand_set)
        dups = len(candidate) - len(cand_set)
        inv = count_inversions(candidate)

        if not fps and not fns and dups == 0 and inv == 0:
            return True, "valid_exact_intersection"

        issues: list[str] = []
        if fps:
            issues.append(f"false_positives={fps}")
        if fns:
            issues.append(f"missed_common={fns}")
        if dups > 0:
            issues.append(f"duplicates={dups}")
        if inv > 0:
            issues.append(f"inversions={inv}")
        return False, "; ".join(issues)


@dataclass(frozen=True)
class TaskBundle:
    """Grouped Prompter, Parser, and Evaluator for a reasoning benchmark task."""

    name: str
    prompter: Union[SortingPrompter, SetIntersectionPrompter]
    parser: Union[SortingParser, SetIntersectionParser]
    evaluator: Union[SortingEvaluator, SetIntersectionEvaluator]


def make_sorting_bundle() -> TaskBundle:
    """Construct Prompter, Parser, and Evaluator for 32-element list sorting."""
    return TaskBundle(
        name="sorting",
        prompter=SortingPrompter(),
        parser=SortingParser(),
        evaluator=SortingEvaluator(),
    )


def make_set_intersection_bundle() -> TaskBundle:
    """Construct Prompter, Parser, and Evaluator for multi-subset set intersection."""
    return TaskBundle(
        name="set_intersection",
        prompter=SetIntersectionPrompter(),
        parser=SetIntersectionParser(),
        evaluator=SetIntersectionEvaluator(),
    )


def make_sorting_initial_state(values: list[int]) -> dict[str, Any]:
    """Build initial Thought state dictionary for list sorting."""
    seq = [int(v) for v in values]
    return {
        "task": "sorting",
        "original": list(seq),
        "reference": list(seq),
        "current": list(seq),
        "part_index": 0,
    }


def make_set_intersection_initial_state(subsets: list[list[int]]) -> dict[str, Any]:
    """Build initial Thought state dictionary for multi-subset intersection."""
    cleaned = [sorted({int(v) for v in s}) for s in subsets]
    return {
        "task": "set_intersection",
        "all_sets": [list(s) for s in cleaned],
        "active_sets": [list(s) for s in cleaned],
        "current": [],
        "has_candidate": False,
        "merge_mode": "intersect",
        "part_index": 0,
    }


def generate_sorting_instance(seed: int = 42, length: int = 32) -> list[int]:
    """Generate a deterministic unsorted integer list with duplicates."""
    rng = random.Random(seed)
    return [rng.randint(0, 19) for _ in range(length)]


def generate_set_intersection_instance(
    seed: int = 42,
    num_subsets: int = 8,
    subset_size: int = 28,
    universe_size: int = 64,
    guaranteed_common: int = 7,
) -> list[list[int]]:
    """Generate deterministic overlapping subsets with non-trivial common and near-common items."""
    rng = random.Random(seed)
    universe = list(range(universe_size))
    common = set(rng.sample(universe, min(guaranteed_common, subset_size)))
    remaining_pool = [x for x in universe if x not in common]
    decoy_count = min(len(remaining_pool), 10)
    decoys = rng.sample(remaining_pool, decoy_count)

    subsets: list[list[int]] = []
    for subset_idx in range(num_subsets):
        chosen = set(common)
        # Include most decoys in all except 1 or 2 subsets to create realistic near-misses.
        for decoy_idx, decoy in enumerate(decoys):
            if (subset_idx + decoy_idx) % num_subsets != 0 and len(chosen) < subset_size:
                chosen.add(decoy)
        available = [x for x in remaining_pool if x not in chosen]
        needed = max(0, min(len(available), subset_size - len(chosen)))
        chosen.update(rng.sample(available, needed))
        subsets.append(sorted(chosen))
    return subsets


def build_language_model_backend(
    seed: int = 42,
    noise_level: float = 0.35,
    prefer_env_llm: bool = False,
) -> Union[OpenAIUrllibBackend, AnthropicUrllibBackend, OfflineTaskLanguageModel]:
    """Resolve HTTP LLM backend from environment variables if requested, else offline engine."""
    if prefer_env_llm:
        if os.environ.get("OPENAI_API_KEY", "").strip():
            return OpenAIUrllibBackend()
        if os.environ.get("ANTHROPIC_API_KEY", "").strip():
            return AnthropicUrllibBackend()
    return OfflineTaskLanguageModel(seed=seed, noise_level=noise_level)
