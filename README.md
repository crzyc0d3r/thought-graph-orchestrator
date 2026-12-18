# thought-graph-orchestrator

**Arbitrary Directed Graph-of-Thoughts Reasoning Runtime** — extensible Python standard-library engine modeling intermediate thoughts as vertices in a directed acyclic reasoning trace with `Generate`, `Selector`, `Score`, `Validate`, `KeepBestN`, multi-parent `Aggregate`, and iterative `Refine` graph transformations.

Based on Besta et al., *"Graph of Thoughts: Solving Elaborate Problems with Large Language Models"*:
- Paper abstract & PDF: https://arxiv.org/abs/2308.09687
- HTML version: https://arxiv.org/html/2308.09687v1

---

## Architecture & Theoretical Foundations

Linear prompting chains (`CoT`) and strict branching trees (`ToT`) restrict how intermediate thoughts interact: chains cannot explore parallel decompositions, while trees discard sibling branches rather than merging partial solutions or repairing flawed vertices through feedback loops.

`thought-graph-orchestrator` separates **topology specification** from **task prompting and parsing** across four core abstractions:

1. **Graph of Operations (`GoO`)**: An arbitrary execution DAG of modular `Operation` nodes (`Generate`, `Selector`, `Score`, `Validate`, `KeepBestN`, `Aggregate`, `Refine`). `GoO` validates topological readiness and cycle freedom (`GraphOfOperations.topological_order()`) independently of concrete domain prompts.
2. **Graph Reasoning State (`GRS`)**: Records the live directed reasoning graph $`G = (V, E)`$ of `Thought` vertices. Every `Thought` stores a unique vertex ID, typed `state` dictionary, scalar `score`, `valid` flag, validation diagnostics, `refinement_step`, producing `operation_id`, and `parent_ids`. `GRS.verify_dag()` enforces acyclicity across all recorded reasoning transitions.
3. **Synergistic `Aggregate` & Iterative `Refine` Transformations**:
   - `Aggregate` combines $`k`$ distinct frontier thoughts $`(u_1, \dots, u_k)`$ into unified synthesis vertices $`v`$ while preserving all multi-parent incoming edges $`(u_i \to v) \in E`$.
   - `Refine` executes a bounded feedback loop (`max_refinements`, `stop_when_valid`) feeding validation diagnostics back into the prompter and recording each refinement step as an explicit lineage edge $`v_t \to v_{t+1}`$ in `GRS`.
4. **Thought Volume vs. Graph Latency Tradeoffs**:
   - **Thought Volume** $`\text{Volume}(v) = |\text{ancestors}(v)|`$ counts the exact number of preceding thoughts in $`G`$ that have a directed path to $`v`$ (information contributing to $`v`$).
   - **Graph Latency** $`\text{Latency}(v)`$ measures the longest directed path length (in edges) from any root seed vertex to $`v`$.

| Scheme | Structural Topology | Thought Volume $`\text{Volume}(v)`$ | Graph Latency $`\text{Latency}(v)`$ | Volume / Latency Ratio |
| :--- | :--- | :--- | :--- | :--- |
| **IO** | Single-shot generation | $`1`$ | $`1`$ | $`1.00\times`$ |
| **CoT** | Sequential chain of $`L`$ steps | $`L`$ | $`L`$ | $`1.00\times`$ |
| **ToT** | $`k`$-ary tree of depth $`d`$ (no branch merge) | $`d`$ | $`d`$ | $`1.00\times`$ |
| **GoT** | Four-way split and binary `Aggregate` before refinement | $`11`$ | $`4`$ | $`2.75\times`$ |

In the [four-way sorting test](tests/test_thought_graph.py), the final aggregate has one root, four split nodes, four branch winners, and two intermediate aggregates as ancestors. For $`K`$ branches, binary aggregation gives $`\mathcal{O}(K)`$ volume and $`\mathcal{O}(\log_2 K)`$ latency before refinement.

---

## GoT Execution Flow

![Four parallel thought branches merge in pairs before validation and bounded refinement.](docs/architecture.svg)

---

## CODE MAP

| File | Responsibility |
| :--- | :--- |
| `thought_graph/__init__.py` | Public package exports for graph models, operations, controller, topology builders, and task suites. |
| `thought_graph/graph.py` | `Thought` vertex model, `GraphReasoningState` (`GRS`), `GraphOfOperations` (`GoO`), DAG verification, `thought_volume(v)`, and `thought_latency(v)` analyzers. |
| `thought_graph/operations.py` | Decoupled `Prompter`/`Parser`/`Evaluator` protocols, `Operation` base class, and `Generate`, `Selector`, `Score`, `Validate`, `KeepBestN`, `Aggregate`, and `Refine` transformations. |
| `thought_graph/controller.py` | `Controller` executing `GoO` in topological order over `GRS`, plus reusable `build_io_topology`, `build_cot_topology`, `build_tot_topology`, and `build_got_topology` builders. |
| `thought_graph/llm_adapter.py` | Zero-dependency `urllib.request` `OpenAIUrllibBackend` and `AnthropicUrllibBackend` alongside deterministic seeded offline engines for 32-element sorting and multi-subset set intersection. |
| `thought_graph/cli.py` | Benchmark runner comparing `IO`, `CoT`, `ToT`, and `GoT` accuracy, error count, Thought Volume, and Graph Latency across sorting and set intersection. |
| `thought_graph/__main__.py` | Module entrypoint enabling `python -m thought_graph`. |
| `tests/test_thought_graph.py` | Unit tests covering 32-element split-sort-aggregate sorting, exact Thought Volume & Latency tradeoffs, iterative `Refine` loop convergence, multi-subset intersection, DAG cycle checks, and HTTP adapters. |
| `use_cases/__init__.py` | Public registry and exports for the three practical Graph-of-Thoughts domain use cases. |
| `use_cases/__main__.py` | CLI runner (`python -m use_cases` and `--json`) executing all practical use cases offline. |
| `use_cases/_common.py` | Strict input validation, `PYTHONHASHSEED`-invariant SHA-256 RNG derivation, prompt payload codec, and `GraphReasoningState` telemetry summarizer. |
| `use_cases/incident_rca_synthesis.py` | Multi-signal production incident RCA & remediation synthesis using 3-branch `Selector` fan-out, 3-parent `Aggregate`, and `Validate`-`Refine` runbook repair. |
| `use_cases/service_placement_synthesis.py` | Multi-region cloud service placement synthesis plugging custom adapters directly into `build_got_topology` (4-way call-graph partitioning, 2-level binary `Aggregate`, and `Refine`). |
| `use_cases/policy_spec_reconciliation.py` | Multi-team release policy reconciliation exercising chunked `Aggregate(group_size=2)`, `KeepBestN(prefer_valid=True)`, hard-contradiction escalation, and `Refine`. |
| `benchmarks/__init__.py` | Package exports for the offline use-case benchmark suite. |
| `benchmarks/bench_use_cases.py` | Wall-clock (`time.perf_counter`), isolated peak memory (`tracemalloc`), multi-topology baseline, and multi-scale benchmark CLI (`python -m benchmarks.bench_use_cases`). |
| `tests/test_use_cases.py` | End-to-end oracle, `Refine` repair, baseline differentiation, edge/invalid-input, determinism, isolation, CLI, and benchmark schema tests. |

---

## Practical Use Cases

Beyond the built-in sorting and set-intersection tasks, `use_cases/` provides three distinct, 100% offline operational workflows that decouple domain `Prompter`/`Parser`/`Evaluator` adapters from `GraphOfOperations`, `GraphReasoningState`, and `Controller`:

1. **Multi-Signal Production Incident RCA & Remediation Synthesis** ([`use_cases/incident_rca_synthesis.py`](use_cases/incident_rca_synthesis.py)):
   - Fans out an incident's metrics, error logs, and deployment timeline into three specialist branches via `Selector(project_fn=...)` and `Selector(predicate=...)`, filters branch candidates with `Score`/`KeepBestN`, merges cross-stream evidence through a 3-parent `Aggregate` vertex to defeat single-stream decoys, and repairs dependency-order, SLA-time, rollback-risk, and critical-service verification defects via `Validate` + `Refine`.
2. **Hierarchical Multi-Region Cloud Service Placement Synthesis** ([`use_cases/service_placement_synthesis.py`](use_cases/service_placement_synthesis.py)):
   - Plugs custom cloud-placement adapters directly into `build_got_topology` (demonstrating topology-domain decoupling). Partitions microservice fleets along connected call-graph cells, solves per-cell regional placement under data-residency constraints, merges sub-fleets through a 2-level binary `Aggregate` tree, and resolves global CPU/RAM headroom, inter-service latency SLAs, and monthly cost budgets via `Validate` + `Refine` with coupled-cell rebalancing.
3. **Multi-Team Release Policy Reconciliation & Conflict Synthesis** ([`use_cases/policy_spec_reconciliation.py`](use_cases/policy_spec_reconciliation.py)):
   - Reconciles overlapping numeric compliance thresholds and mandatory controls across Security, Privacy, SRE, FinOps, Platform, and Compliance policies. Uses `Selector` fan-out, chunked pairwise `Aggregate(group_size=2)` that merges upstream Thought states, validity-preferring `KeepBestN(prefer_valid=True)`, and bounded `Validate` + `Refine` fallback repair to enforce exact mandatory threshold intersections, complete source-team provenance, and explicit escalation of irreconcilable hard contradictions.

Run all three practical use cases offline:

```bash
python -m use_cases
python -m use_cases --json
python -m use_cases --use-case incident_rca_synthesis --seed 42 --scale large
```

---

## Benchmarks

Run the deterministic offline benchmark harness (scenario setup and validation excluded symmetrically from timed `time.perf_counter()` loops with per-scheme warm-up, isolated `tracemalloc` peak memory across representative trials, fair `IO`/`CoT`/`CoT+Refine`/`ToT`/`GreedyLocal` baselines on identical seeded scenarios, and `small`/`medium`/`large` scaling):

```bash
python -m benchmarks.bench_use_cases
python -m benchmarks.bench_use_cases --runs 10 --seed 42 --json
```

Measured local results (Python 3.13.9, Windows x86-64, `--runs 10 --seed 42 --noise 0.35`, offline standard-library execution; all GoT and baseline metrics averaged over the exact same 10 trials, with `small`/`medium`/`large` scaling sweeps averaging 4 trials at `--runs 10`):

| Use Case | Mean (ms) | p50 (ms) | p95 (ms) | Ops/sec | Peak Mem (KB) | GoT Vol/Lat | Mean Refinements | GoT / CoT / ToT Valid | Key Quality & Baseline Comparison |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- |
| `incident_rca_synthesis` | 5.46 | 5.29 | 7.28 | 183.2 | 248.7 | 2.21x | 0.4 | 100% / 20% / 100% | Root accuracy 100% across 3 rotating topologies vs IO 40% & CoT 70% (ToT 100% at 8.60 ms); fewer refinements than CoT+Refine (0.4 vs 1.1) |
| `service_placement_synthesis` | 18.66 | 17.44 | 22.65 | 53.6 | 516.3 | 2.40x | 1.0 | 100% / 70% / 100% | `$3,338/mo` vs GreedyLocal `$3,739/mo` (0% feasible, `-$401/mo`), CoT+Refine `$3,425/mo` (90% feasible, `-$87/mo`), and ToT `$3,398/mo` (31.14 ms) |
| `policy_spec_reconciliation` | 5.23 | 4.78 | 6.75 | 191.1 | 242.7 | 2.65x | 0.3 | 100% / 90% / 100% | 100% mandatory coverage & 5/5 rotating cross-team hard-conflict recall (vs IO 40%; CoT/ToT also 5/5); faster than ToT (5.23 ms vs 7.07 ms); 3.85x Vol/Lat at 6 teams |

*Ablation & trade-off note:* Adding `Refine` directly to `CoT` (`CoT+Refine`) runs at lower raw wall-clock latency (`2.15–8.99 ms`) because chains execute fewer vertices, but remains capped at `1.00x` Volume/Latency without parallel decomposition or multi-parent branch merging: on `incident_rca_synthesis`, `CoT+Refine` requires `2.75x` as many refinement steps (`1.1` vs `0.4`) to recover from unpartitioned decoy distraction across rotating topologies; on `service_placement_synthesis`, `GoT` achieves `100%` feasibility vs `CoT+Refine`'s `90%` (avoiding the leaf residency/overload local minimum that stalls `CoT+Refine` at 4 refinements on seed 42) and saves `$86.94/mo` (`$3,337.90` vs `$3,424.84`) across `1.0` mean refinement round (vs `0.6` for `CoT+Refine`, where 7/10 trials terminate early at 0 refinements on budget-feasible drafts still carrying `$106.29/mo` mean egress, while GoT's L2 merge consistently triggers 1 coupled-cell `Refine` round that reduces cross-region egress to `$11.48/mo`). Compared to `ToT`, `GoT` runs `1.35–1.67x` faster across all three workflows while delivering `2.21–2.65x` Volume/Latency (up to `3.85x` at 6 policy teams across 4 scaling trials). On `policy_spec_reconciliation`, `KeepBestN(prefer_valid=True)` after hierarchical merging already yields valid policies on 70% of medium trials, with `Refine` acting as a bounded repair net on the remaining 30%.

---

## Run & Test Instructions

No third-party packages are required (Python 3.10+ standard library only).

### 1. Run the Decomposable Reasoning Benchmark CLI

```bash
python -m thought_graph
```

Optional CLI flags:

```bash
python -m thought_graph --task sorting --trials 10 --seed 42 --noise 0.35
python -m thought_graph --json
```

### 2. Optional Environment-Variable HTTP LLM Backend

When `--use-env-llm` is passed, `build_language_model_backend` connects over `urllib.request` using standard environment variables (falling back automatically to the deterministic offline engine when unset):

```bash
# OpenAI Chat Completions API
export OPENAI_API_KEY="sk-..."
export OPENAI_MODEL="gpt-4o-mini"
python -m thought_graph --use-env-llm --trials 1

# Or Anthropic Messages API
export ANTHROPIC_API_KEY="..."
export ANTHROPIC_MODEL="your-configured-model-id"
python -m thought_graph --use-env-llm --trials 1
```

### 3. Run the Test Suite

```bash
python -m unittest discover -s tests -v
```
