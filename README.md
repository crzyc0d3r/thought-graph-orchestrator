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
