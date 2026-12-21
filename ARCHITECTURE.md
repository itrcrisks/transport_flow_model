# Architecture

How the code fits together **today**. Planned work lives in
[`DEVELOPMENT.md`](DEVELOPMENT.md); decisions and their reasoning live in
[`docs/adr/`](docs/adr/).

The package models transport network flows for infrastructure risk analysis: a
hazard damages links, traffic reroutes or fails to travel, and the resulting
cost is what the analysis is after.

## Modules

Everything is under `src/transport_flow_model/`.

| Module | Responsibility |
| --- | --- |
| `network.py` | `Network`: immutable topology plus per-link attributes as a `pyarrow.Table`; node factorization and lazily built CSR adjacency; builders from pandas, pyarrow and TNTP. |
| `demand.py` | `Demand`: OD demand in COO form (one row per pair), with a TNTP builder that tracks zone-to-node mapping for split centroids. |
| `assignment/` | `__init__`: `assign()`, the `METHODS` registry and `register_method`, background flow, reserved stubs for `"fw"`, `"bfw"`, `"staq"`. One module per backend: `sequential.py`, `congestion.py`, `msa.py`. `results.py`: `AssignmentResult`, `Provenance`, `LoadingReport`, `MSAReport` and the helpers that build result tables. Backends write paths as link positions; `assign` converts to ids. |
| `cost_models.py` | Link cost models (`LinkCostModel`): `GeneralisedCost`, `Li2026GB`, `as_cost_model`, `build_cost_model`. |
| `costs.py` | Volume-delay functions: the `CostFunction` protocol, `BPR`, `Conical`, `SpeedFlow`, and `beckmann_objective()`. |
| `convergence.py` | `relative_gap()` (convergence measure) and `link_costs()`. |
| `disruption/` | `scenarios.py`: `Scenario`, `LinkDelta`. `results.py`: `ScenarioResult`, `DisruptionResults`, `SweepResult`. `disrupt.py` and `sweep.py`: the entry points, both on `engine.py` (baseline preparation and the Rust engine, on link positions). `reassign.py`: `reroute="reassign"` with spillover. |
| `paths.py` | Path tables: link positions vs ids, `sum_link_attributes`, `LinkPathIndex`, merging and pair means. |
| `classes.py` | Demand classes carried through assignment and disruption without changing routing. |
| `schemas.py` | Column layouts of the result tables, and their empty forms. |
| `core.py` | The only module that imports the Rust extension `_core`. Wraps `allocate()`, `skim()`, `prepare()`, `prepare_disruption()`, `version()`. |
| `datasets.py` | Registry of benchmark datasets with checksums and cached downloads; `BEST_KNOWN` published objective values and equilibrium flows. |
| `io.py` | TNTP readers (`read_tntp`, `read_tntp_flows`, `TNTPInstance`). |
| `config.py` | `RunConfig`, a pydantic schema for JSON run configs, mapping 1:1 onto the API. |
| `radiation.py`, `constraints.py` | `RadiationModel` for OD estimation, and calibration against aggregate OD data. |

The Rust core is in `core/src/`: `core.rs` (graph algorithms, allocation,
disruption), `arrow_ffi.rs` (Arrow conversion), `lib.rs` (the PyO3 module).

## Run data flow

```
config.json
   │  RunConfig.from_json
   ▼
RunConfig ──load_network()──▶ Network ─┐
          ──load_demand()───▶ Demand ──┼──▶ assign(network, demand, method, **options)
          ──load_scenarios()─▶ [Scenario]                    │
                                  │                          ▼
                                  │                  AssignmentResult
                                  │                (link_flows, skims,
                                  │                 unassigned, paths?,
                                  │                 gap_history, provenance)
                                  │                          │
                                  └──────────┬───────────────┘
                                             ▼
                            disrupt(network, scenarios, base=...)
                                             │
                                             ▼
                                     DisruptionResults
                                (per-scenario rerouted / isolated /
                                 link_flows / losses, plus summary())
                                             │
                                             ▼
                                    CSV / Parquet outputs
```

`assign()` looks the method name up in `METHODS`, times the backend call, and
wraps the returned dict into an `AssignmentResult` with `Provenance` attached.
`disrupt()` runs a baseline assignment (or takes one), prepares the network and
the baseline paths once, then for each scenario reroutes the baseline flows
whose paths use a removed link.

`relative_gap(network, demand, flows)` is a post-hoc quality measure, not part
of the pipeline: it recomputes congested link costs, skims the least-cost time
for every OD pair, and returns how far total travel time exceeds
shortest-path travel time.

An iterative method does not need it. `"msa"` performs an all-or-nothing load
every iteration anyway, and that load puts every OD pair on its min-cost path,
so it already contains the shortest-path term: the gap is
`dot(t, x) / dot(t, y) - 1` for current flows `x` and the new load `y`, at no
extra cost. `relative_gap` is what an outside caller uses to check a solution
it did not produce.

That gap belongs to the iterate entering the pass, so MSA stops before
averaging again on all three of its exits — target reached, time limit, or
iteration budget. `provenance.relative_gap` is therefore always a measurement
of the flows returned beside it, not of the previous iterate. When the run
stops without reaching `target_gap` it emits a `ConvergenceWarning` naming the
passes performed, the gap reached and which budget ran out; the result is
still returned, because a partly converged flow pattern is a usable answer to
a screening run, but silence would let a caller mistake it for an equilibrium.

Entry points: `scripts/flow_model/flow_allocation.py` and
`scripts/flow_model/flow_disruptions.py` (config-driven runs),
`scripts/benchmark_assignment.py` (gap, wall time and peak RSS per case).

## The Python/Rust boundary

`core.py` is the whole of it. Inbound, `_to_table` normalizes a
`pyarrow.Table`, `RecordBatch` or `pandas.DataFrame` into a table and hands it
to `_core.<name>_ffi`. Outbound, Rust returns PyCapsule-wrapped Arrow C
streams, which `_from_ffi_stream` imports with
`pa.RecordBatchReader._import_from_c_capsule(...).read_all()` — no
serialization, no buffer copy.

| Python | Rust | Returns |
| --- | --- | --- |
| `core.allocate(network, od, capacity_constrained=, directed=)` | `allocate_ffi` | `od_flows`, `network_flows`, `unassigned_od` |
| `core.disrupt(network, od_flows, failed_edges, capacity_constrained=, directed=)` | `PreparedDisruption` | `rerouted_flows`, `network_flows`, `isolated_od`, `losses` |
| `core.skim(network, od_pairs, directed=)` | `skim_ffi` | one table: `origin_id`, `destination_id`, `cost` (null if unreachable) |
| `core.shortest_paths_from(network, origin, directed=)` | `shortest_paths_from_ffi` | one table: `node_id`, `cost` |
| `core.prepare(network)` | `PreparedNetwork` | a handle with `allocate`, `skim` and `set_costs` methods |
| `core.prepare_disruption(network, od_flows)` | `PreparedDisruption` | a handle with a `scenario(failed_edges)` method |
| `core.version()` | `version` | extension version string |

No other module may import `_core`; see
[ADR-0002](docs/adr/0002-arrow-tables-are-the-internal-interchange.md). The
extension is required, not optional: `import transport_flow_model` reaches
`core.py`, so a checkout without `maturin develop` cannot import the package.

## Extension points

- **A new assignment method** is a function registered into `METHODS` with
  `@register_method("name")`. It receives
  `(network, demand, include_paths=..., **options)` and returns a dict; it
  never builds an `AssignmentResult` itself. The reserved names `"fw"`,
  `"bfw"` and `"staq"` are filled in, not renamed — `"msa"` is the worked
  example of having done so. The full contract is
  [ADR-0001](docs/adr/0001-assignment-methods-are-registered-backends.md).
- **A batched query across the boundary** — `core.skim(network, od_pairs)`
  returns least-cost travel time per OD pair; `core.prepare(links)` and
  `core.prepare_disruption(links, paths)` return handles whose methods reuse
  one parse.
- **A new benchmark dataset** is an entry in `datasets.DATASETS` (URL,
  checksum, licence, provenance), optionally with a `BEST_KNOWN` published
  objective for validation.
- **A new disruption effect** is a `LinkDelta` attribute. Only link removal is
  implemented; other deltas raise `NotImplementedError`.
- **A volume-delay function** lives in `costs.py` and satisfies the
  `CostFunction` protocol: `travel_time(x)`, `integral(x)` and
  `derivative(x)`, each vectorised over links in network link order. `BPR`
  is the only implementation; `BPR.from_network` reads the `alpha`, `beta`
  and `capacity` link attributes when all three are present and treats the
  network as fixed-cost otherwise, and `convergence.link_costs` evaluates
  it. Cost functions are not yet selectable from `assign()` or `RunConfig`,
  and the Rust core has no mirror of them.

## Table schemas

All tables are `pyarrow.Table`. Identifier columns keep the caller's type
(string or integer); `flow`, `cost` and `value` are `float64` unless noted.

**Link table** (`Network.to_table()`) — required `from_node`, `to_node`,
`link_id` (unique); any other column is carried as a link attribute.
Attributes the code reads by name: `cost` (free-flow travel time, required by
assignment), `capacity`, `length`, `alpha`, `beta`.

**Demand table** (`Demand.to_table()`) — `origin_id`, `destination_id`,
`value` (cast to `float64` on construction); optional `origin_zone` /
`destination_zone` carry zone ids where they differ from node ids.

**`AssignmentResult`**

| Table | Columns |
| --- | --- |
| `link_flows` | the link table plus `flow`, in network link order |
| `skims` | `origin_id`, `destination_id`, `cost` (flow-weighted mean over assigned paths) |
| `unassigned` | `origin_id`, `destination_id`, `value` |
| `paths` (optional) | `origin_id`, `destination_id`, `flow`, `link_path` (list of link ids), `cost` |

plus `gap_history: tuple[float, ...]` and `provenance` (method, options,
iterations, relative gap, wall time, seed, package and core versions).

**`ScenarioResult`** — `rerouted` (path columns), `isolated`
(`origin_id`, `destination_id`, `value`), `link_flows`, and `losses`
(`origin_id`, `destination_id`, `flow`, `initial_cost`, `disrupted_cost`,
`rerouting_loss`). `DisruptionResults.summary()` aggregates to `scenario_id`,
`rerouted_flow`, `isolated_flow`, `rerouting_loss`.

### Flow dtypes

`link_flows_table` casts an all-integral `flow` column to `int64` by default
(`coerce_integral`), preserving the legacy allocator's output for the
`"sequential"` method. **Iterative methods must pass `coerce=False`** so link
flows stay `float64`: their first, all-or-nothing iteration produces integral
flows on integral demand while later averaged iterations do not, so the dtype
would otherwise depend on the iteration count.

## Cost of evaluating convergence

Evaluating `relative_gap` needs one shortest-path cost per OD pair. It asks
for them all in one `core.skim` call, which parses the network once and builds
one tree per distinct origin, and costs roughly 0.3-0.5x an all-or-nothing
pass — cheap enough to check every iteration. See the module docstring of
`convergence.py` for the measured numbers.

That is a recent change, and the general lesson is in `ADR-0002`: **do not put
a `core` call inside a Python loop without thinking about what it re-parses**.
Every `core` function parses its inputs and rebuilds the graph before doing any
work — on chicago-sketch, 85% of a `shortest_paths_from` call. Two loops used
to pay that per iteration:

| loop | before | after | how |
| --- | --- | --- | --- |
| `relative_gap` over origins | 0.47 s | 0.046 s | one batched `core.skim` |
| `disrupt` per scenario | 72 ms | 0.23 ms | `core.prepare_disruption` once, plus a link index |

Batch the call where a batch is natural; where it is not, parse once with
`core.prepare` or `core.prepare_disruption` and call methods on the handle.

The same rule applies inside a handle. `PreparedDisruption` keeps a CSR index
from link to the baseline paths using it, so a scenario reaches only the flows
it affects — on chicago-sketch a failed link is used by a median of 251 of
93 513 paths. Scanning them all instead cost 1.8 ms of every scenario, no-ops
included.

Remaining headroom: a scenario still copies the whole link table
(`edges_with_flows_removed_from_affected_paths`), so its floor is O(links) —
0.10 ms of the 0.23 ms here, and a real cost at 10M links.
