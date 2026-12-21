# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
While the major version is 0, minor releases may contain breaking changes;
any breaking change is listed here under "Changed" or "Removed", and
deprecations are announced at least one minor release before removal (see
the versioning policy in the documentation).

## [Unreleased]

### Changed (breaking)

- **Links and flows, one vocabulary.** Link table columns are
  `from_node`, `to_node` and `link_id` (were `edge_from`, `edge_to`,
  `edge_id`); path columns are `link_path` and `link_index_path` (were
  `edge_path`, `edge_index_path`); demand, `unassigned` and `isolated`
  tables have `flow` (was `value`). No aliases: a table with the old names
  raises `ValueError` naming the new ones, and
  `Network(links, columns={"edge_from": "from_node", ...})` or
  `Demand(od, columns={"value": "flow"})` renames on the way in. The
  `core` sweep scenario keys are `cost_links` and `measure_links`. The
  example data and config files use the new names.
- **One name for what prices links:** `"msa"`, `relative_gap` and
  `link_costs` take `cost_model=` (a `LinkCostModel` or a cost function)
  instead of `cost_function=`, as `"congestion"` does; the config file's
  `cost_function` key is now `cost_model`. `beckmann_objective` keeps
  `cost_function`, as it needs the integral only cost functions have.
- **`disrupt` requires `base`** and no longer assigns a baseline itself:
  `demand=`, `method=` and the free `**options` are gone. Its rerouting
  arguments are explicit and shared with `sweep`: `reroute`,
  `on_cost_change`, `capacity_constrained`, `directed`, `skip_unaffected`,
  `path_attributes`.
- `reroute_changed=True/False` is now `on_cost_change="reroute"/"keep"` in
  `disrupt` and `sweep`.
- Rerouting defaults to how the baseline was assigned, read from the new
  `AssignmentResult.capacity` and `method_options` rather than guessed from
  provenance: capacity is a hard limit only if the baseline read it so (a
  `"sequential"` baseline assigned without `capacity_constrained` is now
  rerouted without limits), and links are one-way only if the baseline's
  were.
- `"congestion"` treats links as one-way by default, like the other
  methods; the Li et al. (2026) preset (no `cost_model`) keeps two-way.
- `Provenance.options` records plain, serialisable values (a cost model by
  its class name); the live options are in `AssignmentResult.method_options`.
- **One scenario result type:** `sweep(detail=True)` returns a
  `ScenarioResult` per scenario (also those not evaluated), and
  `ScenarioDetail` is gone. `ScenarioResult` always has `link_flow_changes`
  (also with `reroute="reassign"`); `link_flows` is now a property built
  when first read, and its constructor takes `link_flow_changes` in place of
  `link_flows`.
- **Typed reports:** `AssignmentResult.report` is a `LoadingReport`
  (`flow_below_tolerance`, `flow_at_max_rounds`, `stopped`) for
  `"sequential"` and `"congestion"`, an `MSAReport` (`stop`,
  `gap_history`, `paths_dropped`, `path_flow_moved`) for `"msa"`, and
  `None` for reloaded tables, instead of a dict. `AssignmentResult.gap_history`
  moved to `report.gap_history`. `MSAReport.stop` is new: why the run
  ended (`"converged"`, `"max_iterations"` or `"time_limit"`).
- `path_ids` is an argument of `assign`, for every method (it was a
  `"sequential"`, `"congestion"` and `"msa"` option, so it no longer
  appears in `method_options` or `Provenance.options`). Backends write
  link positions and `assign` converts once; a registered backend may
  write either form. `disrupt` and `sweep` reroute on link positions
  whatever the baseline used, and return paths in the baseline's form.
- **`assignment` and `disruption` are packages:** `assignment/` has one
  module per method (`sequential`, `congestion`, `msa`) and `results`;
  `disruption/` has `scenarios`, `results`, `disrupt`, `sweep`, `engine`
  and `reassign`. Public names import as before, from
  `transport_flow_model`, `transport_flow_model.assignment` and
  `transport_flow_model.disruption`. `transport_flow_model.reassign` is now
  `transport_flow_model.disruption.reassign`; private helpers moved with
  their code.

### Removed

- **The pre-v0 classes in `transport_flow_model.model`** (`Network`, `OD`,
  `ODFlows`, `NetworkFlows`, `compute_losses`, ...) and the top-level
  `compute_losses`. Use `Network`, `Demand`, `assign` and `disrupt`.
  geopandas is no longer a dependency. `io.TNTPInstance.network` is now a
  `Network` and `io.TNTPInstance.od` a pandas DataFrame of trips.
- **igraph is no longer a dependency:** `RadiationModel.impedance_matrix`
  computes its zone distances with the Rust core's skim (same distances).
- `core.disrupt`, `core.shortest_paths_from` and
  `core.PreparedDisruption.scenario`: use `disrupt`, `core.skim` and
  `core.PreparedDisruption.sweep`.

### Added

- `ScenarioResult.isolated_by_pair()`: `isolated` summed over reasons, as
  `AssignmentResult.unassigned_by_pair()`.
- `loss_baseline="pair" | "affected"` for `disrupt`, `sweep` and
  `sweep_iter`: measure each pair's loss (and measure changes) against its
  mean over all its baseline paths (default, as before) or over only the
  paths rerouted or repriced, which counts the full loss of trips moved off
  a pair's cheapest path.
- `path_runs(paths, links, key, first=, last=, sums=)`: each path split
  into runs of consecutive links sharing a key (a ride on one route), with
  attributes at each run's first and last link and sums over it. For
  pricing stage fares; vectorised (4 million path links in about 0.6 s).
  `first` and `last` take the literal first and last link's value;
  `skip_nulls=True` takes the first and last value present, for attributes
  only some links carry.
- `tie_seed` for every assignment method, `disrupt`, `sweep` and
  `sweep_iter` (and `core.allocate`): ties between equal-cost paths are
  broken by a random link order from that seed, to test how much flows on
  parallel links (parallel bus routes, say) depend on which path wins.
  Rerouting uses the baseline's seed unless given one.
- `sweep_iter(...)`: `sweep` one scenario at a time, yielding each
  summary row and `ScenarioResult` in input order. Scenarios run in
  parallel chunks (`chunk_size`), so a detailed run holds one chunk in
  memory rather than every scenario's tables.
- `sweep(..., detail="pairs")`: per-pair tables only (`losses`,
  `isolated`), without the path tables: much smaller and quicker than full
  detail. With `measures`, `losses` gains `<measure>_initial`,
  `<measure>_disrupted` and `<measure>_loss` per pair (also with full
  detail), computed in the Rust engine.
- `disrupt` and `sweep` take `path_ids="id" | "index"` to choose how
  rerouted and repriced paths name links, whatever the baseline used.
- `ScenarioResult.flow_array()`: the scenario's flow on every link, in
  network link order, without building the link table; `link_flow_changes`
  gains `link_index` (each link's position in the network link table).
- `ScenarioResult.repriced` gains `base_row`, the row of `base.paths` each
  kept path is (not set for a baseline assigned with `classes`).
- `AssignmentResult.unassigned_by_pair()`: `unassigned` summed over
  reasons, one row per pair.
- `AssignmentResult.capacity` (`"hard"`, `"soft"`, `"none"`, or `None` when
  unknown) and `AssignmentResult.method_options` (the options a method ran
  with, defaults resolved), also accepted by `AssignmentResult.from_tables`.
- `cost_models.build_cost_model(spec, network)` builds any cost model from
  a `{"name": ...}` spec: `"bpr"`, `"conical"`, `"speed_flow"`,
  `"li2026_gb"` and `"generalised"` (around a nested `time_function`), so a
  config file can set up `"congestion"`.

- `disrupt(..., reroute="reassign")` re-runs a `"congestion"` or `"msa"`
  baseline's own method and options for the trips that used a removed link,
  with the other trips' flow as background, so detours congest the links
  they take. Each `ScenarioResult` gains `spillover` (per OD pair that kept
  its paths: the change in its cost, summed as `spillover_loss`) and
  `summary()` a `spillover_loss` column. Pairs with no route left are
  isolated beforehand. Removals only; `reroute="fixed"` stays the default.
- `"msa"` takes background flow (`background=` or a `background_flow` link
  column), which enters its congested costs.

- `assign(..., "msa", include_paths=True)` returns path flows: the exact
  split of the averaged link flows over the paths its all-or-nothing passes
  used (each pass's paths summed, divided by the passes averaged), priced at
  the final congested costs. An `"msa"` result is therefore a `disrupt` and
  `sweep` baseline (issue m0-13). `path_ids="index"` and `min_path_share`
  (drop paths below that share of their pair's flow, moving it to the pair's
  other paths, reported in `report`) apply. Passes run without writing
  paths when `include_paths` is off.

- `"congestion"` takes `slices=[...]` to load demand in fixed fractions,
  each loaded in rounds before the next (incremental assignment), and the
  options and outputs of `"sequential"`: `max_rounds`, `residual_tolerance`,
  `min_residual_flow`, `threads`, `progress`, `path_ids`, `background=`,
  unassigned `reason`s and `rounds` (with a `slice` column).
  `saturation_share` and `saturation_flow` make nearly full links
  unattractive. `core.PreparedNetwork.set_flows` replaces a prepared
  network's existing link flows.

- Congested baselines for disruption. `"congestion"` and `"msa"` results
  carry `congested_cost` and `congested_time` in `link_flows`, the cost
  model at the final flows, and `"congestion"` prices its paths at those
  costs. `disrupt` and `sweep` reroute from such a baseline at its congested
  costs, held fixed, with scenario cost changes on top.

- Link cost models (`transport_flow_model.cost_models`): `LinkCostModel`,
  the interface congestion-responsive methods call (`cost(flows)`,
  `time(flows)`); `GeneralisedCost`, a value of time times a travel-time
  curve (`BPR`, `Conical`, `SpeedFlow`) on links that congest, plus cost per
  km and fixed charges, with fixed costs on links that do not congest and an
  explicit `period_hours` (it is also a `CostFunction`, so `"msa"` takes
  it); `Li2026GB`, the Li et al. (2026) Great Britain road costs; and
  `as_cost_model` for any `CostFunction`. `"congestion"` takes
  `cost_model=`, defaulting to `Li2026GB` for `vehicle_type` as before.
  `SpeedFlow.from_table(..., missing_curves="flat")` leaves links without a
  curve, for networks where only some links congest.

- Demand classes: `assign(..., classes=["purpose", ...])` routes each OD pair
  on its total over the named demand columns and returns `paths` and
  `unassigned` split by class, in proportion to each pair's demand in each
  class. `disrupt` and `sweep` split their rerouted, repriced, isolated and
  loss tables the same way for such a baseline (`AssignmentResult.classes`,
  or `AssignmentResult.from_tables(..., classes=...)` for a reloaded one).

- `Demand.prune(min_flow, redistribute=True)` drops OD pairs whose total
  demand is below `min_flow`, spreads their flow over the same origin's
  other pairs (keeping origin totals) and returns a `PruneReport` of the
  pairs dropped and the flow moved and lost.

- A `reason` for each row of unassigned demand (`AssignmentResult.unassigned`)
  and of isolated demand in disruption results: `no_path` (unreachable even
  ignoring capacity), `capacity` (every path has a full link), `tolerance`,
  `max_rounds` or `stopped`. A pair can have one row per reason, so "no bus
  route at all" is told apart from "buses full".

- Loads already on the network, for `"sequential"` assignment: a
  `background_flow` link column (a `flow` column, as before), or
  `assign(..., background=earlier_result)`, counts as capacity taken, and
  `link_flows` returns `background_flow`, `assigned_flow` and their sum
  `flow`. `disrupt` and `sweep` take the baseline's total flow as the
  network's flow, keeping background flow in place.

- `LinkPathIndex(paths, links)`: which rows of a path table use each link,
  built once, with `rows(link_ids)` and `rows_by_link(link_ids)` lookups that
  cost time in proportion to the rows returned.

- Paths as link positions: `assign(..., "sequential", path_ids="index")`
  writes `edge_index_path` (`list<int32>` of positions in network link
  order) instead of `edge_path` (link ids), about a quarter the size and
  quick to split into one row per link. `disrupt`, `sweep` and
  `core.prepare_disruption` accept either form as the baseline and return
  paths in the same form; `paths_to_ids` and `paths_to_index` convert
  between them, and `sum_link_attributes` takes either.

- `path_attributes=[...]` on `assign`, `disrupt` and `sweep(detail=True)`
  sums link columns (time, distance, ...) along each path into extra path
  table columns, including rerouted and repriced paths at the scenario's
  values. `sum_link_attributes(paths, links, attributes)` does the same for
  any path table.

- `sweep(network, scenarios, base, ...)` evaluates many disruption scenarios
  in parallel against one parsed baseline, returning a `SweepResult` with one
  summary row per scenario (`evaluated`, `affected_flow`, `rerouted_flow`,
  `isolated_flow`, `repriced_flow`, `rerouting_loss`), equal to
  `disrupt(...).summary()`. `measures=[...]` names link columns (time,
  distance, ...) to report a loss in too, and scenarios can change them with
  `LinkDelta(link, "<measure>", ...)`. `detail=True` adds each scenario's
  tables and its link flow changes (`ScenarioDetail`). Underneath,
  `core.PreparedDisruption.sweep`.

- Capacity-constrained allocation options, in `core.allocate`,
  `PreparedNetwork.allocate` and `assign(..., "sequential")`: `max_rounds`,
  `residual_tolerance` (relative) and `min_residual_flow` (absolute) bound
  the loading rounds, `threads` sets the threads for the shortest-path
  searches (default one per core), and `progress` is called with each
  round's statistics. Ctrl-C, or an exception raised by `progress`, stops
  the run after the current round. `core.allocate` returns a `report` dict;
  `AssignmentResult` gains `rounds` (one row per round) and `report` (the
  flow left unassigned by the tolerances or by `max_rounds`). Without a
  `progress` callback, `"sequential"` logs each round at INFO level.

- Radiation model: `alpha`, the scale parameter of the extended radiation
  model (Yang et al. 2014), in `radiation_probabilities`, `radiation_flows`
  and as `alphas` in `calibrate_radiation`. `None` keeps the original model.
- Disruption scenarios with link cost changes: `LinkDelta(link_id, "cost",
  value=...)` and `LinkDelta(link_id, "cost", scale=...)` (finite,
  non-negative) are now supported alongside removals, with
  `Scenario.from_changes(id, remove=..., cost=..., cost_scale=..., **metadata)`
  and `Scenario.changed_links`. Flows on removed links are rerouted at the
  changed costs. Flows on links whose cost changed keep their path by
  default and are reported in the new `ScenarioResult.repriced` table and in
  `losses` (initial cost is always the baseline path cost);
  `disrupt(..., reroute_changed=True)` reroutes them instead.
  `DisruptionResults.summary()` gains a `repriced_flow` column, and
  `skip_unaffected` also considers changed links. `ScenarioResult.link_flows`
  carries the scenario's link costs. `transport_flow_model.core.disrupt`
  accepts `reroute_edges` (flows released and reallocated while the edges
  stay available), as does `PreparedDisruption.scenario`, which also takes
  per-scenario link `costs` so cost-change scenarios share one parsed path
  set.

- Radiation model: `include_self` lets a zone be its own destination, at the
  intrazonal impedance on the diagonal. `calibrate_radiation` grid-searches the
  impedance, origin mass, `max_impedance` and `include_self` by fit to
  aggregate observed flows.
- OD constraints and validation (`transport_flow_model.constraints`):
  `aggregate_od` (zone OD to group totals), `scale_to_aggregate` (match
  group-to-group targets with `"block"` scaling or `"ipf"` that also keeps zone
  production), `common_part_of_commuters` and `od_fit` (fit metrics and a
  comparison table).
- Radiation model: separate origin and destination masses
  (`RadiationModel.generate(..., destination_relevance_column=...)`), a
  `normalisation` option (`"finite"`, `"row"` or `"none"`),
  `RadiationModel.flows` for Demand-ready OD flows with `min_flow` pruning,
  `RadiationModel.impedance_matrix` (igraph Dijkstra, optionally directed),
  and the vectorised matrix functions `radiation_probabilities` and
  `radiation_flows`.

### Changed

- The assignment benchmark gives each repeat of a built-in method its own
  `tie_seed`, so its median relative gap is over tie orders rather than
  one order's luck. `"congestion"` is benchmarked with BPR costs in ten
  demand slices.
- `LinkPathIndex.rows` and `rows_by_link` look link ids up in an index
  built once, rather than hashing every link id on each call: about 100
  times faster on a 200,000-link network (0.16 ms against 20 ms a call).
- **Ties between equal-cost paths no longer depend on the order of the
  search:** at each node the way in over the lower link position wins
  (before, whichever the search found first). Flows can move between
  parallel equal-cost links. Equilibrium methods take a different route to
  the same equilibrium: `"msa"` on SiouxFalls now reaches a gap of 1e-3 in
  987 passes (was 743; across tie seeds, 782 to 950), at the same
  objective. The documented SiouxFalls figures are updated.
- **Rust core:** arrow 60. Tables cross into Rust through arrow's own
  pyarrow bridge rather than hand-written capsule code (no `unsafe` left in
  the Arrow layer), and come back as `pyarrow.RecordBatchReader`s. Numeric
  and id columns are cast once per batch with arrow's cast kernel, and path
  columns read once per batch rather than per row (string networks
  prepare about 20% faster). The Rust benchmarks build again.
- Fixed-cost `disrupt` runs on the same Rust engine as `sweep`, so the two
  share one implementation of rerouting, repricing and losses. Rows of the
  `losses` table come in OD-pair order.
- `"congestion"` runs each round in the Rust allocator (parallel, without
  the GIL) instead of Python loops: 2.3x faster on the Northern Ireland
  example with identical link flows. With a `cost_model` it loads until all
  demand fits or nothing more does (bounded by `max_rounds`); without one it
  is the Li et al. (2026) model as before (5 rounds, the 1% / one-vehicle
  saturation penalty). Paths have one row per OD pair and path, priced at
  the final congested costs, and skims come from them. `max_iterations`
  stays as that model's name for `max_rounds`; `iterations` counts rounds
  that ran.
- `disrupt` and `sweep` default `capacity_constrained` to how the baseline
  read capacity: the baseline's own `capacity_constrained` option when it was
  assigned with one, never a hard limit for `"msa"`, and otherwise a hard
  limit as before. A baseline assigned with `capacity_constrained=False` is
  now rerouted without hard limits unless asked.
- **Result tables are always `float64`.** Path, rerouted, repriced and loss
  tables, unassigned and isolated demand, skims and link flows carry `flow`,
  `cost` and `value` as `float64` whatever the values. They used to be cast
  to `int64` when every value happened to be a whole number, so a column's
  type depended on the data (the same problem m0-04 fixed for iterative link
  flows). `link_flows_table` loses its `coerce` argument, and
  `coerce_integral` is replaced by `as_float64`. Only the deprecated
  `transport_flow_model.model` classes keep the old casting; the example
  scripts keep writing whole numbers without a decimal point.
- Allocation runs its shortest-path searches in parallel and without the
  GIL. Results do not depend on the number of threads.
- Faster capacity-constrained allocation. A pending pair keeps last round's
  path unless one of its links has filled (filling a link cannot make
  another path cheaper), so each round searches only from origins with a
  pair to reroute. Each search stops once its destinations are settled and
  reuses its working memory. Results are unchanged except where equal-cost
  paths tie. Round statistics gain `pairs_routed`. `core.skim` also stops
  early and runs in parallel.
- `core.allocate(..., include_paths=False)`, used by `assign` when
  `include_paths` is false, returns `od_flows` with empty `edge_path` lists,
  avoiding the cost of writing them.
- Capacity-constrained allocation returns one path row per OD pair and path:
  a pair loaded on the same path in several rounds is one row, not one per
  round.
- **Disruption losses are flow-weighted totals.** Per OD pair, `initial_cost`
  is the pair's mean baseline cost per trip, weighted by flow over all its
  baseline paths; `disrupted_cost` is the flow-weighted mean cost per trip of
  its rerouted and repriced paths; and `rerouting_loss` is
  `flow * (disrupted_cost - initial_cost)`, the extra cost summed over those
  trips. Previously the costs were summed over a pair's path rows (so a pair
  split over two paths counted two path costs) and `rerouting_loss` was a
  per-trip difference, unweighted by flow. `summary()["rerouting_loss"]` is
  now the total extra cost of a scenario; divide by `rerouted_flow` (plus
  `repriced_flow`) for a mean per trip.
- String link ids in `edge_path` are written as `large_string` when a
  `string` column would pass 2 GiB, instead of overflowing; more than
  `2**31 - 1` link ids in all paths is a `ValueError`.

- Radiation model: `radiation_probabilities(..., include_self=True,
  normalisation="finite")` now raises `ValueError`, because the finite-size
  correction assumes a zone is not its own destination. Use `"row"` (the
  `radiation_flows` default) or `"none"`.
- Release workflow: builds abi3 wheels with maturin for manylinux and
  musllinux (x86_64, aarch64), macOS (x86_64, arm64) and Windows (x64), plus
  an sdist, and publishes them with PyPI trusted publishing when a GitHub
  release is published. The previous workflow built a single
  `linux_x86_64` wheel that PyPI rejects. The sdist now contains only the
  files needed to build. Release steps are in `DEVELOPMENT.md`.
- Disruption: a scenario with deltas on attributes other than `cost` still
  raises `NotImplementedError`, now before any scenario is evaluated.

- Packaging: the build backend is now maturin, so wheels and source installs
  (including `pip install git+...`) contain the Python package and the compiled
  `_core` extension. Previously the hatchling build shipped only `_version.py`.
  The version now comes from `Cargo.toml` (`0.2.0-rc.2`), and
  `transport_flow_model.__version__` reads the installed package metadata.
- Radiation model: intervening opportunities `s_ij` are now the zones at
  least as close to the origin as the destination (Simini et al. 2012).
  Previously they were all zones within `distance_threshold`. This changes the
  probabilities that `RadiationModel.generate` returns.
- Radiation model: the per-pair Python loop is replaced by vectorised
  computation (about 1 s for 2,500 zones, excluding shortest paths).
  The private helpers `_shortest_paths_from`, `_count_intervening_opportunities`
  and `_calculate_probability` are removed.

- Drafting v0 public API (`transport_flow_model` top level):
  - `Network`: immutable network topology and link attributes backed by a
    pyarrow table, with node factorization and CSR adjacency arrays, and
    builders from (geo)pandas dataframes, pyarrow tables and TNTP instances.
  - `Demand`: origin-destination demand in COO form (`origin_id`,
    `destination_id`, `value`) with a TNTP builder that tracks zone-to-node
    mapping for split centroids.
  - `assign(network, demand, method=..., **options) -> AssignmentResult`
    with a registry of assignment backends. `"sequential"` (the existing
    capacity-constrained heuristic) and `"msa"` (user equilibrium) are
    implemented; `"fw"`, `"bfw"` and `"staq"` are registered and raise
    `NotImplementedError`
  - `AssignmentResult` with pyarrow tables (`link_flows`, `skims`,
    `unassigned`, optional `paths`), `gap_history`, and `Provenance`
    metadata (method, options, iterations, relative gap, wall time, seed,
    package and core versions).
  - `Scenario` / `LinkDelta`: disruption scenarios as sparse sets of link
    attribute deltas with metadata. Starts with link removal;
    other deltas raise `NotImplementedError`
  - `disrupt(network, scenarios, demand=..., base=...) -> DisruptionResults`
    with per-scenario rerouted/isolated/link-flow/loss tables and a
    `summary()` aggregate; unaffected scenarios are skipped by default and
    reported.
  - `RunConfig`: pydantic schema for JSON run configs mapping 1:1 onto the
    API (`load_network()`, `load_demand()`, `load_scenarios()`).

- `pydantic >= 2` is now a dependency.
- CHANGELOG (this file), semantic versioning and deprecation policy
  (documented in the Sphinx docs under "Versioning and deprecation").
- Sphinx API reference for the public API, including `relative_gap` and
  `link_costs`.
- User guide "Equilibrium Assignment": all-or-nothing versus user
  equilibrium, `assign(..., "msa")`, reading `relative_gap` and
  `gap_history`, what `ConvergenceWarning` means, Boyce et al.'s 1e-4
  threshold, and choosing between `BPR`, `Conical` and `SpeedFlow` —
  including why a run must be scored with the curve it was assigned with
  (the same converged siouxfalls flows read 9.963e-04 against BPR and
  6.262e-02 against a conical curve).
- User guide "Config-Driven Runs": the JSON schema, its blocks, method
  options, naming a cost function, and the two scripts. The config schema is
  versioned public interface and previously had no user-facing guide.
- The docs landing page now describes the package and how to install it
  instead of opening on a bare table of contents.
- `scripts/profile_gap_cost.py` (`pixi run profile-gap-cost`): measures what
  evaluating the relative gap costs relative to an all-or-nothing pass.
  Recorded in the `convergence` module docstring, along with why it once
  cost three times as much.
- `assign(..., "msa")`: the method of successive averages, the first
  user-equilibrium method. It averages repeated all-or-nothing loads at
  congested costs with step `1/k`, and takes `max_iterations`,
  `target_gap`, `time_limit_s`, `cost_function`, `distance_cost` and
  `directed`. On SiouxFalls it reaches a relative gap of 1e-3 in 743
  passes (0.5s), with a Beckmann objective 0.17% above the published
  optimum, falling like 1/k as the theory says. Each gap costs nothing:
  the all-or-nothing load an iteration performs anyway puts every OD pair
  on its min-cost path, so it *is* the shortest-path term of the gap.
  `paths` is always `None` — an equilibrium has no single path per OD
  pair, so `include_paths=True` raises and an MSA result cannot yet be a
  disruption baseline (issue m0-13). `max_iterations` defaults to 50,
  which is a screening budget, not a converged one: on SiouxFalls it stops
  around a gap of 1.5e-2, two orders above the default `target_gap`. A run
  that stops short of its target now warns with `ConvergenceWarning`,
  naming the passes performed, the gap reached and which budget ran out,
  instead of returning an unconverged answer silently. The gap MSA reports
  is always a measurement of the flows it hands back — all three exits stop
  before averaging again, where budget exhaustion used to average once more
  and report the previous iterate's gap.
- `ConvergenceWarning`, exported from the top level: an iterative method
  stopped before reaching its target gap. A `UserWarning`, because the
  partly converged result is still usable; silence it with
  `warnings.simplefilter` where that is the intent.
- `costs` module with the `CostFunction` protocol — `travel_time(x)`,
  `integral(x)` and `derivative(x)`, each vectorised over links in network
  link order — and `BPR`, a frozen dataclass implementing it from per-link
  `free_flow`, `capacity`, `alpha`, `beta` and an optional additive
  `distance_cost * length` term. `BPR` and `beckmann_objective(network,
  flows)` (the objective user equilibrium minimizes, validated against
  `datasets.BEST_KNOWN` for siouxfalls, anaheim and chicago-sketch) are
  exported from the top level. `link_costs` now delegates to
  `BPR.from_network(...).travel_time(...)`; its results are unchanged.
  Mirrored Rust implementations with golden tests remain open in ws2-01;
  measured at 0.064–2.1% of an MSA pass, the cost function is not a hot
  loop.
- `Conical`, the Spiess (1990) conical volume-delay function, satisfying
  `CostFunction`. Unlike BPR's power curve it stays finite and increasing
  at every flow, which suits Newton-style bush methods. Its curvature
  parameter `alpha` must exceed 1 and is **not** read from a link
  attribute: every TNTP network already has an `alpha` attribute holding
  BPR's 0.15, which is not a conical alpha. Pass it to `from_network`
  instead; the default of 4.0 is a curve shape, not a calibration. The
  closed-form integral and derivative are checked against quadrature and a
  finite difference in `tests/test_costs.py`.
- `SpeedFlow`, a piecewise-linear speed-against-flow-per-lane cost
  function — the shape a DfT TAG speed-flow table takes — with
  `SpeedFlow.from_table(curves, network)` to assign one curve per link from
  a tidy `curve_id, flow_per_lane, speed` table. Speed is clamped below at
  a positive `min_speed` so travel time and its integral stay finite;
  outside the breakpoints the nearest segment's line is extrapolated.
  **Units are the caller's responsibility and are not checked** — flow per
  lane, speed and length must agree, or the result is silently wrong. The
  test fixture is synthetic and clearly labelled; no TAG data ships yet.
  `Conical` and `SpeedFlow` are exported from the top level alongside `BPR`.
- `COST_FUNCTIONS` and `build_cost_function(name, network, **params)` in
  `costs`, mirroring `assignment.METHODS`, so a curve can be named from a
  config as a method can. `link_costs` and `relative_gap` take a
  `cost_function=`, defaulting to BPR exactly as before, so a run can be
  scored with the curve it was assigned with rather than silently against
  BPR. `beckmann_objective` already took one.
- `AssignmentConfig` takes `cost_function` (a `name` plus its parameters)
  and a free-form `method_options`, and `options(network=None)` is now
  method-aware.
- `core.skim(network, od_pairs) -> pa.Table`: least-cost travel time per OD
  pair, one shortest-path tree per distinct origin over a network parsed
  once, with a null cost where the destination is unreachable.
- `core.prepare_disruption(links, paths) -> PreparedDisruption`: a network
  and a baseline path set parsed once, with a `scenario(failed_edges)`
  method. The path table is usually far larger than the link table and
  nothing in it depends on which links fail, so a scenario run should not
  re-read it every time.
- `core.prepare(links) -> PreparedNetwork`: a network parsed once, with
  `allocate` and `skim` methods that reuse it. Every `core` call
  otherwise re-parses its link table, interns ids and rebuilds the graph
  before doing any work, which callers looping over origins or scenarios
  pay every iteration. The module-level functions are unchanged and are
  now implemented as `prepare(...)` plus one call. ADR-0002 is amended to
  record when a handle is permitted.
- `PreparedNetwork.set_costs(costs)`: replace every link's cost in place, in
  network link order, from a numpy array, a pyarrow array or any sequence.
  An iterative method changes every link's cost every iteration, and the
  only alternative was re-parsing a whole link table with `core.prepare` —
  the per-iteration re-parse the handle exists to remove. The graph is
  rebuilt from the edge list on every call and nothing derived from costs
  is cached, so this is the one permitted mutation of a prepared network;
  it rejects a wrong-length input and any value that is not finite.
- Criterion benchmarks for the Arrow reader path (`read_network_batches`,
  `prepare_network_batches`), so `pixi run extension-bench` catches a
  regression in how fast a network is parsed.
- `CONTRIBUTING.md`: development environment, the canonical Pixi task table
  (moved out of `README.md`, and now including `pixi run bench`) and pull
  request expectations.
- `ARCHITECTURE.md`: module map, run data flow, the Python/Rust boundary,
  extension points and the table schemas in one place.
- Architecture decision records under `docs/adr/`, with a template and an
  index: ADR-0001 records the assignment backend contract (what `assign()`
  passes a backend, what dict it must return, and that reserved method
  names are filled in rather than renamed); ADR-0002 records that
  `pyarrow.Table` is the internal interchange and that
  `transport_flow_model.core` is the only module importing the `_core`
  extension.

- **The documentation is restructured along Diátaxis lines**, into
  `tutorials/`, `how-to/`, `reference/` and `explanation/`. Every page has
  moved, so **published URLs under the old paths break** — the docs site has
  no version selector and no redirects. Previously everything lived in
  `guides/` and was, in Diátaxis terms, explanation-with-examples regardless
  of what the page was named.
  - New `tutorials/getting-started`: assign SiouxFalls, measure how far the
    result is from equilibrium, converge it, then remove the busiest link
    and read the loss. All on vendored data, every step executed.
  - How-to pages are named for the goal (`converge-an-assignment`,
    `evaluate-disruptions`, `estimate-od-demand`, `run-from-a-config`)
    rather than the feature.
  - `od-estimation` is split into `how-to/estimate-od-demand` and
    `explanation/radiation-model`. Its twelve skipped doctests are now
    executed — which surfaced that its "Integrating with Flow Allocation"
    example could never have run: the radiation model emits zone ids and
    assignment needs node ids, so the example failed with a dtype error. The
    how-to now maps between them.
  - `equilibrium` and `configuration` are each split across their two modes.
  - No `# doctest: +SKIP` remains anywhere in the docs; doctests rise from
    181 to 192.
- The user guides teach the v0 public API. `data-models`,
  `least-cost-allocation`, `multiple-flows-and-capacity`, `disruptions` and
  `losses` were written against `transport_flow_model.model`, which the API
  reference labels deprecated and the versioning policy formally deprecates
  — so the guides contradicted the reference, and a reader following them in
  order learned the deprecated API end to end. They now use `Network`,
  `Demand`, `assign`, `disrupt` and `Scenario`; every example reproduces the
  same numbers as before. Doctests rise from 120 to 181, all executed.
- `AssignmentConfig.options()` reads the registered backend's own signature
  instead of always emitting `capacity_constrained` and `directed`, and
  takes an optional `network` (needed only to build a `cost_function`). A
  config naming `"msa"` previously raised `TypeError: _assign_msa() got an
  unexpected keyword argument 'capacity_constrained'`, so config-driven MSA
  could not run at all. An option the config *sets* that the method cannot
  accept now raises rather than being dropped; one left at its default is
  dropped silently. ADR-0001 records that this makes a backend's declared
  keyword parameters load-bearing.
- The Rust Arrow readers resolve and downcast each numeric column once per
  record batch instead of looking it up by name for every row. Parsing a
  network is roughly 1.6-1.8x faster, so a `core.shortest_paths_from` call
  on chicago-sketch drops from 668us to 370us.
- `README.md` now describes what the package does since the v0 API landed,
  rather than the earlier sequential capacity-constrained allocator, and
  notes that an editable install still needs the Rust extension built.
- The development docs page no longer duplicates the environment, task and
  lint instructions now in `CONTRIBUTING.md`, and its description of the
  Rust boundary is corrected: the wrappers are `core.allocate` and
  `core.disrupt` (not `allocate_arrow`/`disrupt_arrow`), and data crosses
  through the Arrow C stream interface rather than Arrow IPC.
- `disrupt` prepares the network and baseline paths once for the whole
  scenario run, and indexes those paths by link so a scenario reaches only
  the flows it affects. On chicago-sketch a scenario drops from 72ms to
  0.23ms, so 10 000 scenarios go from about 12 minutes to under a minute.
  A scenario that removes a link carrying no flow used to cost as much as
  one that reroutes real traffic.
- `relative_gap` and `RadiationModel.generate` ask for all their
  shortest-path costs in one `core.skim` call instead of looping over
  origins. Evaluating the relative gap on chicago-sketch drops from 0.47s
  to 0.046s, from three times an all-or-nothing pass to 0.4 times one, so
  an iterative method can afford to check convergence every iteration.
- `assignment.link_flows_table` takes a `coerce` keyword (default `True`,
  the previous behaviour). Iterative assignment methods should pass
  `coerce=False` so link flows stay `float64`: the integral flows of an
  all-or-nothing first iteration were cast to `int64` while later averaged
  iterations stayed `float64`, making the output dtype depend on the
  iteration count and on the input data.

### Fixed

- Capacity-constrained allocation no longer stalls on a link with a sliver
  of capacity left. Pairs whose share of such a link was below the loading
  threshold were not loaded, so the link never filled and the same pairs
  were routed through it round after round, while the flow loaded per round
  shrank. When no flow at all was loaded, all pending demand was reported
  unassigned even where another path was free.
