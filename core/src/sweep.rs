//! Many disruption scenarios against one baseline, in parallel.
//!
//! A criticality analysis fails each asset in turn: thousands of scenarios,
//! each small. [`sweep`] evaluates them against one parsed baseline path set,
//! several at a time, and by default returns one summary per scenario rather
//! than full tables.
//!
//! Float totals start from `0.0` with `fold`: `Iterator::sum` over no
//! values gives `-0.0`, which would show in the summaries.

use std::collections::{HashMap, HashSet};

use rayon::prelude::*;

use crate::arrow_ffi::PreparedOdPaths;
use crate::core::{self, Demand, Edge, Loss, OdFlow, UnassignedReason, CAPACITY_EPSILON};

/// One scenario: links removed, and links whose cost or other measures
/// change. Link indices are positions in the network's link list.
#[derive(Clone, Debug, Default)]
pub struct SweepScenario {
    pub failed_edges: Vec<usize>,
    pub cost_changes: Vec<(usize, f64)>,
    /// One list of `(link, new value)` per measure, in the order of the
    /// measures passed to [`sweep`].
    pub measure_changes: Vec<Vec<(usize, f64)>>,
}

#[derive(Clone, Debug)]
pub struct SweepSettings {
    pub capacity_constrained: bool,
    pub directed: bool,
    /// Reroute flows on links whose cost or measures changed, rather than
    /// keeping their paths at the new prices.
    pub reroute_changed: bool,
    /// Skip scenarios whose removed and changed links carry no baseline flow.
    pub skip_unaffected: bool,
    /// Also return each scenario's per-pair losses and isolated demand.
    pub detail: bool,
    /// With `detail`, also return the rerouted and repriced paths and the
    /// link flow changes.
    pub detail_paths: bool,
    /// Threads; `None` uses one per core.
    pub threads: Option<usize>,
    /// Break ties between equal-cost paths by a random link order from this
    /// seed (see [`core::AllocationOptions::tie_seed`]).
    pub tie_seed: Option<u64>,
    /// Measure each pair's loss against the mean over only its rerouted and
    /// repriced baseline paths, rather than over all its baseline paths.
    pub affected_baseline: bool,
}

/// Totals for one scenario.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ScenarioSummary {
    /// False for a scenario skipped because it touches no baseline flow.
    pub evaluated: bool,
    /// Baseline flow on paths that use a removed or changed link.
    pub affected_flow: f64,
    pub rerouted_flow: f64,
    pub isolated_flow: f64,
    /// Flow kept on its path, at the path's changed cost.
    pub repriced_flow: f64,
    /// Extra cost over the rerouted and repriced trips (see
    /// [`crate::core::disrupt`] for how losses are defined).
    pub rerouting_loss: f64,
    /// The same loss in each measure.
    pub measure_losses: Vec<f64>,
}

/// The tables behind a [`ScenarioSummary`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ScenarioDetail {
    pub rerouted: Vec<OdFlow>,
    pub isolated: Vec<Demand>,
    /// Why each row of `isolated` could not be rerouted.
    pub isolated_reasons: Vec<UnassignedReason>,
    pub losses: Vec<Loss>,
    /// Baseline paths kept at their changed cost.
    pub repriced: Vec<OdFlow>,
    /// The baseline path row each `repriced` row came from.
    pub repriced_rows: Vec<usize>,
    /// `(link, flow change)` for every link whose flow changed.
    pub link_flow_changes: Vec<(usize, f64)>,
    /// Per measure, each `losses` row's `(initial, disrupted)` mean per
    /// trip: over the pair's baseline paths, and over its rerouted and
    /// repriced paths.
    pub measure_means: Vec<Vec<(f64, f64)>>,
}

/// Evaluate `scenarios` against the baseline `paths` on `edges`, in
/// parallel. `measures` are extra per-link values (time, distance, ...) in
/// link order; each gets a loss computed as the cost loss is. Results are in
/// scenario order and do not depend on the number of threads.
pub fn sweep(
    edges: &[Edge],
    paths: &PreparedOdPaths,
    scenarios: &[SweepScenario],
    measures: &[Vec<f64>],
    settings: &SweepSettings,
) -> Vec<(ScenarioSummary, Option<ScenarioDetail>)> {
    core::with_threads(settings.threads, || {
        // Baseline measure per path, and each pair's flow-weighted mean.
        let path_measures = measures
            .iter()
            .map(|measure| {
                paths
                    .flows()
                    .iter()
                    .map(|flow| path_sum(&flow.link_path, measure, &HashMap::new()))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let pair_measure_means = path_measures
            .iter()
            .map(|values| weighted_means(paths.flows(), values))
            .collect::<Vec<_>>();
        let has_existing_loads = edges.iter().any(|edge| edge.flow.abs() > CAPACITY_EPSILON);

        scenarios
            .par_iter()
            .map(|scenario| {
                evaluate(
                    edges,
                    paths,
                    scenario,
                    measures,
                    &path_measures,
                    &pair_measure_means,
                    has_existing_loads,
                    settings,
                )
            })
            .collect()
    })
}

#[allow(clippy::too_many_arguments)]
fn evaluate(
    edges: &[Edge],
    paths: &PreparedOdPaths,
    scenario: &SweepScenario,
    measures: &[Vec<f64>],
    path_measures: &[Vec<f64>],
    pair_measure_means: &[HashMap<(usize, usize), f64>],
    has_existing_loads: bool,
    settings: &SweepSettings,
) -> (ScenarioSummary, Option<ScenarioDetail>) {
    let not_evaluated = || {
        (
            ScenarioSummary {
                measure_losses: vec![0.0; measures.len()],
                ..ScenarioSummary::default()
            },
            settings.detail.then(ScenarioDetail::default),
        )
    };
    let n_links = edges.len();
    let failed = scenario
        .failed_edges
        .iter()
        .copied()
        .filter(|edge| *edge < n_links)
        .collect::<HashSet<_>>();
    let cost_changes = scenario
        .cost_changes
        .iter()
        .copied()
        .filter(|(edge, _)| *edge < n_links)
        .collect::<HashMap<_, _>>();
    let measure_changes = (0..measures.len())
        .map(|index| {
            scenario
                .measure_changes
                .get(index)
                .map(|changes| {
                    changes
                        .iter()
                        .copied()
                        .filter(|(edge, _)| *edge < n_links)
                        .collect::<HashMap<_, _>>()
                })
                .unwrap_or_default()
        })
        .collect::<Vec<_>>();
    let mut changed = cost_changes.keys().copied().collect::<HashSet<_>>();
    for changes in &measure_changes {
        changed.extend(changes.keys().copied());
    }

    let baseline_flow_on =
        |edge: usize| paths.current_edge_flows().get(edge).copied().unwrap_or(0.0);
    if settings.skip_unaffected
        && !failed
            .iter()
            .chain(&changed)
            .any(|edge| baseline_flow_on(*edge) > 0.0)
    {
        return not_evaluated();
    }

    let mut released = failed.iter().copied().collect::<Vec<_>>();
    if settings.reroute_changed {
        released.extend(
            changed
                .iter()
                .copied()
                .filter(|edge| !failed.contains(edge)),
        );
    }
    released.sort_unstable();
    let inputs = paths.for_failed_edges(&released);

    let scenario_edges;
    let edges_now = if cost_changes.is_empty() {
        edges
    } else {
        scenario_edges = edges
            .iter()
            .enumerate()
            .map(|(index, edge)| Edge {
                cost: cost_changes.get(&index).copied().unwrap_or(edge.cost),
                ..edge.clone()
            })
            .collect::<Vec<_>>();
        &scenario_edges
    };
    let mut failed_sorted = failed.iter().copied().collect::<Vec<_>>();
    failed_sorted.sort_unstable();
    let output = core::disrupt_with_preprocessed(
        edges_now,
        &inputs.affected_flows,
        paths.current_edge_flows(),
        &inputs.initial_costs_by_od,
        &failed_sorted,
        settings.capacity_constrained,
        settings.directed,
        settings.tie_seed,
    );

    // Baseline paths through a changed link but no removed one keep their
    // path at its new cost (and new measures).
    let mut repriced = Vec::new();
    let mut repriced_rows = Vec::new();
    if !settings.reroute_changed && !changed.is_empty() {
        let mut rows = changed
            .iter()
            .filter_map(|edge| paths.rows_for_edge(*edge))
            .flatten()
            .copied()
            .collect::<Vec<_>>();
        rows.sort_unstable();
        rows.dedup();
        for row in rows {
            let flow = &paths.flows()[row as usize];
            if flow.link_path.iter().any(|edge| failed.contains(edge)) {
                continue;
            }
            let cost_change = flow
                .link_path
                .iter()
                .filter_map(|edge| cost_changes.get(edge).map(|cost| cost - edges[*edge].cost))
                .fold(0.0, |total, value| total + value);
            repriced.push(OdFlow {
                cost: flow.cost + cost_change,
                ..flow.clone()
            });
            repriced_rows.push(row as usize);
        }
    }

    // Losses over rerouted and repriced trips together, each pair against
    // its mean baseline cost: over all its paths, or with
    // `affected_baseline` over only those rerouted or repriced.
    let mut new_rows = output.rerouted_flows.clone();
    new_rows.extend(repriced.iter().cloned());
    let baseline_rows = settings.affected_baseline.then(|| {
        let mut rows = inputs.affected_rows.clone();
        rows.extend(&repriced_rows);
        rows
    });
    let initial_costs = match &baseline_rows {
        Some(rows) => {
            let means = mean_by_pair(paths, rows, |row| paths.flows()[row].cost);
            let mut costs = means
                .into_iter()
                .map(|((origin, destination), cost)| (origin, destination, cost))
                .collect::<Vec<_>>();
            costs.sort_by_key(|(origin, destination, _)| (*origin, *destination));
            costs
        }
        None => core::initial_costs_for(&new_rows, paths.mean_cost_by_od()),
    };
    let losses = core::losses_from_initial_costs(&initial_costs, &new_rows);

    // Per measure, each loss row's mean per trip before and after: the
    // pair's flow-weighted mean over its baseline paths, and over its
    // rerouted and repriced paths. A measure's loss sums flow * (after -
    // before) over the rows.
    let measure_means = measures
        .iter()
        .enumerate()
        .map(|(index, measure)| {
            let changes = &measure_changes[index];
            let affected_means = baseline_rows
                .as_ref()
                .map(|rows| mean_by_pair(paths, rows, |row| path_measures[index][row]));
            let before_means = affected_means
                .as_ref()
                .unwrap_or(&pair_measure_means[index]);
            let mut new_by_pair: HashMap<(usize, usize), f64> = HashMap::new();
            for flow in &output.rerouted_flows {
                *new_by_pair
                    .entry((flow.origin, flow.destination))
                    .or_insert(0.0) += flow.flow * path_sum(&flow.link_path, measure, changes);
            }
            for (flow, row) in repriced.iter().zip(&repriced_rows) {
                let change = flow
                    .link_path
                    .iter()
                    .filter_map(|edge| changes.get(edge).map(|value| value - measure[*edge]))
                    .fold(0.0, |total, value| total + value);
                *new_by_pair
                    .entry((flow.origin, flow.destination))
                    .or_insert(0.0) += flow.flow * (path_measures[index][*row] + change);
            }
            losses
                .iter()
                .map(|loss| {
                    let pair = (loss.origin, loss.destination);
                    let before = before_means.get(&pair).copied().unwrap_or(0.0);
                    let new_total = new_by_pair.get(&pair).copied().unwrap_or(0.0);
                    let after = if loss.flow > 0.0 {
                        new_total / loss.flow
                    } else {
                        before
                    };
                    (before, after)
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let measure_losses = measure_means
        .iter()
        .map(|means| {
            losses
                .iter()
                .zip(means)
                .map(|(loss, (before, after))| loss.flow * (after - before))
                .fold(0.0, |total, value| total + value)
        })
        .collect::<Vec<_>>();

    let total = |flows: &[OdFlow]| {
        flows
            .iter()
            .map(|flow| flow.flow)
            .fold(0.0, |total, value| total + value)
    };
    let summary = ScenarioSummary {
        evaluated: true,
        affected_flow: total(&inputs.affected_flows) + total(&repriced),
        rerouted_flow: total(&output.rerouted_flows),
        isolated_flow: output
            .isolated_od
            .iter()
            .fold(0.0, |total, demand| total + demand.flow),
        repriced_flow: total(&repriced),
        rerouting_loss: losses
            .iter()
            .fold(0.0, |total, loss| total + loss.rerouting_loss),
        measure_losses,
    };

    let detail = settings.detail.then(|| {
        if !settings.detail_paths {
            // Per-pair tables only: drop the paths here rather than carry
            // them across to Python.
            return ScenarioDetail {
                isolated: output.isolated_od,
                isolated_reasons: output.isolated_reasons,
                losses,
                measure_means,
                ..Default::default()
            };
        }
        let link_flow_changes = output
            .network_flows
            .iter()
            .enumerate()
            .filter_map(|(index, flow)| {
                let before = if has_existing_loads {
                    edges[index].flow
                } else {
                    baseline_flow_on(index)
                };
                let change = flow.flow - before;
                (change.abs() > CAPACITY_EPSILON).then_some((index, change))
            })
            .collect();
        ScenarioDetail {
            rerouted: output.rerouted_flows,
            isolated: output.isolated_od,
            isolated_reasons: output.isolated_reasons,
            losses,
            repriced,
            repriced_rows,
            link_flow_changes,
            measure_means,
        }
    });
    (summary, detail)
}

/// Each OD pair's flow-weighted mean of `value` over the baseline path
/// `rows`.
fn mean_by_pair(
    paths: &PreparedOdPaths,
    rows: &[usize],
    value: impl Fn(usize) -> f64,
) -> HashMap<(usize, usize), f64> {
    let mut sums: HashMap<(usize, usize), (f64, f64)> = HashMap::new();
    for row in rows {
        let flow = &paths.flows()[*row];
        let entry = sums
            .entry((flow.origin, flow.destination))
            .or_insert((0.0, 0.0));
        entry.0 += flow.flow * value(*row);
        entry.1 += flow.flow;
    }
    sums.into_iter()
        .map(|(pair, (total, flow))| (pair, if flow > 0.0 { total / flow } else { 0.0 }))
        .collect()
}

/// Sum of `values` over the links of `path`, with `changes` overriding.
fn path_sum(path: &[usize], values: &[f64], changes: &HashMap<usize, f64>) -> f64 {
    path.iter()
        .map(|edge| {
            changes
                .get(edge)
                .copied()
                .unwrap_or_else(|| values.get(*edge).copied().unwrap_or(0.0))
        })
        .fold(0.0, |total, value| total + value)
}

/// Each OD pair's flow-weighted mean of `values` (one per path in `flows`).
fn weighted_means(flows: &[OdFlow], values: &[f64]) -> HashMap<(usize, usize), f64> {
    let mut sums: HashMap<(usize, usize), (f64, f64, f64, usize)> = HashMap::new();
    for (flow, value) in flows.iter().zip(values) {
        let entry = sums
            .entry((flow.origin, flow.destination))
            .or_insert((0.0, 0.0, 0.0, 0));
        entry.0 += flow.flow * value;
        entry.1 += flow.flow;
        entry.2 += value;
        entry.3 += 1;
    }
    sums.into_iter()
        .map(|(pair, (weighted, flow, plain, paths))| {
            let mean = if flow > 0.0 {
                weighted / flow
            } else {
                plain / paths as f64
            };
            (pair, mean)
        })
        .collect()
}
