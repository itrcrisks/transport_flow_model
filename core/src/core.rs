use std::borrow::Cow;
use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap, HashMap};
use std::sync::Arc;
use std::time::Instant;

use rayon::prelude::*;
use rayon::ThreadPoolBuilder;

pub const CAPACITY_EPSILON: f64 = 1.0e-9;

#[derive(Clone, Debug, PartialEq)]
pub struct Edge {
    pub from: usize,
    pub to: usize,
    pub id: usize,
    pub cost: f64,
    pub capacity: Option<f64>,
    pub flow: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Demand {
    pub origin: usize,
    pub destination: usize,
    pub flow: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct OdFlow {
    pub origin: usize,
    pub destination: usize,
    pub flow: f64,
    pub edge_path: Vec<usize>,
    pub cost: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct EdgeFlow {
    pub edge_id: usize,
    pub edge_from: usize,
    pub edge_to: usize,
    pub cost: f64,
    pub capacity: Option<f64>,
    pub flow: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Loss {
    pub origin: usize,
    pub destination: usize,
    pub flow: f64,
    pub initial_cost: f64,
    pub disrupted_cost: f64,
    pub rerouting_loss: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AllocationOutput {
    pub od_flows: Vec<OdFlow>,
    pub network_flows: Vec<EdgeFlow>,
    pub unassigned_od: Vec<Demand>,
    pub report: AllocationReport,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DisruptionOutput {
    pub rerouted_flows: Vec<OdFlow>,
    pub network_flows: Vec<EdgeFlow>,
    pub isolated_od: Vec<Demand>,
    pub losses: Vec<Loss>,
}

#[derive(Clone, Debug)]
struct QueueState {
    cost: f64,
    order: usize,
    node: usize,
}

impl Eq for QueueState {}

impl PartialEq for QueueState {
    fn eq(&self, other: &Self) -> bool {
        self.cost == other.cost && self.order == other.order
    }
}

impl Ord for QueueState {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .cost
            .partial_cmp(&self.cost)
            .unwrap_or(Ordering::Equal)
            .then_with(|| other.order.cmp(&self.order))
    }
}

impl PartialOrd for QueueState {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Clone, Copy, Debug)]
struct AdjacentEdge {
    next_node: usize,
    edge_index: usize,
    edge_cost: f64,
    order: usize,
}

#[derive(Debug)]
struct ShortestPathTree {
    origin: usize,
    best_cost: Vec<f64>,
    prev_edge: Vec<Option<usize>>,
}

#[derive(Debug)]
struct Graph<'a> {
    edges: &'a [Edge],
    adjacency: Vec<Vec<AdjacentEdge>>,
}

impl<'a> Graph<'a> {
    fn new(edges: &'a [Edge], directed: bool) -> Self {
        Self::new_with_filter(edges, directed, None)
    }

    fn new_with_filter(edges: &'a [Edge], directed: bool, edge_allowed: Option<&[bool]>) -> Self {
        let node_count = max_node_id(edges).map_or(0, |node_id| node_id + 1);
        let mut adjacency = vec![Vec::new(); node_count];
        let mut sequence = 0usize;

        for (edge_index, edge) in edges.iter().enumerate() {
            if edge_allowed.is_some_and(|allowed| !allowed.get(edge_index).copied().unwrap_or(true))
            {
                continue;
            }

            adjacency[edge.from].push(AdjacentEdge {
                next_node: edge.to,
                edge_index,
                edge_cost: edge.cost,
                order: sequence,
            });
            sequence += 1;

            if !directed {
                adjacency[edge.to].push(AdjacentEdge {
                    next_node: edge.from,
                    edge_index,
                    edge_cost: edge.cost,
                    order: sequence,
                });
                sequence += 1;
            }
        }

        Self { edges, adjacency }
    }

    fn shortest_path(
        &self,
        origin: usize,
        destination: usize,
        residual_capacity: Option<&[f64]>,
    ) -> Option<(Vec<usize>, f64)> {
        if origin == destination {
            return Some((Vec::new(), 0.0));
        }
        if origin >= self.adjacency.len() || destination >= self.adjacency.len() {
            return None;
        }

        let mut heap = BinaryHeap::from([QueueState {
            cost: 0.0,
            order: 0,
            node: origin,
        }]);
        let mut best_cost = vec![f64::INFINITY; self.adjacency.len()];
        let mut prev_edge = vec![None; self.adjacency.len()];
        best_cost[origin] = 0.0;
        let mut counter = 1usize;

        while let Some(state) = heap.pop() {
            if state.node == destination {
                return Some((
                    self.reconstruct_path(&prev_edge, origin, destination),
                    state.cost,
                ));
            }

            if state.cost > best_cost[state.node] + CAPACITY_EPSILON {
                continue;
            }

            for adjacent in &self.adjacency[state.node] {
                if residual_capacity
                    .is_some_and(|capacity| capacity[adjacent.edge_index] <= CAPACITY_EPSILON)
                {
                    continue;
                }

                let next_cost = state.cost + adjacent.edge_cost;
                if next_cost + CAPACITY_EPSILON < best_cost[adjacent.next_node] {
                    best_cost[adjacent.next_node] = next_cost;
                    prev_edge[adjacent.next_node] = Some(adjacent.edge_index);
                    heap.push(QueueState {
                        cost: next_cost,
                        order: adjacent.order + counter,
                        node: adjacent.next_node,
                    });
                    counter += 1;
                }
            }
        }

        None
    }

    fn single_source_shortest_path_tree(
        &self,
        origin: usize,
        residual_capacity: Option<&[f64]>,
    ) -> Option<ShortestPathTree> {
        if origin >= self.adjacency.len() {
            return None;
        }

        let mut heap = BinaryHeap::from([QueueState {
            cost: 0.0,
            order: 0,
            node: origin,
        }]);
        let mut best_cost = vec![f64::INFINITY; self.adjacency.len()];
        let mut prev_edge = vec![None; self.adjacency.len()];
        best_cost[origin] = 0.0;
        let mut counter = 1usize;

        while let Some(state) = heap.pop() {
            if state.cost > best_cost[state.node] + CAPACITY_EPSILON {
                continue;
            }

            for adjacent in &self.adjacency[state.node] {
                if residual_capacity
                    .is_some_and(|capacity| capacity[adjacent.edge_index] <= CAPACITY_EPSILON)
                {
                    continue;
                }

                let next_cost = state.cost + adjacent.edge_cost;
                if next_cost + CAPACITY_EPSILON < best_cost[adjacent.next_node] {
                    best_cost[adjacent.next_node] = next_cost;
                    prev_edge[adjacent.next_node] = Some(adjacent.edge_index);
                    heap.push(QueueState {
                        cost: next_cost,
                        order: adjacent.order + counter,
                        node: adjacent.next_node,
                    });
                    counter += 1;
                }
            }
        }

        Some(ShortestPathTree {
            origin,
            best_cost,
            prev_edge,
        })
    }

    fn path_from_tree(
        &self,
        tree: &ShortestPathTree,
        destination: usize,
    ) -> Option<(Vec<usize>, f64)> {
        if destination >= tree.best_cost.len() || !tree.best_cost[destination].is_finite() {
            return None;
        }
        Some((
            self.reconstruct_path(&tree.prev_edge, tree.origin, destination),
            tree.best_cost[destination],
        ))
    }

    fn reconstruct_path(
        &self,
        prev_edge: &[Option<usize>],
        origin: usize,
        destination: usize,
    ) -> Vec<usize> {
        if origin == destination {
            return Vec::new();
        }

        let mut path = Vec::new();
        let mut node = destination;
        while node != origin {
            let Some(edge_index) = prev_edge[node] else {
                return Vec::new();
            };
            path.push(edge_index);
            let edge = &self.edges[edge_index];
            node = if edge.to == node {
                edge.from
            } else if edge.from == node {
                edge.to
            } else {
                return Vec::new();
            };
        }
        path.reverse();
        path
    }

    fn edge_path_ids(&self, edge_path: &[usize]) -> Vec<usize> {
        edge_path
            .iter()
            .map(|edge_index| self.edges[*edge_index].id)
            .collect()
    }
}

#[derive(Clone, Debug)]
struct Route {
    origin: usize,
    destination: usize,
    flow: f64,
    /// Shared with every other pair from the same origin to the same
    /// destination in the same round.
    edge_path: Arc<Vec<usize>>,
    cost: f64,
}

impl Route {
    fn into_od_flow(self, graph: &Graph<'_>) -> OdFlow {
        OdFlow {
            origin: self.origin,
            destination: self.destination,
            flow: self.flow,
            edge_path: graph.edge_path_ids(&self.edge_path),
            cost: self.cost,
        }
    }
}

pub fn shortest_path(
    edges: &[Edge],
    origin: usize,
    destination: usize,
    directed: bool,
    residual_capacity: Option<&[f64]>,
) -> Option<(Vec<usize>, f64)> {
    let graph = Graph::new(edges, directed);
    graph
        .shortest_path(origin, destination, residual_capacity)
        .map(|(path, cost)| (graph.edge_path_ids(&path), cost))
}

/// Return (node_id, cost) for every node reachable from `origin`.
pub fn shortest_paths_from(edges: &[Edge], origin: usize, directed: bool) -> Vec<(usize, f64)> {
    let graph = Graph::new(edges, directed);
    let Some(tree) = graph.single_source_shortest_path_tree(origin, None) else {
        return Vec::new();
    };
    tree.best_cost
        .iter()
        .enumerate()
        .filter(|(_, cost)| cost.is_finite())
        .map(|(node_id, &cost)| (node_id, cost))
        .collect()
}

/// Least-cost travel time for each `(origin, destination)` pair.
///
/// One shortest-path tree per distinct origin, so a caller asking for many
/// pairs pays for one search per origin rather than one per pair. Results are
/// in input order; `None` where the destination cannot be reached.
pub fn skim(edges: &[Edge], pairs: &[(usize, usize)], directed: bool) -> Vec<Option<f64>> {
    let graph = Graph::new(edges, directed);
    let mut costs = vec![None; pairs.len()];

    let mut rows_by_origin: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (row, (origin, _)) in pairs.iter().enumerate() {
        rows_by_origin.entry(*origin).or_default().push(row);
    }

    for (origin, rows) in rows_by_origin {
        let Some(tree) = graph.single_source_shortest_path_tree(origin, None) else {
            continue;
        };
        for row in rows {
            let destination = pairs[row].1;
            if let Some(cost) = tree.best_cost.get(destination) {
                if cost.is_finite() {
                    costs[row] = Some(*cost);
                }
            }
        }
    }

    costs
}

/// Options for [`allocate_with_options`]. The defaults reproduce [`allocate`].
#[derive(Clone, Debug, PartialEq)]
pub struct AllocationOptions {
    /// Capacity-constrained allocation stops after this many rounds, and the
    /// demand still pending is reported as unassigned. `None` runs until no
    /// further flow can be loaded.
    pub max_rounds: Option<usize>,
    /// A pair's unloaded remainder is not carried into the next round when it
    /// is at most this share of the pair's demand. It is reported as
    /// unassigned instead.
    pub residual_tolerance: f64,
    /// Likewise for a remainder of at most this absolute flow.
    pub min_residual_flow: f64,
    /// Threads for the shortest-path searches. `None` uses one per core.
    /// Results do not depend on the number of threads.
    pub threads: Option<usize>,
}

impl Default for AllocationOptions {
    fn default() -> Self {
        Self {
            max_rounds: None,
            residual_tolerance: 0.0,
            min_residual_flow: 0.0,
            threads: None,
        }
    }
}

/// What one round of capacity-constrained allocation did.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RoundStats {
    /// Round number, from 1.
    pub round: usize,
    /// Origins searched from in this round.
    pub origins_searched: usize,
    /// OD pairs with demand still to load at the start of the round.
    pub pairs_pending: usize,
    /// Demand still to load at the start of the round.
    pub flow_pending: f64,
    /// Flow loaded onto the network in this round.
    pub flow_loaded: f64,
    /// Links whose residual capacity reached zero in this round.
    pub links_saturated: usize,
    /// Wall time of the round, in seconds.
    pub seconds: f64,
}

/// A summary of an allocation, alongside its flows.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AllocationReport {
    /// One entry per round of capacity-constrained allocation; empty for
    /// unconstrained allocation, which is a single pass.
    pub rounds: Vec<RoundStats>,
    /// Flow left unassigned because a pair's remainder fell within
    /// `residual_tolerance` or `min_residual_flow`.
    pub flow_below_tolerance: f64,
    /// Flow left unassigned because `max_rounds` was reached, or because the
    /// progress callback stopped the allocation.
    pub flow_at_max_rounds: f64,
    /// Whether the progress callback stopped the allocation.
    pub stopped: bool,
}

/// Called after each round of capacity-constrained allocation. Returning
/// `false` stops the allocation: the demand still pending is reported as
/// unassigned and [`AllocationReport::stopped`] is set.
pub type Progress<'a> = &'a (dyn Fn(&RoundStats) -> bool + Sync);

pub fn allocate(
    edges: &[Edge],
    demands: &[Demand],
    capacity_constrained: bool,
    directed: bool,
) -> AllocationOutput {
    allocate_with_options(
        edges,
        demands,
        capacity_constrained,
        directed,
        &AllocationOptions::default(),
        None,
    )
}

/// [`allocate`] with explicit options and an optional per-round callback.
pub fn allocate_with_options(
    edges: &[Edge],
    demands: &[Demand],
    capacity_constrained: bool,
    directed: bool,
    options: &AllocationOptions,
    progress: Option<Progress<'_>>,
) -> AllocationOutput {
    allocate_with_filter(
        edges,
        demands,
        capacity_constrained,
        directed,
        None,
        options,
        progress,
    )
}

fn allocate_with_filter(
    edges: &[Edge],
    demands: &[Demand],
    capacity_constrained: bool,
    directed: bool,
    edge_allowed: Option<&[bool]>,
    options: &AllocationOptions,
    progress: Option<Progress<'_>>,
) -> AllocationOutput {
    with_threads(options.threads, || {
        if capacity_constrained {
            allocate_capacity_constrained(edges, demands, directed, edge_allowed, options, progress)
        } else {
            allocate_unconstrained(edges, demands, directed, edge_allowed)
        }
    })
}

/// Run `body` on a pool of `threads` threads, or on rayon's global pool (one
/// thread per core) when `threads` is `None`.
fn with_threads<R: Send>(threads: Option<usize>, body: impl FnOnce() -> R + Send) -> R {
    match threads.map(|n| ThreadPoolBuilder::new().num_threads(n.max(1)).build()) {
        Some(Ok(pool)) => pool.install(body),
        // A pool that cannot be built (resource limits) falls back to the
        // global pool rather than failing the allocation.
        _ => body(),
    }
}

pub fn disrupt(
    edges: &[Edge],
    existing_flows: &[OdFlow],
    failed_edges: &[usize],
    capacity_constrained: bool,
    directed: bool,
) -> DisruptionOutput {
    disrupt_with_reroute_edges(
        edges,
        existing_flows,
        failed_edges,
        &[],
        capacity_constrained,
        directed,
    )
}

/// Like [`disrupt`], but flows whose path uses any of `reroute_edges` are
/// also released and reallocated. Unlike failed edges, reroute edges stay
/// available to the reallocation (e.g. links whose cost changed).
pub fn disrupt_with_reroute_edges(
    edges: &[Edge],
    existing_flows: &[OdFlow],
    failed_edges: &[usize],
    reroute_edges: &[usize],
    capacity_constrained: bool,
    directed: bool,
) -> DisruptionOutput {
    let max_known_edge_id = max_edge_id(edges, existing_flows);
    let edge_flow_capacity = max_known_edge_id.map_or(0, |edge_id| edge_id + 1);
    let current_edge_flows = flow_by_edge(existing_flows, edge_flow_capacity);
    let affected_edges = failed_edges
        .iter()
        .chain(reroute_edges)
        .copied()
        .collect::<Vec<_>>();
    let affected_edge_flags = edge_flags(&affected_edges, max_known_edge_id);
    let mut initial_costs_by_od: BTreeMap<(usize, usize), f64> = BTreeMap::new();
    let mut affected_flows = Vec::new();
    for flow in existing_flows {
        let is_affected = flow
            .edge_path
            .iter()
            .any(|edge_id| affected_edge_flags.get(*edge_id).copied().unwrap_or(false));
        if is_affected {
            *initial_costs_by_od
                .entry((flow.origin, flow.destination))
                .or_insert(0.0) += flow.cost;
            affected_flows.push(OdFlow {
                origin: flow.origin,
                destination: flow.destination,
                flow: flow.flow,
                edge_path: flow.edge_path.clone(),
                cost: flow.cost,
            });
        }
    }
    let initial_costs_by_od = initial_costs_by_od
        .into_iter()
        .map(|((origin, destination), cost)| (origin, destination, cost))
        .collect::<Vec<_>>();

    disrupt_with_preprocessed(
        edges,
        &affected_flows,
        &current_edge_flows,
        &initial_costs_by_od,
        failed_edges,
        capacity_constrained,
        directed,
    )
}

pub fn disrupt_with_preprocessed(
    edges: &[Edge],
    affected_flows: &[OdFlow],
    current_edge_flows: &[f64],
    initial_costs_by_od: &[(usize, usize, f64)],
    failed_edges: &[usize],
    capacity_constrained: bool,
    directed: bool,
) -> DisruptionOutput {
    let max_known_edge_id = [
        max_edge_id_in_paths(
            edges,
            affected_flows.iter().map(|flow| flow.edge_path.as_slice()),
        ),
        current_edge_flows
            .len()
            .checked_sub(1)
            .filter(|_| !current_edge_flows.is_empty()),
    ]
    .into_iter()
    .flatten()
    .max();
    let failed_edge_flags = edge_flags(failed_edges, max_known_edge_id);

    let post_disruption_edges =
        edges_with_flows_removed_from_affected_paths(edges, current_edge_flows, affected_flows);
    let mut post_disruption_edges: Vec<Edge> = post_disruption_edges
        .into_iter()
        .map(|mut edge| {
            if failed_edge_flags.get(edge.id).copied().unwrap_or(false) {
                edge.flow = 0.0;
            }
            edge
        })
        .collect();

    if affected_flows.is_empty() {
        return DisruptionOutput {
            rerouted_flows: Vec::new(),
            network_flows: edge_flows_from_edges(&post_disruption_edges),
            isolated_od: Vec::new(),
            losses: Vec::new(),
        };
    }

    let reroute_source_edges = if capacity_constrained {
        &post_disruption_edges
    } else {
        edges
    };
    let edge_allowed = reroute_source_edges
        .iter()
        .map(|edge| !failed_edge_flags.get(edge.id).copied().unwrap_or(false))
        .collect::<Vec<_>>();

    let affected_demands = demands_from_affected_flows(affected_flows);
    let allocation = allocate_with_filter(
        reroute_source_edges,
        &affected_demands,
        capacity_constrained,
        directed,
        Some(&edge_allowed),
        &AllocationOptions::default(),
        None,
    );
    let network_flows =
        network_flows_from_edges_and_od_flows(&post_disruption_edges, &allocation.od_flows);
    let losses = losses_from_initial_costs(initial_costs_by_od, &allocation.od_flows);

    post_disruption_edges.clear();

    DisruptionOutput {
        rerouted_flows: allocation.od_flows,
        network_flows,
        isolated_od: allocation.unassigned_od,
        losses,
    }
}

/// Demands grouped by origin, in ascending origin order. Each entry carries
/// whatever the caller attaches to a demand (`T`).
fn group_by_origin<T>(items: Vec<T>, origin: impl Fn(&T) -> usize) -> Vec<(usize, Vec<T>)> {
    let mut groups: BTreeMap<usize, Vec<T>> = BTreeMap::new();
    for item in items {
        groups.entry(origin(&item)).or_default().push(item);
    }
    groups.into_iter().collect()
}

/// A least-cost path (link indices, shared between pairs) and its cost, or
/// `None` where the destination cannot be reached.
type SharedPath = Option<(Arc<Vec<usize>>, f64)>;

/// Least-cost paths from one origin to each of its demands' destinations,
/// with one shortest-path tree for the origin. Returns, in input order, the
/// path and cost for each demand, or `None` where the destination cannot be
/// reached. Demands to the same destination share one path.
fn paths_from_origin(
    graph: &Graph<'_>,
    origin: usize,
    destinations: impl Iterator<Item = usize>,
    residual_capacity: Option<&[f64]>,
) -> Vec<SharedPath> {
    let Some(tree) = graph.single_source_shortest_path_tree(origin, residual_capacity) else {
        return destinations.map(|_| None).collect();
    };
    let mut cache: HashMap<usize, SharedPath> = HashMap::new();
    destinations
        .map(|destination| {
            cache
                .entry(destination)
                .or_insert_with(|| {
                    graph
                        .path_from_tree(&tree, destination)
                        .map(|(path, cost)| (Arc::new(path), cost))
                })
                .clone()
        })
        .collect()
}

fn allocate_unconstrained(
    edges: &[Edge],
    demands: &[Demand],
    directed: bool,
    edge_allowed: Option<&[bool]>,
) -> AllocationOutput {
    let graph = Graph::new_with_filter(edges, directed, edge_allowed);
    let groups = group_by_origin(demands.iter().collect(), |demand| demand.origin);

    // One search per origin, in parallel; collecting keeps origin order, so
    // the output does not depend on the number of threads.
    let per_origin = groups
        .par_iter()
        .map(|(origin, origin_demands)| {
            let paths = paths_from_origin(
                &graph,
                *origin,
                origin_demands.iter().map(|demand| demand.destination),
                None,
            );
            let mut od_flows = Vec::new();
            let mut unassigned = Vec::new();
            for (demand, path) in origin_demands.iter().zip(paths) {
                match path {
                    Some((edge_path, cost)) => od_flows.push(OdFlow {
                        origin: demand.origin,
                        destination: demand.destination,
                        flow: demand.flow,
                        edge_path: graph.edge_path_ids(&edge_path),
                        cost,
                    }),
                    None => unassigned.push((*demand).clone()),
                }
            }
            (od_flows, unassigned)
        })
        .collect::<Vec<_>>();

    let mut od_flows = Vec::new();
    let mut unassigned_od = Vec::new();
    for (flows, unassigned) in per_origin {
        od_flows.extend(flows);
        unassigned_od.extend(unassigned);
    }

    AllocationOutput {
        network_flows: network_flows_from_edges_and_od_flows(edges, &od_flows),
        od_flows,
        unassigned_od,
        report: AllocationReport::default(),
    }
}

/// Demand still to load in capacity-constrained allocation.
#[derive(Clone, Debug)]
struct Pending {
    demand: Demand,
    /// The pair's demand before any of it was loaded, for the relative
    /// tolerance.
    original: f64,
}

/// Rounds of shortest-path loading against residual capacity.
///
/// Each round routes every pending pair on its least-cost path among links
/// with capacity left, then loads it, scaled down where the requests on a
/// link exceed its residual capacity (each pair by the tightest ratio on its
/// path). What could not be loaded is pending in the next round. The most
/// over-requested link fills exactly, so each round saturates at least one
/// link.
fn allocate_capacity_constrained(
    edges: &[Edge],
    demands: &[Demand],
    directed: bool,
    edge_allowed: Option<&[bool]>,
    options: &AllocationOptions,
    progress: Option<Progress<'_>>,
) -> AllocationOutput {
    let graph = Graph::new_with_filter(edges, directed, edge_allowed);
    let mut residual_capacity = initial_residual_capacity(edges);
    let mut pending = demands
        .iter()
        .map(|demand| Pending {
            demand: demand.clone(),
            original: demand.flow,
        })
        .collect::<Vec<_>>();
    let carry_threshold = |original: f64| {
        CAPACITY_EPSILON
            .max(options.min_residual_flow)
            .max(options.residual_tolerance * original)
    };

    // One row per pair and path: a pair loaded on the same path in several
    // rounds accumulates into one row.
    let mut allocated_rows: Vec<Route> = Vec::new();
    let mut rows_by_pair: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
    let mut unassigned_rows = Vec::new();
    let mut report = AllocationReport::default();

    while !pending.is_empty() {
        if options
            .max_rounds
            .is_some_and(|max_rounds| report.rounds.len() >= max_rounds)
        {
            for item in pending {
                report.flow_at_max_rounds += item.demand.flow;
                unassigned_rows.push(item.demand);
            }
            break;
        }
        let started = Instant::now();
        let mut stats = RoundStats {
            round: report.rounds.len() + 1,
            pairs_pending: pending.len(),
            flow_pending: pending.iter().map(|item| item.demand.flow).sum(),
            ..RoundStats::default()
        };

        let groups = group_by_origin(pending, |item| item.demand.origin);
        stats.origins_searched = groups.len();
        let capacity = &residual_capacity;
        let per_origin = groups
            .into_par_iter()
            .map(|(origin, items)| {
                let paths = paths_from_origin(
                    &graph,
                    origin,
                    items.iter().map(|item| item.demand.destination),
                    Some(capacity),
                );
                items.into_iter().zip(paths).collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();

        let mut routed = Vec::new();
        for (item, path) in per_origin.into_iter().flatten() {
            match path {
                Some((edge_path, cost)) => routed.push((item, edge_path, cost)),
                None => unassigned_rows.push(item.demand),
            }
        }
        if routed.is_empty() {
            // Nothing pending can reach its destination any more.
            stats.seconds = started.elapsed().as_secs_f64();
            if let Some(progress) = progress {
                report.stopped = !progress(&stats);
            }
            report.rounds.push(stats);
            break;
        }

        let mut requested_by_edge = vec![0.0; edges.len()];
        for (item, edge_path, _) in &routed {
            for edge_index in edge_path.iter() {
                requested_by_edge[*edge_index] += item.demand.flow;
            }
        }

        let mut loaded_by_edge = vec![0.0; edges.len()];
        let mut next_pending = Vec::new();
        for (item, edge_path, cost) in routed {
            let requested_flow = item.demand.flow;
            let mut assigned_flow = requested_flow;
            for edge_index in edge_path.iter() {
                let requested_on_edge = requested_by_edge[*edge_index];
                let available = residual_capacity[*edge_index];
                if requested_on_edge > available + CAPACITY_EPSILON {
                    assigned_flow =
                        assigned_flow.min(requested_flow * available / requested_on_edge);
                }
            }

            // Load the pair's share onto its links however small it is: the
            // shares on the most over-requested link sum to exactly its
            // residual capacity, so that link fills and drops out of the next
            // round's search. Leaving out tiny shares would leave it with a
            // sliver of capacity that keeps attracting the same pairs, round
            // after round, without ever filling.
            for edge_index in edge_path.iter() {
                loaded_by_edge[*edge_index] += assigned_flow;
            }
            stats.flow_loaded += assigned_flow;
            // Recorded however small, so the paths account for every unit of
            // capacity used.
            if assigned_flow > 0.0 {
                let pair = (item.demand.origin, item.demand.destination);
                let rows = rows_by_pair.entry(pair).or_default();
                match rows
                    .iter()
                    .find(|row| allocated_rows[**row].edge_path == edge_path)
                {
                    Some(row) => allocated_rows[*row].flow += assigned_flow,
                    None => {
                        rows.push(allocated_rows.len());
                        allocated_rows.push(Route {
                            origin: item.demand.origin,
                            destination: item.demand.destination,
                            flow: assigned_flow,
                            edge_path: Arc::clone(&edge_path),
                            cost,
                        });
                    }
                }
            }

            let residual_flow = requested_flow - assigned_flow;
            if residual_flow > carry_threshold(item.original) {
                next_pending.push(Pending {
                    demand: Demand {
                        flow: residual_flow,
                        ..item.demand
                    },
                    original: item.original,
                });
            } else if residual_flow > CAPACITY_EPSILON {
                report.flow_below_tolerance += residual_flow;
                unassigned_rows.push(Demand {
                    flow: residual_flow,
                    ..item.demand
                });
            }
        }

        for (edge_index, loaded) in loaded_by_edge.iter().enumerate() {
            if *loaded == 0.0 {
                continue;
            }
            let residual = &mut residual_capacity[edge_index];
            *residual -= loaded;
            if *residual < CAPACITY_EPSILON {
                *residual = 0.0;
                stats.links_saturated += 1;
            }
        }

        stats.seconds = started.elapsed().as_secs_f64();
        let carry_on = progress.is_none_or(|progress| progress(&stats));
        let loaded_this_round = stats.flow_loaded;
        report.rounds.push(stats);
        if !carry_on {
            report.stopped = true;
            for item in next_pending {
                report.flow_at_max_rounds += item.demand.flow;
                unassigned_rows.push(item.demand);
            }
            break;
        }

        if loaded_this_round <= CAPACITY_EPSILON {
            unassigned_rows.extend(next_pending.into_iter().map(|item| item.demand));
            break;
        }
        pending = next_pending;
    }

    let od_flows = allocated_rows
        .into_iter()
        .map(|route| route.into_od_flow(&graph))
        .collect::<Vec<_>>();

    AllocationOutput {
        network_flows: network_flows_from_edges_and_od_flows(edges, &od_flows),
        od_flows,
        unassigned_od: aggregate_demands(&unassigned_rows),
        report,
    }
}

fn initial_residual_capacity(edges: &[Edge]) -> Vec<f64> {
    edges
        .iter()
        .map(|edge| (edge.capacity.unwrap_or(f64::INFINITY) - edge.flow).max(0.0))
        .collect()
}

fn network_flows_from_edges_and_od_flows(edges: &[Edge], od_flows: &[OdFlow]) -> Vec<EdgeFlow> {
    let edge_flow_capacity = max_edge_id(edges, od_flows).map_or(0, |edge_id| edge_id + 1);
    let flow_by_edge = flow_by_edge(od_flows, edge_flow_capacity);
    edges
        .iter()
        .map(|edge| EdgeFlow {
            edge_id: edge.id,
            edge_from: edge.from,
            edge_to: edge.to,
            cost: edge.cost,
            capacity: edge.capacity,
            flow: edge.flow + flow_by_edge.get(edge.id).copied().unwrap_or(0.0),
        })
        .collect()
}

fn edge_flows_from_edges(edges: &[Edge]) -> Vec<EdgeFlow> {
    edges
        .iter()
        .map(|edge| EdgeFlow {
            edge_id: edge.id,
            edge_from: edge.from,
            edge_to: edge.to,
            cost: edge.cost,
            capacity: edge.capacity,
            flow: edge.flow,
        })
        .collect()
}

fn edges_with_flows_removed_from_affected_paths(
    edges: &[Edge],
    current_edge_flows: &[f64],
    affected_flows: &[OdFlow],
) -> Vec<Edge> {
    let edge_flow_capacity = max_edge_id_in_paths(
        edges,
        affected_flows.iter().map(|flow| flow.edge_path.as_slice()),
    )
    .map_or(0, |edge_id| edge_id + 1)
    .max(current_edge_flows.len());
    let affected_by_edge = flow_by_edge(affected_flows, edge_flow_capacity);
    let has_existing_edge_loads = edges.iter().any(|edge| edge.flow.abs() > CAPACITY_EPSILON);

    edges
        .iter()
        .map(|edge| {
            let base_flow = if has_existing_edge_loads {
                edge.flow
            } else {
                current_edge_flows.get(edge.id).copied().unwrap_or(0.0)
            };
            let mut next = edge.clone();
            next.flow =
                (base_flow - affected_by_edge.get(edge.id).copied().unwrap_or(0.0)).max(0.0);
            next
        })
        .collect()
}

fn flow_by_edge(od_flows: &[OdFlow], edge_count: usize) -> Vec<f64> {
    let mut edge_flows = vec![0.0; edge_count];
    for od_flow in od_flows {
        for edge_id in &od_flow.edge_path {
            if let Some(flow) = edge_flows.get_mut(*edge_id) {
                *flow += od_flow.flow;
            }
        }
    }
    edge_flows
}

fn demands_from_affected_flows(affected_flows: &[OdFlow]) -> Vec<Demand> {
    let mut demands = Vec::with_capacity(affected_flows.len());
    for flow in affected_flows {
        demands.push(Demand {
            origin: flow.origin,
            destination: flow.destination,
            flow: flow.flow,
        });
    }
    demands
}

fn aggregate_demands(demands: &[Demand]) -> Vec<Demand> {
    if demands.is_empty() {
        return Vec::new();
    }

    let mut rows = demands.to_vec();
    rows.sort_by_key(|demand| (demand.origin, demand.destination));

    let mut aggregated: Vec<Demand> = Vec::new();
    for demand in rows {
        if let Some(last) = aggregated.last_mut() {
            if last.origin == demand.origin && last.destination == demand.destination {
                last.flow += demand.flow;
                continue;
            }
        }
        aggregated.push(demand);
    }
    aggregated
}

fn losses_from_initial_costs(
    initial_costs_by_od: &[(usize, usize, f64)],
    disrupted: &[OdFlow],
) -> Vec<Loss> {
    if disrupted.is_empty() {
        return Vec::new();
    }

    let initial_costs: Cow<'_, [(usize, usize, f64)]> = if is_sorted_by_od(initial_costs_by_od) {
        Cow::Borrowed(initial_costs_by_od)
    } else {
        let mut rows = initial_costs_by_od.to_vec();
        rows.sort_by_key(|(origin, destination, _)| (*origin, *destination));
        Cow::Owned(rows)
    };

    // Aggregate disrupted flows per OD pair without constructing intermediate tuple vectors.
    let mut disrupted_by_od: BTreeMap<(usize, usize), (f64, f64)> = BTreeMap::new();
    for flow in disrupted {
        let entry = disrupted_by_od
            .entry((flow.origin, flow.destination))
            .or_insert((0.0, 0.0));
        entry.0 += flow.flow;
        entry.1 += flow.cost;
    }

    let mut losses = Vec::with_capacity(disrupted_by_od.len());
    for ((origin, destination), (flow, disrupted_cost)) in disrupted_by_od {
        let initial_cost = lookup_cost(initial_costs.as_ref(), origin, destination);
        losses.push(Loss {
            origin,
            destination,
            flow,
            initial_cost,
            disrupted_cost,
            rerouting_loss: disrupted_cost - initial_cost,
        });
    }
    losses
}

fn is_sorted_by_od(rows: &[(usize, usize, f64)]) -> bool {
    rows.windows(2)
        .all(|pair| (pair[0].0, pair[0].1) <= (pair[1].0, pair[1].1))
}

fn lookup_cost(rows: &[(usize, usize, f64)], origin: usize, destination: usize) -> f64 {
    match rows.binary_search_by_key(
        &(origin, destination),
        |(row_origin, row_destination, _)| (*row_origin, *row_destination),
    ) {
        Ok(index) => rows[index].2,
        Err(_) => 0.0,
    }
}

fn edge_flags(edge_ids: &[usize], max_edge_id: Option<usize>) -> Vec<bool> {
    let edge_count = edge_ids
        .iter()
        .copied()
        .max()
        .into_iter()
        .chain(max_edge_id)
        .max()
        .map_or(0, |edge_id| edge_id + 1);
    let mut flags = vec![false; edge_count];
    for edge_id in edge_ids {
        if let Some(flag) = flags.get_mut(*edge_id) {
            *flag = true;
        }
    }
    flags
}

fn max_node_id(edges: &[Edge]) -> Option<usize> {
    edges.iter().flat_map(|edge| [edge.from, edge.to]).max()
}

fn max_edge_id(edges: &[Edge], od_flows: &[OdFlow]) -> Option<usize> {
    edges
        .iter()
        .map(|edge| edge.id)
        .chain(
            od_flows
                .iter()
                .flat_map(|od_flow| od_flow.edge_path.iter().copied()),
        )
        .max()
}

fn max_edge_id_in_paths<'a, I>(edges: &[Edge], paths: I) -> Option<usize>
where
    I: Iterator<Item = &'a [usize]>,
{
    edges
        .iter()
        .map(|edge| edge.id)
        .chain(paths.flat_map(|path| path.iter().copied()))
        .max()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn edge(from: usize, to: usize, id: usize, cost: f64, capacity: Option<f64>) -> Edge {
        Edge {
            from,
            to,
            id,
            cost,
            capacity,
            flow: 0.0,
        }
    }

    #[test]
    fn finds_least_cost_path() {
        let edges = vec![
            edge(0, 1, 0, 10.0, None),
            edge(0, 2, 1, 3.0, None),
            edge(2, 1, 2, 5.0, None),
        ];

        let (path, cost) = shortest_path(&edges, 0, 1, true, None).unwrap();

        assert_eq!(path, vec![1, 2]);
        assert_eq!(cost, 8.0);
    }

    #[test]
    fn respects_directed_flag() {
        let edges = vec![edge(0, 1, 0, 1.0, None)];

        assert!(shortest_path(&edges, 1, 0, true, None).is_none());
        assert_eq!(shortest_path(&edges, 1, 0, false, None).unwrap().0, vec![0]);
    }

    #[test]
    fn unconstrained_allocation_aggregates_network_flows() {
        let edges = vec![
            edge(0, 1, 0, 1.0, None),
            edge(1, 2, 1, 2.0, None),
            edge(0, 2, 2, 5.0, None),
            edge(2, 3, 3, 1.0, None),
            edge(1, 3, 4, 10.0, None),
        ];
        let demands = vec![
            Demand {
                origin: 0,
                destination: 2,
                flow: 10.0,
            },
            Demand {
                origin: 1,
                destination: 3,
                flow: 6.0,
            },
        ];

        let result = allocate(&edges, &demands, false, true);
        let flows = result
            .network_flows
            .iter()
            .map(|flow| flow.flow)
            .collect::<Vec<_>>();

        assert_eq!(flows[0], 10.0);
        assert_eq!(flows[1], 16.0);
        assert_eq!(flows[3], 6.0);
    }

    #[test]
    fn capacity_constrained_allocation_shares_bottleneck() {
        let edges = vec![
            edge(0, 2, 0, 1.0, Some(100.0)),
            edge(1, 2, 1, 1.0, Some(100.0)),
            edge(2, 3, 2, 1.0, Some(10.0)),
        ];
        let demands = vec![
            Demand {
                origin: 0,
                destination: 3,
                flow: 10.0,
            },
            Demand {
                origin: 1,
                destination: 3,
                flow: 10.0,
            },
        ];

        let result = allocate(&edges, &demands, true, true);

        assert_eq!(result.od_flows.len(), 2);
        assert_eq!(result.od_flows[0].flow, 5.0);
        assert_eq!(result.od_flows[1].flow, 5.0);
        assert_eq!(result.unassigned_od.len(), 2);
    }

    #[test]
    fn disruption_reroutes_to_available_path() {
        let edges = vec![
            edge(0, 1, 0, 1.0, Some(100.0)),
            edge(1, 2, 1, 1.0, Some(100.0)),
            edge(0, 2, 2, 5.0, Some(100.0)),
        ];
        let existing = vec![OdFlow {
            origin: 0,
            destination: 2,
            flow: 10.0,
            edge_path: vec![0, 1],
            cost: 2.0,
        }];

        let result = disrupt(&edges, &existing, &[0], true, true);

        assert_eq!(result.rerouted_flows[0].edge_path, vec![2]);
        assert_eq!(result.rerouted_flows[0].cost, 5.0);
        assert!(result.isolated_od.is_empty());
        assert_eq!(result.losses[0].rerouting_loss, 3.0);
    }

    #[test]
    fn reroute_edges_release_flows_but_stay_available() {
        // The path 0 -> 1 -> 2 became expensive on edge 1 (cost 10); the
        // direct edge 2 (cost 5) is now cheaper.
        let edges = vec![
            edge(0, 1, 0, 1.0, Some(100.0)),
            edge(1, 2, 1, 10.0, Some(100.0)),
            edge(0, 2, 2, 5.0, Some(100.0)),
        ];
        let existing = vec![OdFlow {
            origin: 0,
            destination: 2,
            flow: 10.0,
            edge_path: vec![0, 1],
            cost: 2.0,
        }];

        let result = disrupt_with_reroute_edges(&edges, &existing, &[], &[1], true, true);
        assert_eq!(result.rerouted_flows[0].edge_path, vec![2]);
        assert_eq!(result.losses[0].initial_cost, 2.0);
        assert_eq!(result.losses[0].rerouting_loss, 3.0);

        // A reroute edge is not removed: it is still used when cheapest.
        let edges = vec![
            edge(0, 1, 0, 1.0, Some(100.0)),
            edge(1, 2, 1, 3.0, Some(100.0)),
            edge(0, 2, 2, 5.0, Some(100.0)),
        ];
        let result = disrupt_with_reroute_edges(&edges, &existing, &[], &[1], true, true);
        assert_eq!(result.rerouted_flows[0].edge_path, vec![0, 1]);
        assert_eq!(result.rerouted_flows[0].cost, 4.0);
        assert_eq!(result.network_flows[1].flow, 10.0);
        assert_eq!(result.network_flows[2].flow, 0.0);

        // No reroute edges: identical to `disrupt`.
        assert_eq!(
            disrupt_with_reroute_edges(&edges, &existing, &[0], &[], true, true),
            disrupt(&edges, &existing, &[0], true, true)
        );
    }

    #[test]
    fn disruption_isolates_when_no_path_remains() {
        let edges = vec![
            edge(0, 1, 0, 1.0, Some(100.0)),
            edge(1, 2, 1, 1.0, Some(100.0)),
        ];
        let existing = vec![OdFlow {
            origin: 0,
            destination: 2,
            flow: 10.0,
            edge_path: vec![0, 1],
            cost: 2.0,
        }];

        let result = disrupt(&edges, &existing, &[0], true, true);

        assert!(result.rerouted_flows.is_empty());
        assert_eq!(result.isolated_od[0].flow, 10.0);
    }
}
