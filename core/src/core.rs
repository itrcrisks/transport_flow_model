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
    pub link_path: Vec<usize>,
    pub cost: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct EdgeFlow {
    pub link_id: usize,
    pub from_node: usize,
    pub to_node: usize,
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
    /// Why each row of `unassigned_od` could not be assigned.
    pub unassigned_reasons: Vec<UnassignedReason>,
    pub report: AllocationReport,
}

/// Why demand was left unassigned.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum UnassignedReason {
    /// No path to the destination, even ignoring capacity.
    NoPath,
    /// Paths exist, but every one has a full link.
    Capacity,
    /// A remainder within `residual_tolerance` or `min_residual_flow`.
    Tolerance,
    /// Still pending when `max_rounds` was reached.
    MaxRounds,
    /// Still pending when the progress callback stopped the allocation.
    Stopped,
}

impl UnassignedReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::NoPath => "no_path",
            Self::Capacity => "capacity",
            Self::Tolerance => "tolerance",
            Self::MaxRounds => "max_rounds",
            Self::Stopped => "stopped",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct DisruptionOutput {
    pub rerouted_flows: Vec<OdFlow>,
    pub network_flows: Vec<EdgeFlow>,
    pub isolated_od: Vec<Demand>,
    /// Why each row of `isolated_od` could not be rerouted.
    pub isolated_reasons: Vec<UnassignedReason>,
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
    /// Which of two equal-cost ways into a node wins: the lower rank.
    rank: usize,
}

/// A graph in compressed sparse row form: the arcs leaving node `n` are
/// `arcs[first_out[n]..first_out[n + 1]]`, in the order their edges appear in
/// the input. One contiguous array keeps a search's memory reads together.
#[derive(Debug)]
struct Graph<'a> {
    edges: &'a [Edge],
    first_out: Vec<usize>,
    arcs: Vec<AdjacentEdge>,
}

/// Working memory for one shortest-path search, reused across searches.
///
/// A search only resets the nodes it touched, so reusing the buffers costs
/// time in proportion to the search, not to the size of the graph.
struct SearchBuffers {
    best_cost: Vec<f64>,
    prev_edge: Vec<Option<usize>>,
    /// Tie rank of `prev_edge`.
    prev_rank: Vec<usize>,
    /// Nodes this search has settled (taken off the heap at their least cost).
    settled: Vec<bool>,
    /// Nodes whose `best_cost` this search has set.
    touched: Vec<usize>,
    /// Destinations this search must still settle.
    is_target: Vec<bool>,
    heap: BinaryHeap<QueueState>,
}

impl SearchBuffers {
    fn new(node_count: usize) -> Self {
        Self {
            best_cost: vec![f64::INFINITY; node_count],
            prev_edge: vec![None; node_count],
            prev_rank: vec![usize::MAX; node_count],
            settled: vec![false; node_count],
            touched: Vec::new(),
            is_target: vec![false; node_count],
            heap: BinaryHeap::new(),
        }
    }

    fn reset(&mut self) {
        for node in self.touched.drain(..) {
            self.best_cost[node] = f64::INFINITY;
            self.prev_edge[node] = None;
            self.prev_rank[node] = usize::MAX;
            self.settled[node] = false;
        }
        self.heap.clear();
    }
}

impl<'a> Graph<'a> {
    fn new(edges: &'a [Edge], directed: bool) -> Self {
        Self::new_with_filter(edges, directed, None, None)
    }

    /// The graph of the `edges` allowed by `edge_allowed`. Ties between
    /// equal-cost paths go to the lower link position, or with `tie_seed`
    /// to the lower position in a random order of the links.
    fn new_with_filter(
        edges: &'a [Edge],
        directed: bool,
        edge_allowed: Option<&[bool]>,
        tie_seed: Option<u64>,
    ) -> Self {
        let ranks = tie_seed.map(|seed| shuffled(edges.len(), seed));
        let rank = |edge_index: usize| ranks.as_ref().map_or(edge_index, |ranks| ranks[edge_index]);
        let node_count = max_node_id(edges).map_or(0, |node_id| node_id + 1);
        let allowed = |edge_index: usize| {
            edge_allowed.is_none_or(|allowed| allowed.get(edge_index).copied().unwrap_or(true))
        };

        // Count the arcs leaving each node, then place them, so each node's
        // arcs keep the order of their edges in the input.
        let mut first_out = vec![0usize; node_count + 1];
        for (edge_index, edge) in edges.iter().enumerate() {
            if !allowed(edge_index) {
                continue;
            }
            first_out[edge.from + 1] += 1;
            if !directed {
                first_out[edge.to + 1] += 1;
            }
        }
        for node in 0..node_count {
            first_out[node + 1] += first_out[node];
        }
        let placeholder = AdjacentEdge {
            next_node: 0,
            edge_index: 0,
            edge_cost: 0.0,
            order: 0,
            rank: 0,
        };
        let mut arcs = vec![placeholder; first_out[node_count]];
        let mut next_slot = first_out.clone();
        let mut sequence = 0usize;
        let mut place = |from: usize, arc: AdjacentEdge| {
            arcs[next_slot[from]] = arc;
            next_slot[from] += 1;
        };
        for (edge_index, edge) in edges.iter().enumerate() {
            if !allowed(edge_index) {
                continue;
            }
            place(
                edge.from,
                AdjacentEdge {
                    next_node: edge.to,
                    edge_index,
                    edge_cost: edge.cost,
                    order: sequence,
                    rank: rank(edge_index),
                },
            );
            sequence += 1;
            if !directed {
                place(
                    edge.to,
                    AdjacentEdge {
                        next_node: edge.from,
                        edge_index,
                        edge_cost: edge.cost,
                        order: sequence,
                        rank: rank(edge_index),
                    },
                );
                sequence += 1;
            }
        }

        Self {
            edges,
            first_out,
            arcs,
        }
    }

    /// Which arcs, in adjacency order, are on links with residual capacity
    /// left. A search reads this in the order it visits arcs, rather than
    /// looking up each arc's link capacity at scattered positions.
    fn open_arcs(&self, residual_capacity: &[f64]) -> Vec<bool> {
        self.arcs
            .iter()
            .map(|arc| residual_capacity[arc.edge_index] > CAPACITY_EPSILON)
            .collect()
    }

    fn node_count(&self) -> usize {
        self.first_out.len() - 1
    }

    #[cfg(test)]
    fn shortest_path(
        &self,
        origin: usize,
        destination: usize,
        residual_capacity: Option<&[f64]>,
    ) -> Option<(Vec<usize>, f64)> {
        if origin == destination {
            return Some((Vec::new(), 0.0));
        }
        if origin >= self.node_count() || destination >= self.node_count() {
            return None;
        }
        let mut buffers = SearchBuffers::new(self.node_count());
        let open_arcs = residual_capacity.map(|capacity| self.open_arcs(capacity));
        self.search(origin, &[destination], open_arcs.as_deref(), &mut buffers);
        let cost = buffers.best_cost[destination];
        cost.is_finite().then(|| {
            (
                self.reconstruct_path(&buffers.prev_edge, origin, destination),
                cost,
            )
        })
    }

    /// Dijkstra's search from `origin` into `buffers`, over the arcs marked
    /// open in `open_arcs` (see [`Self::open_arcs`]), or all arcs.
    ///
    /// With `targets`, the search stops once every target is settled; the
    /// costs and predecessors of the targets, and of the nodes on their
    /// paths, are then final. With no targets it settles every reachable
    /// node.
    ///
    /// Of two ways into a node that cost the same (to within
    /// `CAPACITY_EPSILON`), the one over the link of lower rank wins (see
    /// [`Self::new_with_filter`]). With positive link costs every such way
    /// is found before the node is settled, so the paths do not depend on
    /// the order of the search, and a search finds the same paths whether
    /// or not it stops early.
    fn search(
        &self,
        origin: usize,
        targets: &[usize],
        open_arcs: Option<&[bool]>,
        buffers: &mut SearchBuffers,
    ) {
        buffers.reset();
        let node_count = self.node_count();
        if origin >= node_count {
            return;
        }
        let mut remaining = 0usize;
        for target in targets {
            if *target < node_count && !buffers.is_target[*target] {
                buffers.is_target[*target] = true;
                remaining += 1;
            }
        }
        let stop_early = !targets.is_empty();

        buffers.best_cost[origin] = 0.0;
        buffers.touched.push(origin);
        buffers.heap.push(QueueState {
            cost: 0.0,
            order: 0,
            node: origin,
        });
        let mut counter = 1usize;

        while let Some(state) = buffers.heap.pop() {
            if buffers.settled[state.node]
                || state.cost > buffers.best_cost[state.node] + CAPACITY_EPSILON
            {
                continue;
            }
            buffers.settled[state.node] = true;
            if buffers.is_target[state.node] {
                buffers.is_target[state.node] = false;
                remaining -= 1;
                if stop_early && remaining == 0 {
                    break;
                }
            }

            let arcs = self.first_out[state.node]..self.first_out[state.node + 1];
            for (arc, adjacent) in arcs.clone().zip(&self.arcs[arcs]) {
                if open_arcs.is_some_and(|open| !open[arc]) {
                    continue;
                }

                let next_cost = state.cost + adjacent.edge_cost;
                let next = adjacent.next_node;
                if next_cost + CAPACITY_EPSILON < buffers.best_cost[next] {
                    if buffers.best_cost[next].is_infinite() {
                        buffers.touched.push(next);
                    }
                    buffers.best_cost[next] = next_cost;
                    buffers.prev_edge[next] = Some(adjacent.edge_index);
                    buffers.prev_rank[next] = adjacent.rank;
                    buffers.heap.push(QueueState {
                        cost: next_cost,
                        order: adjacent.order + counter,
                        node: next,
                    });
                    counter += 1;
                } else if !buffers.settled[next]
                    && next_cost <= buffers.best_cost[next] + CAPACITY_EPSILON
                    && adjacent.rank < buffers.prev_rank[next]
                {
                    // An equal-cost way in over a lower-ranked link.
                    buffers.prev_edge[next] = Some(adjacent.edge_index);
                    buffers.prev_rank[next] = adjacent.rank;
                }
            }
        }

        // Targets left unsettled are unreachable; clear their marks for the
        // next search.
        for target in targets {
            if *target < node_count {
                buffers.is_target[*target] = false;
            }
        }
    }

    #[cfg(test)]
    /// Least cost from `origin` to every node (infinite where unreachable).
    fn costs_from(&self, origin: usize) -> Vec<f64> {
        let mut buffers = SearchBuffers::new(self.node_count());
        self.search(origin, &[], None, &mut buffers);
        buffers.best_cost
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

    fn edge_path_ids(&self, link_path: &[usize]) -> Vec<usize> {
        link_path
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
    link_path: Arc<Vec<usize>>,
    cost: f64,
}

impl Route {
    fn into_od_flow(self, graph: &Graph<'_>) -> OdFlow {
        OdFlow {
            origin: self.origin,
            destination: self.destination,
            flow: self.flow,
            link_path: graph.edge_path_ids(&self.link_path),
            cost: self.cost,
        }
    }
}

#[cfg(test)]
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

/// Least-cost travel time for each `(origin, destination)` pair.
///
/// One search per distinct origin, stopping once that origin's destinations
/// are settled, with origins searched in parallel. Results are in input
/// order; `None` where the destination cannot be reached.
pub fn skim(edges: &[Edge], pairs: &[(usize, usize)], directed: bool) -> Vec<Option<f64>> {
    let graph = Graph::new(edges, directed);
    let mut rows_by_origin: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (row, (origin, _)) in pairs.iter().enumerate() {
        rows_by_origin.entry(*origin).or_default().push(row);
    }
    let groups = rows_by_origin.into_iter().collect::<Vec<_>>();
    let found = groups
        .par_iter()
        .map_init(
            || SearchBuffers::new(graph.node_count()),
            |buffers, (origin, rows)| {
                let destinations = rows.iter().map(|row| pairs[*row].1).collect::<Vec<_>>();
                graph.search(*origin, &destinations, None, buffers);
                destinations
                    .iter()
                    .map(|destination| {
                        buffers
                            .best_cost
                            .get(*destination)
                            .copied()
                            .filter(|cost| cost.is_finite())
                    })
                    .collect::<Vec<_>>()
            },
        )
        .collect::<Vec<_>>();

    let mut costs = vec![None; pairs.len()];
    for ((_, rows), row_costs) in groups.iter().zip(found) {
        for (row, cost) in rows.iter().zip(row_costs) {
            costs[*row] = cost;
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
    /// Route every pending pair afresh in every round, rather than only
    /// those whose path from the last round has lost a link. The results are
    /// the same up to ties between equal-cost paths; this is for checking
    /// that, and for comparing run times.
    pub reroute_all: bool,
    /// Break ties between equal-cost paths by a random order of the links
    /// drawn from this seed, rather than by link position: for testing how
    /// sensitive flows on parallel links are to which path wins.
    pub tie_seed: Option<u64>,
}

impl Default for AllocationOptions {
    fn default() -> Self {
        Self {
            max_rounds: None,
            residual_tolerance: 0.0,
            min_residual_flow: 0.0,
            threads: None,
            reroute_all: false,
            tie_seed: None,
        }
    }
}

/// What one round of capacity-constrained allocation did.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RoundStats {
    /// Round number, from 1.
    pub round: usize,
    /// Origins searched from in this round: those with a pending pair that
    /// has no path yet, or whose path from the last round has lost a link.
    pub origins_searched: usize,
    /// Pending pairs routed afresh in this round; the others kept their path
    /// from the last round.
    pub pairs_routed: usize,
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
            allocate_unconstrained(edges, demands, directed, edge_allowed, options.tie_seed)
        }
    })
}

/// Run `body` on a pool of `threads` threads, or on rayon's global pool (one
/// thread per core) when `threads` is `None`.
pub(crate) fn with_threads<R: Send>(threads: Option<usize>, body: impl FnOnce() -> R + Send) -> R {
    match threads.map(|n| ThreadPoolBuilder::new().num_threads(n.max(1)).build()) {
        Some(Ok(pool)) => pool.install(body),
        // A pool that cannot be built (resource limits) falls back to the
        // global pool rather than failing the allocation.
        _ => body(),
    }
}

#[cfg(test)]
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

#[cfg(test)]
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
    let edge_flow_capacity = max_known_edge_id.map_or(0, |link_id| link_id + 1);
    let current_edge_flows = flow_by_edge(existing_flows, edge_flow_capacity);
    let affected_edges = failed_edges
        .iter()
        .chain(reroute_edges)
        .copied()
        .collect::<Vec<_>>();
    let affected_edge_flags = edge_flags(&affected_edges, max_known_edge_id);
    let affected_flows = existing_flows
        .iter()
        .filter(|flow| {
            flow.link_path
                .iter()
                .any(|link_id| affected_edge_flags.get(*link_id).copied().unwrap_or(false))
        })
        .cloned()
        .collect::<Vec<_>>();
    let initial_costs_by_od = initial_costs_for(&affected_flows, &mean_cost_by_od(existing_flows));

    disrupt_with_preprocessed(
        edges,
        &affected_flows,
        &current_edge_flows,
        &initial_costs_by_od,
        failed_edges,
        capacity_constrained,
        directed,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn disrupt_with_preprocessed(
    edges: &[Edge],
    affected_flows: &[OdFlow],
    current_edge_flows: &[f64],
    initial_costs_by_od: &[(usize, usize, f64)],
    failed_edges: &[usize],
    capacity_constrained: bool,
    directed: bool,
    tie_seed: Option<u64>,
) -> DisruptionOutput {
    let max_known_edge_id = [
        max_edge_id_in_paths(
            edges,
            affected_flows.iter().map(|flow| flow.link_path.as_slice()),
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
            isolated_reasons: Vec::new(),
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
        &AllocationOptions {
            tie_seed,
            ..AllocationOptions::default()
        },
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
        isolated_reasons: allocation.unassigned_reasons,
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

/// Least-cost paths from one origin to each of `destinations`, from one
/// search that stops once every destination is settled. Returns, in input
/// order, the path and cost for each destination, or `None` where it cannot
/// be reached. Repeated destinations share one path.
fn paths_from_origin(
    graph: &Graph<'_>,
    origin: usize,
    destinations: &[usize],
    open_arcs: Option<&[bool]>,
    buffers: &mut SearchBuffers,
) -> Vec<SharedPath> {
    graph.search(origin, destinations, open_arcs, buffers);
    let mut cache: HashMap<usize, SharedPath> = HashMap::new();
    destinations
        .iter()
        .map(|&destination| {
            cache
                .entry(destination)
                .or_insert_with(|| {
                    let cost = *buffers.best_cost.get(destination)?;
                    cost.is_finite().then(|| {
                        let path = graph.reconstruct_path(&buffers.prev_edge, origin, destination);
                        (Arc::new(path), cost)
                    })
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
    tie_seed: Option<u64>,
) -> AllocationOutput {
    let graph = Graph::new_with_filter(edges, directed, edge_allowed, tie_seed);
    let groups = group_by_origin(demands.iter().collect(), |demand| demand.origin);

    // One search per origin, in parallel; collecting keeps origin order, so
    // the output does not depend on the number of threads.
    let per_origin = groups
        .par_iter()
        .map_init(
            || SearchBuffers::new(graph.node_count()),
            |buffers, (origin, origin_demands)| {
                let destinations = origin_demands
                    .iter()
                    .map(|demand| demand.destination)
                    .collect::<Vec<_>>();
                let paths = paths_from_origin(&graph, *origin, &destinations, None, buffers);
                let mut od_flows = Vec::new();
                let mut unassigned = Vec::new();
                for (demand, path) in origin_demands.iter().zip(paths) {
                    match path {
                        Some((link_path, cost)) => od_flows.push(OdFlow {
                            origin: demand.origin,
                            destination: demand.destination,
                            flow: demand.flow,
                            link_path: graph.edge_path_ids(&link_path),
                            cost,
                        }),
                        None => unassigned.push((*demand).clone()),
                    }
                }
                (od_flows, unassigned)
            },
        )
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
        unassigned_reasons: vec![UnassignedReason::NoPath; unassigned_od.len()],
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
    /// The path the pair was routed on last round, if any. It is still a
    /// least-cost path while none of its links has filled: filling a link
    /// takes it out of the search, which cannot make any other path
    /// cheaper.
    path: SharedPath,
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
    let graph = Graph::new_with_filter(edges, directed, edge_allowed, options.tie_seed);
    let mut residual_capacity = initial_residual_capacity(edges);
    let mut pending = demands
        .iter()
        .map(|demand| Pending {
            demand: demand.clone(),
            original: demand.flow,
            path: None,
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
                unassigned_rows.push((item.demand, UnassignedReason::MaxRounds));
            }
            break;
        }
        let started = Instant::now();
        let mut stats = RoundStats {
            round: report.rounds.len() + 1,
            pairs_pending: pending.len(),
            flow_pending: pending
                .iter()
                .fold(0.0, |total, item| total + item.demand.flow),
            ..RoundStats::default()
        };

        // A pair keeps last round's path while none of its links has
        // filled; the rest are routed afresh, with one search per origin.
        let mut to_search: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (index, item) in pending.iter().enumerate() {
            let path_lost_a_link = match &item.path {
                Some((path, _)) => path
                    .iter()
                    .any(|edge_index| residual_capacity[*edge_index] <= CAPACITY_EPSILON),
                None => true,
            };
            if path_lost_a_link || options.reroute_all {
                to_search.entry(item.demand.origin).or_default().push(index);
            }
        }
        stats.origins_searched = to_search.len();
        stats.pairs_routed = to_search.values().map(Vec::len).sum();
        let groups = to_search.into_iter().collect::<Vec<_>>();
        let open_arcs = graph.open_arcs(&residual_capacity);
        let pending_ref = &pending;
        let found = groups
            .par_iter()
            .map_init(
                || SearchBuffers::new(graph.node_count()),
                |buffers, (origin, indices)| {
                    let destinations = indices
                        .iter()
                        .map(|index| pending_ref[*index].demand.destination)
                        .collect::<Vec<_>>();
                    paths_from_origin(&graph, *origin, &destinations, Some(&open_arcs), buffers)
                },
            )
            .collect::<Vec<_>>();
        for ((_, indices), paths) in groups.iter().zip(found) {
            for (index, path) in indices.iter().zip(paths) {
                pending[*index].path = path;
            }
        }

        let mut routed = Vec::new();
        for item in pending {
            match item.path.clone() {
                Some((link_path, cost)) => routed.push((item, link_path, cost)),
                // No path with capacity left; whether there is one at all is
                // settled below.
                None => unassigned_rows.push((item.demand, UnassignedReason::Capacity)),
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
        for (item, link_path, _) in &routed {
            for edge_index in link_path.iter() {
                requested_by_edge[*edge_index] += item.demand.flow;
            }
        }

        let mut loaded_by_edge = vec![0.0; edges.len()];
        let mut next_pending = Vec::new();
        for (item, link_path, cost) in routed {
            let requested_flow = item.demand.flow;
            let mut assigned_flow = requested_flow;
            for edge_index in link_path.iter() {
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
            for edge_index in link_path.iter() {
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
                    .find(|row| allocated_rows[**row].link_path == link_path)
                {
                    Some(row) => allocated_rows[*row].flow += assigned_flow,
                    None => {
                        rows.push(allocated_rows.len());
                        allocated_rows.push(Route {
                            origin: item.demand.origin,
                            destination: item.demand.destination,
                            flow: assigned_flow,
                            link_path: Arc::clone(&link_path),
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
                    path: Some((link_path, cost)),
                });
            } else if residual_flow > CAPACITY_EPSILON {
                report.flow_below_tolerance += residual_flow;
                unassigned_rows.push((
                    Demand {
                        flow: residual_flow,
                        ..item.demand
                    },
                    UnassignedReason::Tolerance,
                ));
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
                unassigned_rows.push((item.demand, UnassignedReason::Stopped));
            }
            break;
        }

        if loaded_this_round <= CAPACITY_EPSILON {
            unassigned_rows.extend(
                next_pending
                    .into_iter()
                    .map(|item| (item.demand, UnassignedReason::Capacity)),
            );
            break;
        }
        pending = next_pending;
    }

    let od_flows = allocated_rows
        .into_iter()
        .map(|route| route.into_od_flow(&graph))
        .collect::<Vec<_>>();

    mark_unreachable(&graph, &mut unassigned_rows);
    let (unassigned_od, unassigned_reasons) = aggregate_unassigned(unassigned_rows);
    AllocationOutput {
        network_flows: network_flows_from_edges_and_od_flows(edges, &od_flows),
        od_flows,
        unassigned_od,
        unassigned_reasons,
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
    let edge_flow_capacity = max_edge_id(edges, od_flows).map_or(0, |link_id| link_id + 1);
    let flow_by_edge = flow_by_edge(od_flows, edge_flow_capacity);
    edges
        .iter()
        .map(|edge| EdgeFlow {
            link_id: edge.id,
            from_node: edge.from,
            to_node: edge.to,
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
            link_id: edge.id,
            from_node: edge.from,
            to_node: edge.to,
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
        affected_flows.iter().map(|flow| flow.link_path.as_slice()),
    )
    .map_or(0, |link_id| link_id + 1)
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
        for link_id in &od_flow.link_path {
            if let Some(flow) = edge_flows.get_mut(*link_id) {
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

/// Relabel as [`UnassignedReason::NoPath`] the capacity-blocked rows whose
/// destination cannot be reached even ignoring capacity.
fn mark_unreachable(graph: &Graph<'_>, rows: &mut [(Demand, UnassignedReason)]) {
    let mut by_origin: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (index, (demand, reason)) in rows.iter().enumerate() {
        if *reason == UnassignedReason::Capacity {
            by_origin.entry(demand.origin).or_default().push(index);
        }
    }
    let groups = by_origin.into_iter().collect::<Vec<_>>();
    let reachable = groups
        .par_iter()
        .map_init(
            || SearchBuffers::new(graph.node_count()),
            |buffers, (origin, indices)| {
                let destinations = indices
                    .iter()
                    .map(|index| rows[*index].0.destination)
                    .collect::<Vec<_>>();
                graph.search(*origin, &destinations, None, buffers);
                destinations
                    .iter()
                    .map(|destination| {
                        *origin == *destination
                            || buffers
                                .best_cost
                                .get(*destination)
                                .is_some_and(|cost| cost.is_finite())
                    })
                    .collect::<Vec<_>>()
            },
        )
        .collect::<Vec<_>>();
    for ((_, indices), reachable) in groups.iter().zip(reachable) {
        for (index, reachable) in indices.iter().zip(reachable) {
            if !reachable {
                rows[*index].1 = UnassignedReason::NoPath;
            }
        }
    }
}

/// Unassigned demand summed per OD pair and reason, sorted by both.
fn aggregate_unassigned(
    mut rows: Vec<(Demand, UnassignedReason)>,
) -> (Vec<Demand>, Vec<UnassignedReason>) {
    rows.sort_by_key(|(demand, reason)| (demand.origin, demand.destination, *reason));
    let mut demands: Vec<Demand> = Vec::new();
    let mut reasons: Vec<UnassignedReason> = Vec::new();
    for (demand, reason) in rows {
        if let (Some(last), Some(last_reason)) = (demands.last_mut(), reasons.last()) {
            if last.origin == demand.origin
                && last.destination == demand.destination
                && *last_reason == reason
            {
                last.flow += demand.flow;
                continue;
            }
        }
        demands.push(demand);
        reasons.push(reason);
    }
    (demands, reasons)
}

/// Each OD pair's mean path cost per trip, weighted by the flow on each of
/// its paths. A pair whose paths carry no flow gets the plain mean.
pub fn mean_cost_by_od(flows: &[OdFlow]) -> HashMap<(usize, usize), f64> {
    // (sum of flow x cost, sum of flow, sum of cost, paths)
    let mut sums: HashMap<(usize, usize), (f64, f64, f64, usize)> = HashMap::new();
    for flow in flows {
        let entry = sums
            .entry((flow.origin, flow.destination))
            .or_insert((0.0, 0.0, 0.0, 0));
        entry.0 += flow.flow * flow.cost;
        entry.1 += flow.flow;
        entry.2 += flow.cost;
        entry.3 += 1;
    }
    sums.into_iter()
        .map(|(pair, (flow_cost, flow, cost, paths))| {
            let mean = if flow > 0.0 {
                flow_cost / flow
            } else {
                cost / paths as f64
            };
            (pair, mean)
        })
        .collect()
}

/// Initial costs, sorted by OD pair, for the pairs of `affected` flows: each
/// pair's mean baseline cost from `mean_costs`.
pub fn initial_costs_for(
    affected: &[OdFlow],
    mean_costs: &HashMap<(usize, usize), f64>,
) -> Vec<(usize, usize, f64)> {
    let pairs = affected
        .iter()
        .map(|flow| (flow.origin, flow.destination))
        .collect::<std::collections::BTreeSet<_>>();
    pairs
        .into_iter()
        .map(|(origin, destination)| {
            let cost = mean_costs
                .get(&(origin, destination))
                .copied()
                .unwrap_or(f64::NAN);
            (origin, destination, cost)
        })
        .collect()
}

/// Losses per rerouted OD pair. `initial_cost` is the pair's mean baseline
/// cost per trip and `disrupted_cost` the flow-weighted mean cost of its new
/// paths, so `rerouting_loss`, `flow x (disrupted_cost - initial_cost)`, is
/// the extra cost summed over the pair's rerouted trips.
pub(crate) fn losses_from_initial_costs(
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

    let mean_disrupted = mean_cost_by_od(disrupted);
    let mut flow_by_od: BTreeMap<(usize, usize), f64> = BTreeMap::new();
    for flow in disrupted {
        *flow_by_od
            .entry((flow.origin, flow.destination))
            .or_insert(0.0) += flow.flow;
    }

    let mut losses = Vec::with_capacity(flow_by_od.len());
    for ((origin, destination), flow) in flow_by_od {
        let initial_cost = lookup_cost(initial_costs.as_ref(), origin, destination);
        let disrupted_cost = mean_disrupted[&(origin, destination)];
        losses.push(Loss {
            origin,
            destination,
            flow,
            initial_cost,
            disrupted_cost,
            rerouting_loss: flow * (disrupted_cost - initial_cost),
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
        .map_or(0, |link_id| link_id + 1);
    let mut flags = vec![false; edge_count];
    for link_id in edge_ids {
        if let Some(flag) = flags.get_mut(*link_id) {
            *flag = true;
        }
    }
    flags
}

/// A random order of `0..n` from `seed`: element `i` is item `i`'s rank.
/// SplitMix64 drives a Fisher-Yates shuffle, so the order is the same on
/// every platform and needs no random number crate.
fn shuffled(n: usize, seed: u64) -> Vec<usize> {
    let mut state = seed;
    let mut next = || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let mut order = (0..n).collect::<Vec<_>>();
    for i in (1..n).rev() {
        let j = (next() % (i as u64 + 1)) as usize;
        order.swap(i, j);
    }
    order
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
                .flat_map(|od_flow| od_flow.link_path.iter().copied()),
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

    /// A -> D two ways at equal cost: A-B-D, whose last link comes later
    /// in the input, and A-C-D. The search reaches B first, so taking the
    /// first way found would pick A-B-D; the lower-ranked last link wins.
    fn tied_routes() -> Vec<Edge> {
        vec![
            edge(0, 1, 0, 1.0, None), // A -> B
            edge(0, 2, 1, 1.0, None), // A -> C
            edge(2, 3, 2, 1.0, None), // C -> D
            edge(1, 3, 3, 1.0, None), // B -> D
        ]
    }

    fn tied_path(tie_seed: Option<u64>) -> Vec<usize> {
        let edges = tied_routes();
        let options = AllocationOptions {
            tie_seed,
            ..AllocationOptions::default()
        };
        let demand = [Demand {
            origin: 0,
            destination: 3,
            flow: 1.0,
        }];
        let output = allocate_with_options(&edges, &demand, false, true, &options, None);
        output.od_flows[0].link_path.clone()
    }

    #[test]
    fn ties_go_to_the_lower_link_position() {
        // C -> D (position 2) beats B -> D (position 3).
        assert_eq!(tied_path(None), vec![1, 2]);
    }

    #[test]
    fn tie_seed_picks_a_tied_path_reproducibly() {
        let paths = (0..32)
            .map(|seed| tied_path(Some(seed)))
            .collect::<Vec<_>>();
        // Each seed gives one of the two tied paths, the same every time.
        assert!(paths
            .iter()
            .all(|path| *path == vec![1, 2] || *path == vec![0, 3]));
        assert!(paths.contains(&vec![0, 3]) && paths.contains(&vec![1, 2]));
        assert_eq!(tied_path(Some(7)), tied_path(Some(7)));
    }

    #[test]
    fn shuffled_is_a_permutation() {
        let mut order = shuffled(100, 42);
        assert_ne!(order, (0..100).collect::<Vec<_>>());
        order.sort_unstable();
        assert_eq!(order, (0..100).collect::<Vec<_>>());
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
            link_path: vec![0, 1],
            cost: 2.0,
        }];

        let result = disrupt(&edges, &existing, &[0], true, true);

        assert_eq!(result.rerouted_flows[0].link_path, vec![2]);
        assert_eq!(result.rerouted_flows[0].cost, 5.0);
        assert!(result.isolated_od.is_empty());
        assert_eq!(result.losses[0].rerouting_loss, 30.0); // 10 trips, 3 more each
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
            link_path: vec![0, 1],
            cost: 2.0,
        }];

        let result = disrupt_with_reroute_edges(&edges, &existing, &[], &[1], true, true);
        assert_eq!(result.rerouted_flows[0].link_path, vec![2]);
        assert_eq!(result.losses[0].initial_cost, 2.0);
        assert_eq!(result.losses[0].rerouting_loss, 30.0); // 10 trips, 3 more each

        // A reroute edge is not removed: it is still used when cheapest.
        let edges = vec![
            edge(0, 1, 0, 1.0, Some(100.0)),
            edge(1, 2, 1, 3.0, Some(100.0)),
            edge(0, 2, 2, 5.0, Some(100.0)),
        ];
        let result = disrupt_with_reroute_edges(&edges, &existing, &[], &[1], true, true);
        assert_eq!(result.rerouted_flows[0].link_path, vec![0, 1]);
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
            link_path: vec![0, 1],
            cost: 2.0,
        }];

        let result = disrupt(&edges, &existing, &[0], true, true);

        assert!(result.rerouted_flows.is_empty());
        assert_eq!(result.isolated_od[0].flow, 10.0);
    }

    /// A grid with distinct pseudo-random costs (so no two paths tie) and
    /// tight capacities, and demand between random nodes.
    fn tight_grid(size: usize) -> (Vec<Edge>, Vec<Demand>) {
        let mut state = 12345u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut edges = Vec::new();
        let mut add = |from: usize, to: usize, next: &mut dyn FnMut() -> f64| {
            let id = edges.len();
            edges.push(edge(from, to, id, 1.0 + next(), Some(5.0 + 20.0 * next())));
        };
        for row in 0..size {
            for column in 0..size {
                let node = row * size + column;
                if column + 1 < size {
                    add(node, node + 1, &mut next);
                    add(node + 1, node, &mut next);
                }
                if row + 1 < size {
                    add(node, node + size, &mut next);
                    add(node + size, node, &mut next);
                }
            }
        }
        let nodes = size * size;
        let mut demands = Vec::new();
        for _ in 0..300 {
            let origin = (next() * nodes as f64) as usize;
            let destination = (next() * nodes as f64) as usize;
            if origin != destination {
                demands.push(Demand {
                    origin,
                    destination,
                    flow: 1.0 + 4.0 * next(),
                });
            }
        }
        (edges, demands)
    }

    fn flows_by_link(output: &AllocationOutput) -> Vec<f64> {
        output.network_flows.iter().map(|flow| flow.flow).collect()
    }

    #[test]
    fn reusing_paths_matches_rerouting_every_pair() {
        let (edges, demands) = tight_grid(15);
        let reuse = allocate_with_options(
            &edges,
            &demands,
            true,
            true,
            &AllocationOptions::default(),
            None,
        );
        let reroute_all = allocate_with_options(
            &edges,
            &demands,
            true,
            true,
            &AllocationOptions {
                reroute_all: true,
                ..AllocationOptions::default()
            },
            None,
        );
        assert!(reuse.report.rounds.len() > 5);
        assert_eq!(reuse.report.rounds.len(), reroute_all.report.rounds.len());
        // Later rounds reroute only some of the pending pairs.
        assert!(reuse
            .report
            .rounds
            .iter()
            .skip(1)
            .any(|round| round.pairs_routed < round.pairs_pending));
        for (a, b) in flows_by_link(&reuse)
            .iter()
            .zip(flows_by_link(&reroute_all))
        {
            assert!((a - b).abs() < 1e-9, "{a} != {b}");
        }
        let unassigned = |output: &AllocationOutput| -> f64 {
            output.unassigned_od.iter().map(|demand| demand.flow).sum()
        };
        assert!((unassigned(&reuse) - unassigned(&reroute_all)).abs() < 1e-9);
    }

    #[test]
    fn allocation_does_not_depend_on_threads() {
        let (edges, demands) = tight_grid(15);
        let run = |threads| {
            allocate_with_options(
                &edges,
                &demands,
                true,
                true,
                &AllocationOptions {
                    threads: Some(threads),
                    ..AllocationOptions::default()
                },
                None,
            )
        };
        let one = run(1);
        let three = run(3);
        assert_eq!(one.od_flows, three.od_flows);
        assert_eq!(one.network_flows, three.network_flows);
        assert_eq!(one.unassigned_od, three.unassigned_od);
    }

    #[test]
    fn early_stopping_search_matches_full_search() {
        let (edges, _) = tight_grid(12);
        let graph = Graph::new(&edges, true);
        let full = graph.costs_from(5);
        let mut buffers = SearchBuffers::new(graph.node_count());
        for targets in [vec![6], vec![143, 7, 70], vec![5]] {
            graph.search(5, &targets, None, &mut buffers);
            for target in &targets {
                assert_eq!(buffers.best_cost[*target], full[*target]);
                let path = graph.reconstruct_path(&buffers.prev_edge, 5, *target);
                let cost: f64 = path.iter().map(|index| edges[*index].cost).sum();
                assert!((cost - full[*target]).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn loss_compares_with_the_pairs_mean_baseline_cost() {
        // The pair 0 -> 1 has 6 trips on link 0 (cost 2) and 4 on links 1-2
        // (cost 4): a mean of 2.8 per trip. Failing link 1 moves the 4 trips
        // to links 3-4 (cost 7), as link 0 is full.
        let edges = vec![
            edge(0, 1, 0, 2.0, Some(6.0)),
            edge(0, 2, 1, 2.0, Some(100.0)),
            edge(2, 1, 2, 2.0, Some(100.0)),
            edge(0, 3, 3, 3.0, Some(100.0)),
            edge(3, 1, 4, 4.0, Some(100.0)),
        ];
        let existing = vec![
            OdFlow {
                origin: 0,
                destination: 1,
                flow: 6.0,
                link_path: vec![0],
                cost: 2.0,
            },
            OdFlow {
                origin: 0,
                destination: 1,
                flow: 4.0,
                link_path: vec![1, 2],
                cost: 4.0,
            },
        ];
        let result = disrupt(&edges, &existing, &[1], true, true);
        let loss = &result.losses[0];
        assert_eq!(loss.flow, 4.0);
        assert!((loss.initial_cost - 2.8).abs() < 1e-12);
        assert_eq!(loss.disrupted_cost, 7.0);
        assert!((loss.rerouting_loss - 4.0 * (7.0 - 2.8)).abs() < 1e-12);
    }
}
