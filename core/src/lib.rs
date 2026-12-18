pub mod arrow_ffi;
pub mod core;

use std::sync::Mutex;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyDict, PyModule};

#[pyfunction]
fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// A network parsed once and reused across calls.
///
/// Every free function below parses its link table, interns ids and rebuilds
/// the graph from scratch. That is most of the cost of a call, and callers
/// that loop over origins or scenarios pay it every time round. This holds
/// the parsed form so the loop pays once.
#[pyclass(name = "PreparedNetwork", module = "transport_flow_model._core")]
struct PyPreparedNetwork {
    inner: arrow_ffi::PreparedNetwork,
}

#[pymethods]
impl PyPreparedNetwork {
    #[new]
    fn new(network: &Bound<'_, PyAny>) -> PyResult<Self> {
        let inner = arrow_ffi::prepare_network_ffi(network).map_err(PyValueError::new_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn n_links(&self) -> usize {
        self.inner.n_links()
    }

    #[getter]
    fn n_nodes(&self) -> usize {
        self.inner.n_nodes()
    }

    /// Replace every link's cost, in network link order.
    fn set_costs(&mut self, costs: Vec<f64>) -> PyResult<()> {
        self.inner.set_costs(&costs).map_err(PyValueError::new_err)
    }

    /// Allocate OD demand; see `transport_flow_model.core.allocate`.
    ///
    /// The shortest-path searches run without the GIL, on `threads` threads.
    /// `progress`, if given, is called with a dict of round statistics after
    /// each round of capacity-constrained allocation. Ctrl-C, or an exception
    /// raised by `progress`, stops the allocation after the current round
    /// and is raised here. Without `include_paths`, `od_flows` has empty
    /// `edge_path` lists.
    #[pyo3(signature = (
        od,
        capacity_constrained,
        directed,
        max_rounds=None,
        residual_tolerance=0.0,
        min_residual_flow=0.0,
        threads=None,
        progress=None,
        include_paths=true,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn allocate<'py>(
        &mut self,
        py: Python<'py>,
        od: &Bound<'py, PyAny>,
        capacity_constrained: bool,
        directed: bool,
        max_rounds: Option<usize>,
        residual_tolerance: f64,
        min_residual_flow: f64,
        threads: Option<usize>,
        progress: Option<Py<PyAny>>,
        include_paths: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        if !(0.0..1.0).contains(&residual_tolerance) {
            return Err(PyValueError::new_err(format!(
                "residual_tolerance must be at least 0 and less than 1, got {residual_tolerance}"
            )));
        }
        if !(min_residual_flow.is_finite() && min_residual_flow >= 0.0) {
            return Err(PyValueError::new_err(format!(
                "min_residual_flow must be finite and at least 0, got {min_residual_flow}"
            )));
        }
        if threads == Some(0) {
            return Err(PyValueError::new_err("threads must be at least 1"));
        }
        let options = core::AllocationOptions {
            max_rounds,
            residual_tolerance,
            min_residual_flow,
            threads,
            reroute_all: false,
        };

        // The first error from the progress callback (or a pending signal),
        // raised once the allocation has stopped.
        let callback_error: Mutex<Option<PyErr>> = Mutex::new(None);
        let on_round = |stats: &core::RoundStats| -> bool {
            Python::attach(|py| {
                let outcome = py.check_signals().and_then(|()| match &progress {
                    Some(callback) => {
                        let stats = round_stats_dict(py, stats)?;
                        callback.call1(py, (stats,)).map(|_| ())
                    }
                    None => Ok(()),
                });
                match outcome {
                    Ok(()) => true,
                    Err(error) => {
                        callback_error
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner())
                            .get_or_insert(error);
                        false
                    }
                }
            })
        };

        let (od_flows, network_flows, unassigned_od, report) = self
            .inner
            .scoped(|network| {
                let demands = arrow_ffi::prepare_demands_ffi(od, network)?;
                let edges = &network.edges;
                let mut output = py.detach(|| {
                    core::allocate_with_options(
                        edges,
                        &demands.demands,
                        capacity_constrained,
                        directed,
                        &options,
                        Some(&on_round),
                    )
                });
                if !include_paths {
                    // Link flows are already summed; the per-pair path lists
                    // are often the bulk of the output.
                    for flow in &mut output.od_flows {
                        flow.edge_path = Vec::new();
                    }
                }
                let (od_flows, network_flows, unassigned_od) =
                    arrow_ffi::allocation_to_ffi(py, &output, network)?;
                Ok((od_flows, network_flows, unassigned_od, output.report))
            })
            .map_err(PyValueError::new_err)?;
        if let Some(error) = callback_error
            .into_inner()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
        {
            return Err(error);
        }

        let result = PyDict::new(py);
        result.set_item("od_flows", od_flows)?;
        result.set_item("network_flows", network_flows)?;
        result.set_item("unassigned_od", unassigned_od)?;
        result.set_item("report", report_dict(py, &report)?)?;
        Ok(result)
    }

    fn skim<'py>(
        &mut self,
        py: Python<'py>,
        od_pairs: &Bound<'py, PyAny>,
        directed: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.inner
            .scoped(|network| {
                let pairs = arrow_ffi::prepare_skim_pairs_ffi(od_pairs, network)?;
                let costs = core::skim(&network.edges, &pairs, directed);
                arrow_ffi::skim_to_ffi(py, &pairs, &costs, network)
            })
            .map_err(PyValueError::new_err)
    }
}

/// A network and a baseline path set, both parsed once, for scenario loops.
///
/// Reading the path table dominates a scenario's cost and none of it depends
/// on which links fail, so a run over many scenarios should parse it once.
#[pyclass(name = "PreparedDisruption", module = "transport_flow_model._core")]
struct PyPreparedDisruption {
    network: arrow_ffi::PreparedNetwork,
    paths: arrow_ffi::PreparedOdPaths,
}

#[pymethods]
impl PyPreparedDisruption {
    #[new]
    fn new(network: &Bound<'_, PyAny>, od_flows: &Bound<'_, PyAny>) -> PyResult<Self> {
        let mut network = arrow_ffi::prepare_network_ffi(network).map_err(PyValueError::new_err)?;
        let paths = arrow_ffi::prepare_od_paths_ffi(od_flows, &mut network)
            .map_err(PyValueError::new_err)?;
        Ok(Self { network, paths })
    }

    /// Reroute the baseline flows that use any of `failed_edges` or
    /// `reroute_edges`.
    ///
    /// Failed links are removed from the network for the rerouting. Reroute
    /// links (for example, links whose cost changed) release the flows that
    /// use them but stay available to the rerouting.
    ///
    /// `costs`, if given, replaces every link's cost (in network link order)
    /// for this scenario only; the prepared network keeps its own costs.
    #[pyo3(signature = (failed_edges, capacity_constrained, directed, reroute_edges=None, costs=None))]
    fn scenario<'py>(
        &self,
        py: Python<'py>,
        failed_edges: &Bound<'py, PyAny>,
        capacity_constrained: bool,
        directed: bool,
        reroute_edges: Option<&Bound<'py, PyAny>>,
        costs: Option<Vec<f64>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let scenario_edges = match costs {
            Some(costs) => Some(
                self.network
                    .edges_with_costs(&costs)
                    .map_err(PyValueError::new_err)?,
            ),
            None => None,
        };
        let edges = scenario_edges.as_deref().unwrap_or(&self.network.edges);
        let failed_edges = arrow_ffi::decode_failed_edges_ffi(failed_edges, &self.network)
            .map_err(PyValueError::new_err)?;
        let inputs = match reroute_edges {
            Some(reroute_edges) => {
                let reroute_edges =
                    arrow_ffi::decode_failed_edges_ffi(reroute_edges, &self.network)
                        .map_err(PyValueError::new_err)?;
                let affected_edges = failed_edges
                    .iter()
                    .chain(&reroute_edges)
                    .copied()
                    .collect::<Vec<_>>();
                self.paths.for_failed_edges(&affected_edges)
            }
            None => self.paths.for_failed_edges(&failed_edges),
        };
        let output = core::disrupt_with_preprocessed(
            edges,
            &inputs.affected_flows,
            self.paths.current_edge_flows(),
            &inputs.initial_costs_by_od,
            &failed_edges,
            capacity_constrained,
            directed,
        );
        let (rerouted_flows, network_flows, isolated_od, losses) =
            arrow_ffi::disruption_to_ffi(py, &output, &self.network)
                .map_err(PyValueError::new_err)?;

        let result = PyDict::new(py);
        result.set_item("rerouted_flows", rerouted_flows)?;
        result.set_item("network_flows", network_flows)?;
        result.set_item("isolated_od", isolated_od)?;
        result.set_item("losses", losses)?;
        Ok(result)
    }
}

fn round_stats_dict<'py>(
    py: Python<'py>,
    stats: &core::RoundStats,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("round", stats.round)?;
    dict.set_item("origins_searched", stats.origins_searched)?;
    dict.set_item("pairs_routed", stats.pairs_routed)?;
    dict.set_item("pairs_pending", stats.pairs_pending)?;
    dict.set_item("flow_pending", stats.flow_pending)?;
    dict.set_item("flow_loaded", stats.flow_loaded)?;
    dict.set_item("links_saturated", stats.links_saturated)?;
    dict.set_item("seconds", stats.seconds)?;
    Ok(dict)
}

fn report_dict<'py>(
    py: Python<'py>,
    report: &core::AllocationReport,
) -> PyResult<Bound<'py, PyDict>> {
    let rounds = report
        .rounds
        .iter()
        .map(|stats| round_stats_dict(py, stats))
        .collect::<PyResult<Vec<_>>>()?;
    let dict = PyDict::new(py);
    dict.set_item("rounds", rounds)?;
    dict.set_item("flow_below_tolerance", report.flow_below_tolerance)?;
    dict.set_item("flow_at_max_rounds", report.flow_at_max_rounds)?;
    dict.set_item("stopped", report.stopped)?;
    Ok(dict)
}

#[pyfunction]
fn allocate_ffi<'py>(
    py: Python<'py>,
    network: &Bound<'py, PyAny>,
    od: &Bound<'py, PyAny>,
    capacity_constrained: bool,
    directed: bool,
) -> PyResult<Bound<'py, PyDict>> {
    PyPreparedNetwork::new(network)?.allocate(
        py,
        od,
        capacity_constrained,
        directed,
        None,
        0.0,
        0.0,
        None,
        None,
        true,
    )
}

#[pyfunction]
fn skim_ffi<'py>(
    py: Python<'py>,
    network: &Bound<'py, PyAny>,
    od_pairs: &Bound<'py, PyAny>,
    directed: bool,
) -> PyResult<Bound<'py, PyAny>> {
    PyPreparedNetwork::new(network)?.skim(py, od_pairs, directed)
}

#[pyfunction]
fn shortest_paths_from_ffi<'py>(
    py: Python<'py>,
    network: &Bound<'py, PyAny>,
    origin: usize,
    directed: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let edges = arrow_ffi::read_network_ffi(network).map_err(PyValueError::new_err)?;
    let paths = core::shortest_paths_from(&edges, origin, directed);
    arrow_ffi::shortest_paths_to_ffi(py, &paths).map_err(PyValueError::new_err)
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(allocate_ffi, m)?)?;
    m.add_function(wrap_pyfunction!(shortest_paths_from_ffi, m)?)?;
    m.add_function(wrap_pyfunction!(skim_ffi, m)?)?;
    m.add_class::<PyPreparedNetwork>()?;
    m.add_class::<PyPreparedDisruption>()?;
    Ok(())
}
