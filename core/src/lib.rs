pub mod arrow_ffi;
pub mod core;
pub mod sweep;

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

    /// Replace every link's existing flow, in network link order.
    fn set_flows(&mut self, flows: Vec<f64>) -> PyResult<()> {
        self.inner.set_flows(&flows).map_err(PyValueError::new_err)
    }

    /// Allocate OD demand; see `transport_flow_model.core.allocate`.
    ///
    /// The shortest-path searches run without the GIL, on `threads` threads.
    /// `progress`, if given, is called with a dict of round statistics after
    /// each round of capacity-constrained allocation. Ctrl-C, or an exception
    /// raised by `progress`, stops the allocation after the current round
    /// and is raised here. Without `include_paths`, `od_flows` has empty
    /// path lists. With `index_paths`, paths are written as
    /// `link_index_path`, lists of link positions in network order, instead
    /// of `link_path` lists of link ids.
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
        index_paths=false,
        tie_seed=None,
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
        index_paths: bool,
        tie_seed: Option<u64>,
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
            tie_seed,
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
                        flow.link_path = Vec::new();
                    }
                }
                network.index_paths = index_paths;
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
    /// Evaluate many scenarios in parallel; see
    /// `transport_flow_model.core.PreparedDisruption.sweep`.
    #[pyo3(signature = (
        scenarios,
        measures,
        capacity_constrained,
        directed,
        reroute_changed=false,
        skip_unaffected=true,
        detail=false,
        detail_paths=true,
        threads=None,
        tie_seed=None,
        affected_baseline=false,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn sweep<'py>(
        &self,
        py: Python<'py>,
        scenarios: Vec<Bound<'py, PyAny>>,
        measures: Vec<Vec<f64>>,
        capacity_constrained: bool,
        directed: bool,
        reroute_changed: bool,
        skip_unaffected: bool,
        detail: bool,
        detail_paths: bool,
        threads: Option<usize>,
        tie_seed: Option<u64>,
        affected_baseline: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        if threads == Some(0) {
            return Err(PyValueError::new_err("threads must be at least 1"));
        }
        let n_links = self.network.edges.len();
        if let Some(measure) = measures.iter().find(|measure| measure.len() != n_links) {
            return Err(PyValueError::new_err(format!(
                "each measure needs one value per link ({n_links}), got {}",
                measure.len()
            )));
        }
        let scenarios = scenarios
            .iter()
            .map(|scenario| sweep_scenario_from_py(scenario, &self.network, measures.len()))
            .collect::<PyResult<Vec<_>>>()?;
        let settings = sweep::SweepSettings {
            capacity_constrained,
            directed,
            reroute_changed,
            skip_unaffected,
            detail,
            detail_paths,
            threads,
            tie_seed,
            affected_baseline,
        };
        let network = &self.network;
        let paths = &self.paths;
        let outcomes =
            py.detach(|| sweep::sweep(&network.edges, paths, &scenarios, &measures, &settings));

        let summary = PyDict::new(py);
        let column = |name: &str, values: Vec<f64>| summary.set_item(name, values);
        summary.set_item(
            "evaluated",
            outcomes
                .iter()
                .map(|(s, _)| s.evaluated)
                .collect::<Vec<_>>(),
        )?;
        column(
            "affected_flow",
            outcomes.iter().map(|(s, _)| s.affected_flow).collect(),
        )?;
        column(
            "rerouted_flow",
            outcomes.iter().map(|(s, _)| s.rerouted_flow).collect(),
        )?;
        column(
            "isolated_flow",
            outcomes.iter().map(|(s, _)| s.isolated_flow).collect(),
        )?;
        column(
            "repriced_flow",
            outcomes.iter().map(|(s, _)| s.repriced_flow).collect(),
        )?;
        column(
            "rerouting_loss",
            outcomes.iter().map(|(s, _)| s.rerouting_loss).collect(),
        )?;
        let measure_losses = (0..measures.len())
            .map(|index| {
                outcomes
                    .iter()
                    .map(|(s, _)| s.measure_losses[index])
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        summary.set_item("measure_losses", measure_losses)?;

        let result = PyDict::new(py);
        result.set_item("summary", summary)?;
        if detail {
            let details = outcomes
                .iter()
                .map(|(_, detail)| -> PyResult<Bound<'py, PyDict>> {
                    let detail = detail.as_ref().expect("detail was requested");
                    let (rerouted, isolated, losses, repriced) =
                        arrow_ffi::scenario_detail_to_ffi(py, detail, network)
                            .map_err(PyValueError::new_err)?;
                    let tables = PyDict::new(py);
                    tables.set_item("rerouted_flows", rerouted)?;
                    tables.set_item("isolated_od", isolated)?;
                    tables.set_item("losses", losses)?;
                    tables.set_item("repriced", repriced)?;
                    tables.set_item("repriced_rows", detail.repriced_rows.clone())?;
                    let (initial, disrupted): (Vec<Vec<f64>>, Vec<Vec<f64>>) = detail
                        .measure_means
                        .iter()
                        .map(|means| means.iter().copied().unzip())
                        .unzip();
                    tables.set_item("measure_initial", initial)?;
                    tables.set_item("measure_disrupted", disrupted)?;
                    tables.set_item(
                        "link_positions",
                        detail
                            .link_flow_changes
                            .iter()
                            .map(|(index, _)| *index)
                            .collect::<Vec<_>>(),
                    )?;
                    tables.set_item(
                        "link_flow_changes",
                        detail
                            .link_flow_changes
                            .iter()
                            .map(|(_, change)| *change)
                            .collect::<Vec<_>>(),
                    )?;
                    Ok(tables)
                })
                .collect::<PyResult<Vec<_>>>()?;
            result.set_item("details", details)?;
        }
        Ok(result)
    }

    #[new]
    fn new(network: &Bound<'_, PyAny>, od_flows: &Bound<'_, PyAny>) -> PyResult<Self> {
        let mut network = arrow_ffi::prepare_network_ffi(network).map_err(PyValueError::new_err)?;
        let paths = arrow_ffi::prepare_od_paths_ffi(od_flows, &mut network)
            .map_err(PyValueError::new_err)?;
        Ok(Self { network, paths })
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

/// Read one sweep scenario from its Python dict: `failed` link ids, and
/// `cost_edges`/`cost_values` and `measure_edges`/`measure_values` (one list
/// per measure) for changed links. Unknown link ids are ignored.
fn sweep_scenario_from_py(
    scenario: &Bound<'_, PyAny>,
    network: &arrow_ffi::PreparedNetwork,
    n_measures: usize,
) -> PyResult<sweep::SweepScenario> {
    let get = |key: &str| -> PyResult<Option<Bound<'_, PyAny>>> {
        let item = scenario.get_item(key);
        match item {
            Ok(value) if !value.is_none() => Ok(Some(value)),
            Ok(_) => Ok(None),
            Err(error) if error.is_instance_of::<pyo3::exceptions::PyKeyError>(scenario.py()) => {
                Ok(None)
            }
            Err(error) => Err(error),
        }
    };
    let decode = |ids: &Bound<'_, PyAny>| {
        arrow_ffi::decode_edge_ids_ffi(ids, network).map_err(PyValueError::new_err)
    };
    let pairs = |edges: Option<Bound<'_, PyAny>>,
                 values: Option<Bound<'_, PyAny>>|
     -> PyResult<Vec<(usize, f64)>> {
        let (Some(edges), Some(values)) = (edges, values) else {
            return Ok(Vec::new());
        };
        let edges = decode(&edges)?;
        let values: Vec<f64> = values.extract()?;
        if edges.len() != values.len() {
            return Err(PyValueError::new_err(
                "changed link ids and values must have the same length",
            ));
        }
        if let Some(value) = values.iter().find(|value| !value.is_finite()) {
            return Err(PyValueError::new_err(format!(
                "changed link values must be finite, got {value}"
            )));
        }
        Ok(edges
            .into_iter()
            .zip(values)
            .filter_map(|(edge, value)| edge.map(|edge| (edge, value)))
            .collect())
    };

    let failed_edges = match get("failed")? {
        Some(ids) => decode(&ids)?.into_iter().flatten().collect(),
        None => Vec::new(),
    };
    let cost_changes = pairs(get("cost_links")?, get("cost_values")?)?;
    let mut measure_changes = vec![Vec::new(); n_measures];
    if let (Some(edges), Some(values)) = (get("measure_links")?, get("measure_values")?) {
        let edges: Vec<Bound<'_, PyAny>> = edges.extract()?;
        let values: Vec<Bound<'_, PyAny>> = values.extract()?;
        if edges.len() != n_measures || values.len() != n_measures {
            return Err(PyValueError::new_err(
                "measure_links and measure_values need one list per measure",
            ));
        }
        for (index, (edges, values)) in edges.into_iter().zip(values).enumerate() {
            measure_changes[index] = pairs(Some(edges), Some(values))?;
        }
    }
    Ok(sweep::SweepScenario {
        failed_edges,
        cost_changes,
        measure_changes,
    })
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
        false,
        None,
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

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(allocate_ffi, m)?)?;
    m.add_function(wrap_pyfunction!(skim_ffi, m)?)?;
    m.add_class::<PyPreparedNetwork>()?;
    m.add_class::<PyPreparedDisruption>()?;
    Ok(())
}
