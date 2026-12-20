use std::collections::HashMap;
use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, AsArray, Float64Array, GenericStringArray, GenericStringBuilder, Int32Array,
    Int64Array, LargeStringArray, ListArray, OffsetSizeTrait, RecordBatchIterator,
    RecordBatchReader, StringArray, UInt64Array,
};
use arrow::buffer::{NullBuffer, OffsetBuffer};
use arrow::compute::{cast, cast_with_options, CastOptions};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::pyarrow::{FromPyArrow, IntoPyArrow, Table};
use arrow::record_batch::RecordBatch;
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyBool};

use crate::core::{AllocationOutput, Demand, Edge, EdgeFlow, Loss, OdFlow};

/// Which ids match which: any string type matches any other, and integers
/// match integers of the same signedness.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum IdFamily {
    String,
    Signed,
    Unsigned,
}

impl IdFamily {
    fn name(self) -> &'static str {
        match self {
            Self::String => "string",
            Self::Signed => "signed integer",
            Self::Unsigned => "unsigned integer",
        }
    }
}

/// The type of an id column (nodes or links): its family, and the Arrow type
/// it was read as, which outputs are written back in.
#[derive(Clone, Debug, Eq, PartialEq)]
struct IdKind {
    family: IdFamily,
    data_type: DataType,
}

impl IdKind {
    /// The id kind of `data_type`, or `None` for a type ids cannot have.
    fn of(data_type: &DataType) -> Option<Self> {
        let family = match data_type {
            DataType::Utf8 | DataType::LargeUtf8 => IdFamily::String,
            DataType::Int8 | DataType::Int16 | DataType::Int32 | DataType::Int64 => {
                IdFamily::Signed
            }
            DataType::UInt8 | DataType::UInt16 | DataType::UInt32 | DataType::UInt64 => {
                IdFamily::Unsigned
            }
            _ => return None,
        };
        Some(Self {
            family,
            data_type: data_type.clone(),
        })
    }
}

/// An id as the caller wrote it, widened to 64 bits for integers.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
enum ExternalId {
    String(String),
    Signed(i64),
    Unsigned(u64),
}

/// An id column, read once per batch: strings as they are, integers widened
/// to 64 bits.
struct IdColumn {
    kind: IdKind,
    values: IdValues,
}

enum IdValues {
    Utf8(StringArray),
    LargeUtf8(LargeStringArray),
    Signed(Int64Array),
    Unsigned(UInt64Array),
}

impl IdColumn {
    fn new(array: &dyn Array, name: &str) -> Result<Self, String> {
        let kind = IdKind::of(array.data_type()).ok_or_else(|| {
            format!(
                "column {name} has unsupported id type {}; supported id types are string and integer",
                array.data_type()
            )
        })?;
        let values = match kind.family {
            IdFamily::String => match array.as_string_opt::<i32>() {
                Some(values) => IdValues::Utf8(values.clone()),
                None => IdValues::LargeUtf8(array.as_string::<i64>().clone()),
            },
            IdFamily::Signed => {
                IdValues::Signed(cast_to(array, &DataType::Int64)?.as_primitive().clone())
            }
            IdFamily::Unsigned => {
                IdValues::Unsigned(cast_to(array, &DataType::UInt64)?.as_primitive().clone())
            }
        };
        Ok(Self { kind, values })
    }

    fn value(&self, name: &str, row: usize) -> Result<ExternalId, String> {
        let valid = match &self.values {
            IdValues::Utf8(array) => array.is_valid(row),
            IdValues::LargeUtf8(array) => array.is_valid(row),
            IdValues::Signed(array) => array.is_valid(row),
            IdValues::Unsigned(array) => array.is_valid(row),
        };
        if !valid {
            return Err(format!("column {name} cannot contain null id values"));
        }
        Ok(match &self.values {
            IdValues::Utf8(array) => ExternalId::String(array.value(row).to_string()),
            IdValues::LargeUtf8(array) => ExternalId::String(array.value(row).to_string()),
            IdValues::Signed(array) => ExternalId::Signed(array.value(row)),
            IdValues::Unsigned(array) => ExternalId::Unsigned(array.value(row)),
        })
    }
}

/// `array` cast to `data_type` (a no-op when it already is).
fn cast_to(array: &dyn Array, data_type: &DataType) -> Result<ArrayRef, String> {
    cast(array, data_type).map_err(|error| error.to_string())
}

/// A numeric column, cast once per batch to `float64`, so the row loops that
/// build `Edge`, `Demand` and `OdFlow` values read plain floats.
struct NumericColumn(Float64Array);

impl NumericColumn {
    fn new(array: &dyn Array, name: &str) -> Result<Self, String> {
        if !array.data_type().is_numeric() {
            return Err(format!("column {name} must be numeric"));
        }
        Ok(Self(
            cast_to(array, &DataType::Float64)?.as_primitive().clone(),
        ))
    }

    /// Resolve `name` in `batch`, or `None` when the column is absent.
    fn optional(batch: &RecordBatch, name: &str) -> Result<Option<Self>, String> {
        match batch.column_by_name(name) {
            Some(array) => Self::new(array.as_ref(), name).map(Some),
            None => Ok(None),
        }
    }

    /// Resolve `name` in `batch`, erroring when the column is absent.
    fn required(batch: &RecordBatch, name: &str) -> Result<Self, String> {
        Self::new(required_column(batch, name)?.as_ref(), name)
    }

    /// Value at `row`, `None` when null.
    fn get(&self, row: usize) -> Option<f64> {
        self.0.is_valid(row).then(|| self.0.value(row))
    }

    /// Value at `row`; nulls are an error.
    fn value(&self, name: &str, row: usize) -> Result<f64, String> {
        self.get(row)
            .ok_or_else(|| format!("column {name} cannot contain null values"))
    }
}

/// Value at `row` from an optional column, falling back to `default` when the
/// column is absent or the value is null.
fn numeric_or_default(column: Option<&NumericColumn>, row: usize, default: f64) -> f64 {
    optional_numeric(column, row).unwrap_or(default)
}

/// Value at `row` from an optional column, `None` when absent or null.
fn optional_numeric(column: Option<&NumericColumn>, row: usize) -> Option<f64> {
    column.and_then(|column| column.get(row))
}

/// A list column (`List` or `LargeList`), read once per batch: where each
/// row's items start and end in `values`.
struct ListColumn {
    offsets: Vec<usize>,
    values: ArrayRef,
    nulls: Option<NullBuffer>,
}

impl ListColumn {
    fn new(array: &dyn Array, not_a_list: &str) -> Result<Self, String> {
        let (offsets, values, nulls) = if let Some(list) = array.as_list_opt::<i32>() {
            (
                list.offsets()
                    .iter()
                    .map(|offset| *offset as usize)
                    .collect(),
                list.values().clone(),
                list.nulls().cloned(),
            )
        } else if let Some(list) = array.as_list_opt::<i64>() {
            (
                list.offsets()
                    .iter()
                    .map(|offset| *offset as usize)
                    .collect(),
                list.values().clone(),
                list.nulls().cloned(),
            )
        } else {
            return Err(not_a_list.to_string());
        };
        Ok(Self {
            offsets,
            values,
            nulls,
        })
    }

    fn is_null(&self, row: usize) -> bool {
        self.nulls.as_ref().is_some_and(|nulls| nulls.is_null(row))
    }

    /// Positions in `values` of row `row`'s items.
    fn range(&self, row: usize) -> std::ops::Range<usize> {
        self.offsets[row]..self.offsets[row + 1]
    }
}

pub struct PreparedNetwork {
    pub edges: Vec<Edge>,
    edge_ids: Vec<ExternalId>,
    node_ids: Vec<ExternalId>,
    edge_id_to_internal: HashMap<ExternalId, usize>,
    node_id_to_internal: HashMap<ExternalId, usize>,
    edge_kind: IdKind,
    node_kind: IdKind,
    /// Write paths as `link_index_path` (link positions) rather than as
    /// `link_path` (link ids).
    pub index_paths: bool,
}

/// Column holding paths as lists of link positions in network link order.
pub const INDEX_PATH_COLUMN: &str = "link_index_path";

pub struct PreparedDemands {
    pub demands: Vec<Demand>,
}

pub struct DisruptionInputs {
    pub affected_flows: Vec<OdFlow>,
    /// The baseline path row of each of `affected_flows`.
    pub affected_rows: Vec<usize>,
    pub initial_costs_by_od: Vec<(usize, usize, f64)>,
}

fn read_batches_from_pyarrow_table(table: &Bound<'_, PyAny>) -> Result<Vec<RecordBatch>, String> {
    let (batches, _) = Table::from_pyarrow_bound(table)
        .map_err(|error| error.to_string())?
        .into_inner();
    Ok(batches)
}

/// A batch as a `pyarrow.RecordBatchReader`, which Python reads in full.
fn batch_to_pyarrow(py: Python<'_>, batch: RecordBatch) -> Result<Bound<'_, PyAny>, String> {
    let schema = batch.schema();
    let reader: Box<dyn RecordBatchReader + Send> =
        Box::new(RecordBatchIterator::new(vec![Ok(batch)], schema));
    reader.into_pyarrow(py).map_err(|error| error.to_string())
}

pub fn prepare_network_ffi(table: &Bound<'_, PyAny>) -> Result<PreparedNetwork, String> {
    let batches = read_batches_from_pyarrow_table(table)?;
    prepare_network_batches(&batches)
}

pub fn prepare_demands_ffi(
    table: &Bound<'_, PyAny>,
    network: &mut PreparedNetwork,
) -> Result<PreparedDemands, String> {
    let batches = read_batches_from_pyarrow_table(table)?;
    prepare_demands_batches(&batches, network)
}

pub fn prepare_od_paths_ffi(
    table: &Bound<'_, PyAny>,
    network: &mut PreparedNetwork,
) -> Result<PreparedOdPaths, String> {
    let batches = read_batches_from_pyarrow_table(table)?;
    prepare_od_paths_batches(&batches, network)
}

pub fn prepare_skim_pairs_ffi(
    table: &Bound<'_, PyAny>,
    network: &mut PreparedNetwork,
) -> Result<Vec<(usize, usize)>, String> {
    let batches = read_batches_from_pyarrow_table(table)?;
    prepare_skim_pairs_batches(&batches, network)
}

/// Three Arrow streams: the tables of an allocation.
pub type ThreeStreams<'py> = (Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>);

pub fn allocation_to_ffi<'py>(
    py: Python<'py>,
    output: &AllocationOutput,
    network: &PreparedNetwork,
) -> Result<ThreeStreams<'py>, String> {
    let (od_flows, network_flows, unassigned_od) = allocation_to_batches(output, network)?;
    Ok((
        batch_to_pyarrow(py, od_flows)?,
        batch_to_pyarrow(py, network_flows)?,
        batch_to_pyarrow(py, unassigned_od)?,
    ))
}

/// Four Arrow streams: the tables of a disruption result.
pub type FourStreams<'py> = (
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
);

pub fn prepare_network_batches(batches: &[RecordBatch]) -> Result<PreparedNetwork, String> {
    let node_kind = first_id_kind(batches, "from_node")?;
    let edge_kind = first_id_kind(batches, "link_id")?;
    let mut node_ids = Vec::new();
    let mut node_id_to_internal = HashMap::new();
    let mut edge_ids = Vec::new();
    let mut edge_id_to_internal = HashMap::new();
    let mut edges = Vec::new();

    for batch in batches {
        let from = id_column(batch, "from_node")?;
        let to = id_column(batch, "to_node")?;
        let id = id_column(batch, "link_id")?;
        ensure_compatible_id_kind("from_node", &node_kind, "from_node", &from.kind)?;
        ensure_compatible_id_kind("to_node", &node_kind, "to_node", &to.kind)?;
        ensure_compatible_id_kind("link_id", &edge_kind, "link_id", &id.kind)?;
        let cost = NumericColumn::optional(batch, "cost")?;
        let capacity = NumericColumn::optional(batch, "capacity")?;
        let flow = NumericColumn::optional(batch, "flow")?;

        for row in 0..batch.num_rows() {
            let edge_external_id = id.value("link_id", row)?;
            if edge_id_to_internal.contains_key(&edge_external_id) {
                return Err(format!("duplicate link_id value at row {row}"));
            }
            let link_id = edge_ids.len();
            edge_id_to_internal.insert(edge_external_id.clone(), link_id);
            edge_ids.push(edge_external_id);

            let from = intern_node(
                from.value("from_node", row)?,
                &mut node_ids,
                &mut node_id_to_internal,
            );
            let to = intern_node(
                to.value("to_node", row)?,
                &mut node_ids,
                &mut node_id_to_internal,
            );

            edges.push(Edge {
                from,
                to,
                id: link_id,
                cost: numeric_or_default(cost.as_ref(), row, 1.0),
                capacity: optional_numeric(capacity.as_ref(), row),
                flow: numeric_or_default(flow.as_ref(), row, 0.0),
            });
        }
    }

    Ok(PreparedNetwork {
        edges,
        edge_ids,
        node_ids,
        edge_id_to_internal,
        node_id_to_internal,
        edge_kind,
        node_kind,
        index_paths: false,
    })
}

fn prepare_demands_batches(
    batches: &[RecordBatch],
    network: &mut PreparedNetwork,
) -> Result<PreparedDemands, String> {
    let mut demands = Vec::new();
    for batch in batches {
        let origins = id_column(batch, "origin_id")?;
        let destinations = id_column(batch, "destination_id")?;
        ensure_compatible_id_kind("origin_id", &network.node_kind, "from_node", &origins.kind)?;
        ensure_compatible_id_kind(
            "destination_id",
            &network.node_kind,
            "from_node",
            &destinations.kind,
        )?;
        let flows = NumericColumn::required(batch, "flow")?;
        for row in 0..batch.num_rows() {
            let origin = network.intern_node_id(origins.value("origin_id", row)?);
            let destination = network.intern_node_id(destinations.value("destination_id", row)?);
            demands.push(Demand {
                origin,
                destination,
                flow: flows.value("flow", row)?,
            });
        }
    }
    Ok(PreparedDemands { demands })
}

fn prepare_skim_pairs_batches(
    batches: &[RecordBatch],
    network: &mut PreparedNetwork,
) -> Result<Vec<(usize, usize)>, String> {
    let mut pairs = Vec::with_capacity(batches.iter().map(RecordBatch::num_rows).sum());
    for batch in batches {
        let origins = id_column(batch, "origin_id")?;
        let destinations = id_column(batch, "destination_id")?;
        ensure_compatible_id_kind("origin_id", &network.node_kind, "from_node", &origins.kind)?;
        ensure_compatible_id_kind(
            "destination_id",
            &network.node_kind,
            "from_node",
            &destinations.kind,
        )?;
        for row in 0..batch.num_rows() {
            let origin = network.intern_node_id(origins.value("origin_id", row)?);
            let destination = network.intern_node_id(destinations.value("destination_id", row)?);
            pairs.push((origin, destination));
        }
    }
    Ok(pairs)
}

/// Baseline OD paths parsed once, for reuse across disruption scenarios.
///
/// Reading a path table is the bulk of a scenario's cost — it is typically
/// far larger than the link table — and none of it depends on which links
/// fail. Only [`Self::for_failed_edges`] does, and that is a scan over
/// already-parsed rows.
pub struct PreparedOdPaths {
    flows: Vec<OdFlow>,
    /// Baseline flow per link, summed over every path. Scenario-independent.
    current_edge_flows: Vec<f64>,
    /// CSR index over internal link ids: the rows of `flows` whose path uses
    /// link `e` are `rows_by_edge[indptr[e]..indptr[e + 1]]`, ascending.
    ///
    /// A `Vec<Vec<u32>>` would be one heap allocation per link, which does
    /// not scale to the 10M-edge networks in `DEVELOPMENT.md`.
    indptr: Vec<u32>,
    rows_by_edge: Vec<u32>,
    /// Each OD pair's flow-weighted mean baseline path cost, over all its
    /// paths: the initial cost of its rerouted trips.
    mean_cost_by_od: HashMap<(usize, usize), f64>,
}

impl PreparedOdPaths {
    /// Baseline flow per link, in internal link order.
    pub fn current_edge_flows(&self) -> &[f64] {
        &self.current_edge_flows
    }

    /// The baseline path rows, in path-table order.
    pub(crate) fn flows(&self) -> &[OdFlow] {
        &self.flows
    }

    /// Each OD pair's flow-weighted mean baseline path cost.
    pub(crate) fn mean_cost_by_od(&self) -> &HashMap<(usize, usize), f64> {
        &self.mean_cost_by_od
    }

    /// The disruption inputs for one set of failed links.
    ///
    /// Reaches only the paths that use a failed link, so the cost is
    /// proportional to the flow a scenario affects rather than to the size
    /// of the baseline path set.
    pub fn for_failed_edges(&self, failed_edges: &[usize]) -> DisruptionInputs {
        let mut rows = Vec::new();
        for link_id in failed_edges {
            if let Some(slice) = self.rows_for_edge(*link_id) {
                rows.extend_from_slice(slice);
            }
        }
        // Sorting does double duty: it drops the duplicate a path picks up
        // when it uses two failed links, and it restores path-table row
        // order, which reaches the output through
        // `demands_from_affected_flows`.
        rows.sort_unstable();
        rows.dedup();

        let affected_rows = rows.iter().map(|row| *row as usize).collect::<Vec<_>>();
        let affected_flows = rows
            .into_iter()
            .map(|row| self.flows[row as usize].clone())
            .collect::<Vec<_>>();
        let initial_costs_by_od =
            crate::core::initial_costs_for(&affected_flows, &self.mean_cost_by_od);
        DisruptionInputs {
            affected_flows,
            affected_rows,
            initial_costs_by_od,
        }
    }

    pub(crate) fn rows_for_edge(&self, link_id: usize) -> Option<&[u32]> {
        let start = *self.indptr.get(link_id)? as usize;
        let end = *self.indptr.get(link_id + 1)? as usize;
        Some(&self.rows_by_edge[start..end])
    }
}

fn prepare_od_paths_batches(
    batches: &[RecordBatch],
    network: &mut PreparedNetwork,
) -> Result<PreparedOdPaths, String> {
    let n_links = network.edge_ids.len();
    let mut current_edge_flows = vec![0.0; n_links];
    let mut flows = Vec::with_capacity(batches.iter().map(RecordBatch::num_rows).sum());
    // Counts for the CSR index, accumulated in the parse pass that already
    // walks every path; only the fill pass below is extra work.
    let mut uses_per_edge = vec![0u32; n_links];

    for batch in batches {
        let origins = id_column(batch, "origin_id")?;
        let destinations = id_column(batch, "destination_id")?;
        ensure_compatible_id_kind("origin_id", &network.node_kind, "from_node", &origins.kind)?;
        ensure_compatible_id_kind(
            "destination_id",
            &network.node_kind,
            "from_node",
            &destinations.kind,
        )?;
        // Paths are link ids (`link_path`) or link positions
        // (`link_index_path`); outputs follow the form of the input.
        network.index_paths = batch.column_by_name(INDEX_PATH_COLUMN).is_some();
        let paths = if network.index_paths {
            PathColumn::positions(required_column(batch, INDEX_PATH_COLUMN)?.as_ref())?
        } else {
            PathColumn::ids(
                required_column(batch, "link_path")?.as_ref(),
                &network.edge_kind,
            )?
        };
        let flow_column = NumericColumn::required(batch, "flow")?;
        let cost_column = NumericColumn::required(batch, "cost")?;

        for row in 0..batch.num_rows() {
            let origin = network.intern_node_id(origins.value("origin_id", row)?);
            let destination = network.intern_node_id(destinations.value("destination_id", row)?);
            let flow = flow_column.value("flow", row)?;
            let cost = cost_column.value("cost", row)?;
            let link_path = paths.row(row, network)?;

            for link_id in &link_path {
                current_edge_flows[*link_id] += flow;
                uses_per_edge[*link_id] += 1;
            }

            flows.push(OdFlow {
                origin,
                destination,
                flow,
                link_path,
                cost,
            });
        }
    }

    let (indptr, rows_by_edge) = build_edge_index(&flows, &uses_per_edge);

    Ok(PreparedOdPaths {
        mean_cost_by_od: crate::core::mean_cost_by_od(&flows),
        flows,
        current_edge_flows,
        indptr,
        rows_by_edge,
    })
}

/// CSR index from link to the rows of `flows` whose path uses it.
///
/// `uses_per_edge` is the count already accumulated while parsing, so this is
/// a single fill pass. Rows land in ascending order per link because `flows`
/// is walked in order.
fn build_edge_index(flows: &[OdFlow], uses_per_edge: &[u32]) -> (Vec<u32>, Vec<u32>) {
    let mut indptr = Vec::with_capacity(uses_per_edge.len() + 1);
    let mut total = 0u32;
    indptr.push(0);
    for uses in uses_per_edge {
        total += uses;
        indptr.push(total);
    }

    let mut rows_by_edge = vec![0u32; total as usize];
    let mut next = indptr.clone();
    for (row, flow) in flows.iter().enumerate() {
        for link_id in &flow.link_path {
            rows_by_edge[next[*link_id] as usize] = row as u32;
            next[*link_id] += 1;
        }
    }

    (indptr, rows_by_edge)
}

impl PreparedNetwork {
    fn intern_node_id(&mut self, value: ExternalId) -> usize {
        intern_node(value, &mut self.node_ids, &mut self.node_id_to_internal)
    }

    /// Number of links in the prepared network.
    pub fn n_links(&self) -> usize {
        self.edges.len()
    }

    /// Number of nodes the network's own links reach.
    pub fn n_nodes(&self) -> usize {
        self.node_ids.len()
    }

    /// Replace every link's cost, in network link order.
    ///
    /// This is the one permitted in-place mutation of a prepared network.
    /// It is safe because nothing derived from costs is cached: `allocate`
    /// and `skim` rebuild the graph from `edges` on every call, reading
    /// `edge.cost` as they go, so the next call simply sees the new values.
    /// Anything cached from costs in future (a contraction hierarchy, say)
    /// must be invalidated here.
    ///
    /// Errors if `costs` is not exactly as long as the edge list, or if any
    /// value is not finite: an infinite cost would silently make a link
    /// unreachable rather than expensive, and a NaN would poison every path
    /// comparison it takes part in.
    pub fn set_costs(&mut self, costs: &[f64]) -> Result<(), String> {
        validate_costs(costs, self.edges.len())?;
        for (edge, cost) in self.edges.iter_mut().zip(costs) {
            edge.cost = *cost;
        }
        Ok(())
    }

    /// Replace every link's existing flow, in network link order: the flow
    /// already on a link, which capacity-constrained allocation counts as
    /// capacity taken. Each value must be finite and non-negative.
    pub fn set_flows(&mut self, flows: &[f64]) -> Result<(), String> {
        if flows.len() != self.edges.len() {
            return Err(format!(
                "flows has {} entries but the network has {} links",
                flows.len(),
                self.edges.len()
            ));
        }
        if let Some((index, flow)) = flows
            .iter()
            .enumerate()
            .find(|(_, flow)| !(flow.is_finite() && **flow >= 0.0))
        {
            return Err(format!(
                "flows[{index}] is {flow}; flows must be finite and non-negative"
            ));
        }
        for (edge, flow) in self.edges.iter_mut().zip(flows) {
            edge.flow = *flow;
        }
        Ok(())
    }

    /// Run `body` against this network, then discard any node ids it
    /// interned from the call's own inputs.
    ///
    /// Demand and path tables may name nodes the network does not have;
    /// [`prepare_demands_batches`] interns those so results can be labelled
    /// with them. When the prepared network is reused across calls that
    /// must not leak, so each call's additions are rolled back here. The
    /// cost is proportional to the number of unknown ids, not to the size
    /// of the network.
    pub fn scoped<T>(
        &mut self,
        body: impl FnOnce(&mut Self) -> Result<T, String>,
    ) -> Result<T, String> {
        let base = self.node_ids.len();
        let result = body(self);
        let added: Vec<ExternalId> = self.node_ids.drain(base..).collect();
        for id in added {
            self.node_id_to_internal.remove(&id);
        }
        result
    }
}

fn intern_node(
    value: ExternalId,
    node_ids: &mut Vec<ExternalId>,
    node_id_to_internal: &mut HashMap<ExternalId, usize>,
) -> usize {
    if let Some(node_id) = node_id_to_internal.get(&value) {
        *node_id
    } else {
        let node_id = node_ids.len();
        node_id_to_internal.insert(value.clone(), node_id);
        node_ids.push(value);
        node_id
    }
}

fn validate_costs(costs: &[f64], n_links: usize) -> Result<(), String> {
    if costs.len() != n_links {
        return Err(format!(
            "costs has {} entries but the network has {n_links} links",
            costs.len(),
        ));
    }
    for (index, cost) in costs.iter().enumerate() {
        if !cost.is_finite() {
            return Err(format!(
                "costs[{index}] is {cost}, which is not finite; an infinite cost \
                 would silently make a link unreachable and a NaN would poison \
                 every path through it"
            ));
        }
    }
    Ok(())
}

/// Internal link indices for a Python iterable of link ids, in order:
/// `None` for an id that is not in the network.
pub fn decode_edge_ids_ffi(
    edge_ids: &Bound<'_, PyAny>,
    network: &PreparedNetwork,
) -> Result<Vec<Option<usize>>, String> {
    let iterator = edge_ids
        .try_iter()
        .map_err(|_| "link ids must be an iterable of link ids".to_string())?;
    let mut decoded = Vec::new();
    for value in iterator {
        let value = value.map_err(|error| error.to_string())?;
        let external_id = py_external_id(&value, &network.edge_kind)?;
        decoded.push(network.edge_id_to_internal.get(&external_id).copied());
    }
    Ok(decoded)
}

/// Arrow streams for a sweep scenario's detail: rerouted, isolated, losses
/// and repriced tables.
pub fn scenario_detail_to_ffi<'py>(
    py: Python<'py>,
    detail: &crate::sweep::ScenarioDetail,
    network: &PreparedNetwork,
) -> Result<FourStreams<'py>, String> {
    Ok((
        batch_to_pyarrow(py, od_flows_batch(&detail.rerouted, network)?)?,
        batch_to_pyarrow(
            py,
            demands_batch(&detail.isolated, &detail.isolated_reasons, network)?,
        )?,
        batch_to_pyarrow(py, losses_batch(&detail.losses, network)?)?,
        batch_to_pyarrow(py, od_flows_batch(&detail.repriced, network)?)?,
    ))
}

fn py_external_id(value: &Bound<'_, PyAny>, kind: &IdKind) -> Result<ExternalId, String> {
    if value.is_instance_of::<PyBool>() {
        return Err("failed link values must match the network link_id type".to_string());
    }
    let wrong_type = || format!("failed link values must be {}s", kind.family.name());
    match kind.family {
        IdFamily::String => value.extract::<String>().map(ExternalId::String),
        IdFamily::Signed => value.extract::<i64>().map(ExternalId::Signed),
        IdFamily::Unsigned => value.extract::<u64>().map(ExternalId::Unsigned),
    }
    .map_err(|_| wrong_type())
}

fn first_id_kind(batches: &[RecordBatch], name: &str) -> Result<IdKind, String> {
    let batch = batches
        .first()
        .ok_or_else(|| "input table must contain at least one record batch".to_string())?;
    id_column(batch, name).map(|column| column.kind)
}

fn id_column(batch: &RecordBatch, name: &str) -> Result<IdColumn, String> {
    let array = required_column(batch, name)?;
    IdColumn::new(array.as_ref(), name)
}

fn ensure_compatible_id_kind(
    name: &str,
    expected: &IdKind,
    expected_name: &str,
    actual: &IdKind,
) -> Result<(), String> {
    if expected.family == actual.family {
        Ok(())
    } else {
        Err(format!(
            "column {name} id type ({}) must match column {expected_name} id type ({})",
            actual.family.name(),
            expected.family.name()
        ))
    }
}

/// A batch's paths, as link positions (`link_index_path`) or link ids
/// (`link_path`), read once per batch.
enum PathColumn {
    Positions(ListColumn, Int64Array),
    Ids(ListColumn, IdColumn),
}

impl PathColumn {
    fn positions(array: &dyn Array) -> Result<Self, String> {
        let list = ListColumn::new(
            array,
            &format!("{INDEX_PATH_COLUMN} must be a list of link positions"),
        )?;
        if !matches!(
            list.values.data_type(),
            DataType::Int32 | DataType::Int64 | DataType::UInt32
        ) {
            return Err(format!(
                "{INDEX_PATH_COLUMN} values must be int32, int64 or uint32 link positions"
            ));
        }
        let positions = cast_to(list.values.as_ref(), &DataType::Int64)?
            .as_primitive()
            .clone();
        Ok(Self::Positions(list, positions))
    }

    fn ids(array: &dyn Array, edge_kind: &IdKind) -> Result<Self, String> {
        let list = ListColumn::new(array, "link_path must be a list of link ids")?;
        let ids = IdColumn::new(list.values.as_ref(), "link_path").map_err(|_| {
            "link_path list values have unsupported id type; supported id types are string and integer"
                .to_string()
        })?;
        ensure_compatible_id_kind("link_path", edge_kind, "link_id", &ids.kind)?;
        Ok(Self::Ids(list, ids))
    }

    /// Row `row`'s path, as internal link ids.
    fn row(&self, row: usize, network: &PreparedNetwork) -> Result<Vec<usize>, String> {
        match self {
            Self::Positions(list, positions) => {
                if list.is_null(row) {
                    return Err(format!("{INDEX_PATH_COLUMN} cannot contain null values"));
                }
                let n_links = network.edge_ids.len();
                list.range(row)
                    .map(|item| {
                        let position = if positions.is_valid(item) {
                            positions.value(item)
                        } else {
                            -1
                        };
                        usize::try_from(position)
                            .ok()
                            .filter(|position| *position < n_links)
                            .ok_or_else(|| {
                                format!(
                                    "{INDEX_PATH_COLUMN} holds {position}, which is not a link \
                                     position (0 to {n_links} - 1)"
                                )
                            })
                    })
                    .collect()
            }
            Self::Ids(list, ids) => {
                if list.is_null(row) {
                    return Err("link_path cannot contain null values".to_string());
                }
                list.range(row)
                    .map(|item| {
                        let id = ids.value("link_path", item)?;
                        network
                            .edge_id_to_internal
                            .get(&id)
                            .copied()
                            .ok_or_else(|| "link_path contains an unknown link_id".to_string())
                    })
                    .collect()
            }
        }
    }
}

fn required_column<'a>(
    batch: &'a RecordBatch,
    name: &str,
) -> Result<&'a arrow::array::ArrayRef, String> {
    batch
        .column_by_name(name)
        .ok_or_else(|| format!("missing required column {name}"))
}

fn allocation_to_batches(
    output: &AllocationOutput,
    network: &PreparedNetwork,
) -> Result<(RecordBatch, RecordBatch, RecordBatch), String> {
    Ok((
        od_flows_batch(&output.od_flows, network)?,
        network_flows_batch(&output.network_flows, network)?,
        demands_batch(&output.unassigned_od, &output.unassigned_reasons, network)?,
    ))
}

/// A record batch from `(name, array, nullable)` columns; each field takes
/// its type from its array.
fn record_batch(columns: Vec<(&str, ArrayRef, bool)>) -> Result<RecordBatch, String> {
    let fields = columns
        .iter()
        .map(|(name, array, nullable)| Field::new(*name, array.data_type().clone(), *nullable))
        .collect::<Vec<_>>();
    let arrays = columns.into_iter().map(|(_, array, _)| array).collect();
    RecordBatch::try_new(Arc::new(Schema::new(fields)), arrays).map_err(|error| error.to_string())
}

/// The external ids of internal node ids, in the network's node id type.
fn node_id_array(
    network: &PreparedNetwork,
    nodes: impl Iterator<Item = usize>,
) -> Result<ArrayRef, String> {
    id_array(
        nodes.map(|node| external_node_id(network, node)),
        &network.node_kind,
    )
}

fn od_flows_batch(rows: &[OdFlow], network: &PreparedNetwork) -> Result<RecordBatch, String> {
    let (path_column, link_path) = if network.index_paths {
        (INDEX_PATH_COLUMN, index_path_array(rows)?)
    } else {
        // The path array picks its own type (see `edge_path_array`).
        ("link_path", edge_path_array(rows, network)?)
    };
    record_batch(vec![
        (
            "origin_id",
            node_id_array(network, rows.iter().map(|row| row.origin))?,
            false,
        ),
        (
            "destination_id",
            node_id_array(network, rows.iter().map(|row| row.destination))?,
            false,
        ),
        ("flow", float_array(rows.iter().map(|row| row.flow)), false),
        (path_column, link_path, false),
        ("cost", float_array(rows.iter().map(|row| row.cost)), false),
    ])
}

fn network_flows_batch(
    rows: &[EdgeFlow],
    network: &PreparedNetwork,
) -> Result<RecordBatch, String> {
    let edge_ids = id_array(
        rows.iter()
            .map(|row| external_edge_id(network, row.link_id)),
        &network.edge_kind,
    )?;
    let capacity = Float64Array::from(rows.iter().map(|row| row.capacity).collect::<Vec<_>>());
    record_batch(vec![
        ("link_id", edge_ids, false),
        (
            "from_node",
            node_id_array(network, rows.iter().map(|row| row.from_node))?,
            false,
        ),
        (
            "to_node",
            node_id_array(network, rows.iter().map(|row| row.to_node))?,
            false,
        ),
        ("cost", float_array(rows.iter().map(|row| row.cost)), false),
        ("capacity", Arc::new(capacity) as ArrayRef, true),
        ("flow", float_array(rows.iter().map(|row| row.flow)), false),
    ])
}

/// Unassigned or isolated demand, with a `reason` column for each row.
fn demands_batch(
    rows: &[Demand],
    reasons: &[crate::core::UnassignedReason],
    network: &PreparedNetwork,
) -> Result<RecordBatch, String> {
    if reasons.len() != rows.len() {
        return Err("one unassigned reason per row is needed".to_string());
    }
    let reasons = StringArray::from_iter_values(reasons.iter().map(|reason| reason.as_str()));
    record_batch(vec![
        (
            "origin_id",
            node_id_array(network, rows.iter().map(|row| row.origin))?,
            false,
        ),
        (
            "destination_id",
            node_id_array(network, rows.iter().map(|row| row.destination))?,
            false,
        ),
        ("flow", float_array(rows.iter().map(|row| row.flow)), false),
        ("reason", Arc::new(reasons) as ArrayRef, false),
    ])
}

fn losses_batch(rows: &[Loss], network: &PreparedNetwork) -> Result<RecordBatch, String> {
    record_batch(vec![
        (
            "origin_id",
            node_id_array(network, rows.iter().map(|row| row.origin))?,
            false,
        ),
        (
            "destination_id",
            node_id_array(network, rows.iter().map(|row| row.destination))?,
            false,
        ),
        ("flow", float_array(rows.iter().map(|row| row.flow)), false),
        (
            "initial_cost",
            float_array(rows.iter().map(|row| row.initial_cost)),
            false,
        ),
        (
            "disrupted_cost",
            float_array(rows.iter().map(|row| row.disrupted_cost)),
            false,
        ),
        (
            "rerouting_loss",
            float_array(rows.iter().map(|row| row.rerouting_loss)),
            false,
        ),
    ])
}

fn external_node_id(network: &PreparedNetwork, id: usize) -> Result<&ExternalId, String> {
    network
        .node_ids
        .get(id)
        .ok_or_else(|| format!("internal node id {id} has no external id"))
}

fn external_edge_id(network: &PreparedNetwork, id: usize) -> Result<&ExternalId, String> {
    network
        .edge_ids
        .get(id)
        .ok_or_else(|| format!("internal link id {id} has no external id"))
}

/// Arrow's `List` and `Utf8` arrays address their contents with 32-bit
/// offsets, so neither may hold more than this many elements or bytes.
const MAX_32BIT_OFFSET: usize = i32::MAX as usize;

/// The `link_path` column: one list of external edge ids per row.
///
/// String ids are written as `Utf8`, or as `LargeUtf8` when the ids would
/// pass the 2 GiB that `Utf8` can address (or the input ids were already
/// `LargeUtf8`). Path lists with more than `i32::MAX` link ids in total are
/// an error rather than an overflow.
fn edge_path_array(rows: &[OdFlow], network: &PreparedNetwork) -> Result<ArrayRef, String> {
    edge_path_array_with_limit(rows, network, MAX_32BIT_OFFSET)
}

/// [`edge_path_array`] with the offset limit as a parameter, so tests can
/// reach it without gigabytes of paths.
fn edge_path_array_with_limit(
    rows: &[OdFlow],
    network: &PreparedNetwork,
    limit: usize,
) -> Result<ArrayRef, String> {
    let total_links = rows.iter().map(|row| row.link_path.len()).sum::<usize>();
    if total_links > limit {
        return Err(format!(
            "the paths hold {total_links} link ids in total, more than the {limit} \
             one path table can hold; assign without paths, or in parts"
        ));
    }
    let kind = if network.edge_kind.data_type == DataType::Utf8
        && string_path_bytes(rows, network) > limit
    {
        IdKind::of(&DataType::LargeUtf8).expect("LargeUtf8 is an id type")
    } else {
        network.edge_kind.clone()
    };
    let ids = id_array(
        rows.iter()
            .flat_map(|row| &row.link_path)
            .map(|edge| external_edge_id(network, *edge)),
        &kind,
    )?;
    list_array(rows.iter().map(|row| row.link_path.len()), ids)
}

/// The `link_index_path` column: one list of link positions (`int32`) per
/// row, about a quarter the size of string link ids.
fn index_path_array(rows: &[OdFlow]) -> Result<ArrayRef, String> {
    let total_links = rows.iter().map(|row| row.link_path.len()).sum::<usize>();
    if total_links > MAX_32BIT_OFFSET {
        return Err(format!(
            "the paths hold {total_links} link positions in total, more than the \
             {MAX_32BIT_OFFSET} one path table can hold; assign without paths, or in parts"
        ));
    }
    let positions = rows
        .iter()
        .flat_map(|row| &row.link_path)
        .map(|edge| {
            i32::try_from(*edge).map_err(|_| format!("link position {edge} does not fit in int32"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    list_array(
        rows.iter().map(|row| row.link_path.len()),
        Arc::new(Int32Array::from(positions)) as ArrayRef,
    )
}

/// A `List` array of `values`, split into rows of `lengths` items. The
/// caller checks that the lengths fit 32-bit offsets.
fn list_array(lengths: impl Iterator<Item = usize>, values: ArrayRef) -> Result<ArrayRef, String> {
    let field = Arc::new(Field::new_list_field(values.data_type().clone(), true));
    ListArray::try_new(field, OffsetBuffer::from_lengths(lengths), values, None)
        .map(|list| Arc::new(list) as ArrayRef)
        .map_err(|error| error.to_string())
}

/// Total bytes of the string edge ids in `rows`' paths.
fn string_path_bytes(rows: &[OdFlow], network: &PreparedNetwork) -> usize {
    rows.iter()
        .flat_map(|row| &row.link_path)
        .map(|link_id| match network.edge_ids.get(*link_id) {
            Some(ExternalId::String(value)) => value.len(),
            _ => 0,
        })
        .sum()
}

/// An array of `ids`, all of `kind`'s family, in `kind`'s Arrow type.
///
/// Strings are written straight into the target type; integers are written
/// as 64-bit and cast down, which cannot overflow since every id was read
/// from a column of that type.
fn id_array<'a>(
    ids: impl Iterator<Item = Result<&'a ExternalId, String>>,
    kind: &IdKind,
) -> Result<ArrayRef, String> {
    let family = kind.family.name();
    let mismatch = || format!("expected {family} id");
    let wide: ArrayRef = match kind.family {
        IdFamily::String if kind.data_type == DataType::LargeUtf8 => {
            Arc::new(string_ids::<i64>(ids, mismatch)?)
        }
        IdFamily::String => Arc::new(string_ids::<i32>(ids, mismatch)?),
        IdFamily::Signed => Arc::new(
            ids.map(|id| match id? {
                ExternalId::Signed(value) => Ok(*value),
                _ => Err(mismatch()),
            })
            .collect::<Result<Int64Array, String>>()?,
        ),
        IdFamily::Unsigned => Arc::new(
            ids.map(|id| match id? {
                ExternalId::Unsigned(value) => Ok(*value),
                _ => Err(mismatch()),
            })
            .collect::<Result<UInt64Array, String>>()?,
        ),
    };
    let options = CastOptions {
        safe: false,
        ..Default::default()
    };
    cast_with_options(&wide, &kind.data_type, &options).map_err(|error| error.to_string())
}

fn string_ids<'a, O: OffsetSizeTrait>(
    ids: impl Iterator<Item = Result<&'a ExternalId, String>>,
    mismatch: impl Fn() -> String,
) -> Result<GenericStringArray<O>, String> {
    let mut builder = GenericStringBuilder::<O>::new();
    for id in ids {
        match id? {
            ExternalId::String(value) => builder.append_value(value),
            _ => return Err(mismatch()),
        }
    }
    Ok(builder.finish())
}

fn float_array(values: impl Iterator<Item = f64>) -> ArrayRef {
    Arc::new(Float64Array::from(values.collect::<Vec<_>>())) as ArrayRef
}

pub fn skim_to_ffi<'py>(
    py: Python<'py>,
    pairs: &[(usize, usize)],
    costs: &[Option<f64>],
    network: &PreparedNetwork,
) -> Result<Bound<'py, PyAny>, String> {
    let batch = record_batch(vec![
        (
            "origin_id",
            node_id_array(network, pairs.iter().map(|(origin, _)| *origin))?,
            false,
        ),
        (
            "destination_id",
            node_id_array(network, pairs.iter().map(|(_, destination)| *destination))?,
            false,
        ),
        (
            "cost",
            Arc::new(Float64Array::from(costs.to_vec())) as ArrayRef,
            true,
        ),
    ])?;
    batch_to_pyarrow(py, batch)
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{ListBuilder, StringBuilder};

    fn string_network_batch() -> RecordBatch {
        let schema = Arc::new(Schema::new(vec![
            Field::new("from_node", DataType::Utf8, false),
            Field::new("to_node", DataType::Utf8, false),
            Field::new("link_id", DataType::Utf8, false),
            Field::new("cost", DataType::Float64, false),
            Field::new("capacity", DataType::Float64, true),
        ]));
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(StringArray::from(vec!["A", "A", "C"])) as ArrayRef,
                Arc::new(StringArray::from(vec!["B", "C", "B"])) as ArrayRef,
                Arc::new(StringArray::from(vec!["AB", "AC", "CB"])) as ArrayRef,
                Arc::new(Float64Array::from(vec![10.0, 3.0, 5.0])) as ArrayRef,
                Arc::new(Float64Array::from(vec![100.0, 100.0, 100.0])) as ArrayRef,
            ],
        )
        .unwrap()
    }

    fn string_demands_batch() -> RecordBatch {
        let schema = Arc::new(Schema::new(vec![
            Field::new("origin_id", DataType::Utf8, false),
            Field::new("destination_id", DataType::Utf8, false),
            Field::new("flow", DataType::Float64, false),
        ]));
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(StringArray::from(vec!["A"])) as ArrayRef,
                Arc::new(StringArray::from(vec!["B"])) as ArrayRef,
                Arc::new(Float64Array::from(vec![7.0])) as ArrayRef,
            ],
        )
        .unwrap()
    }

    #[test]
    fn prepares_string_network_and_demands() {
        let mut network = prepare_network_batches(&[string_network_batch()]).unwrap();
        let demands = prepare_demands_batches(&[string_demands_batch()], &mut network).unwrap();

        assert_eq!(network.edges[0].from, 0);
        assert_eq!(network.edges[0].to, 1);
        assert_eq!(network.edges[1].from, 0);
        assert_eq!(network.edges[1].to, 2);
        assert_eq!(network.edges[2].id, 2);
        assert_eq!(demands.demands[0].origin, 0);
        assert_eq!(demands.demands[0].destination, 1);
    }

    #[test]
    fn rejects_duplicate_edge_ids() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("from_node", DataType::Utf8, false),
            Field::new("to_node", DataType::Utf8, false),
            Field::new("link_id", DataType::Utf8, false),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(StringArray::from(vec!["A", "B"])) as ArrayRef,
                Arc::new(StringArray::from(vec!["B", "C"])) as ArrayRef,
                Arc::new(StringArray::from(vec!["AB", "AB"])) as ArrayRef,
            ],
        )
        .unwrap();

        let error = match prepare_network_batches(&[batch]) {
            Ok(_) => panic!("duplicate link_id was accepted"),
            Err(error) => error,
        };
        assert!(error.contains("duplicate link_id"));
    }

    #[test]
    fn decodes_string_edge_paths_for_disruption() {
        let mut network = prepare_network_batches(&[string_network_batch()]).unwrap();
        let mut path_builder = ListBuilder::new(StringBuilder::new());
        path_builder.values().append_value("AC");
        path_builder.values().append_value("CB");
        path_builder.append(true);
        let schema = Arc::new(Schema::new(vec![
            Field::new("origin_id", DataType::Utf8, false),
            Field::new("destination_id", DataType::Utf8, false),
            Field::new("flow", DataType::Float64, false),
            Field::new(
                "link_path",
                DataType::List(Arc::new(Field::new("item", DataType::Utf8, true))),
                false,
            ),
            Field::new("cost", DataType::Float64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(StringArray::from(vec!["A"])) as ArrayRef,
                Arc::new(StringArray::from(vec!["B"])) as ArrayRef,
                Arc::new(Float64Array::from(vec![7.0])) as ArrayRef,
                Arc::new(path_builder.finish()) as ArrayRef,
                Arc::new(Float64Array::from(vec![8.0])) as ArrayRef,
            ],
        )
        .unwrap();

        let paths = prepare_od_paths_batches(&[batch], &mut network).unwrap();
        let inputs = paths.for_failed_edges(&[1]);

        assert_eq!(paths.current_edge_flows(), &[0.0, 7.0, 7.0]);
        assert_eq!(inputs.affected_flows[0].link_path, vec![1, 2]);
        assert_eq!(inputs.initial_costs_by_od, vec![(0, 1, 8.0)]);

        // The path uses links 1 and 2, so the index reaches it from either,
        // and failing both must not report it twice.
        assert_eq!(paths.rows_for_edge(0), Some(&[][..]));
        assert_eq!(paths.rows_for_edge(1), Some(&[0u32][..]));
        assert_eq!(paths.rows_for_edge(2), Some(&[0u32][..]));
        assert_eq!(paths.for_failed_edges(&[1, 2]).affected_flows.len(), 1);
        assert!(paths.for_failed_edges(&[0]).affected_flows.is_empty());
    }

    #[test]
    fn string_paths_widen_rather_than_overflow() {
        let network = prepare_network_batches(&[string_network_batch()]).unwrap();
        let rows = vec![OdFlow {
            origin: 0,
            destination: 1,
            flow: 7.0,
            link_path: vec![1, 2],
            cost: 8.0,
        }];
        let fits = edge_path_array_with_limit(&rows, &network, 1000).unwrap();
        assert_eq!(
            fits.data_type(),
            &DataType::List(Arc::new(Field::new("item", DataType::Utf8, true)))
        );
        // The ids "AC" and "CB" are 4 bytes: past a limit of 3 bytes they go
        // to LargeUtf8 rather than overflowing.
        let widened = edge_path_array_with_limit(&rows, &network, 3).unwrap();
        assert_eq!(
            widened.data_type(),
            &DataType::List(Arc::new(Field::new("item", DataType::LargeUtf8, true)))
        );
        // Two link ids in all: past a limit of 1, the list offsets would
        // overflow, which is an error.
        let error = edge_path_array_with_limit(&rows, &network, 1).unwrap_err();
        assert!(error.contains("link ids in total"));
    }

    #[test]
    fn writes_decoded_string_allocation_outputs() {
        let network = prepare_network_batches(&[string_network_batch()]).unwrap();
        let output = AllocationOutput {
            od_flows: vec![OdFlow {
                origin: 0,
                destination: 1,
                flow: 7.0,
                link_path: vec![1, 2],
                cost: 8.0,
            }],
            network_flows: vec![EdgeFlow {
                link_id: 1,
                from_node: 0,
                to_node: 2,
                cost: 3.0,
                capacity: Some(100.0),
                flow: 7.0,
            }],
            unassigned_od: Vec::new(),
            unassigned_reasons: Vec::new(),
            report: Default::default(),
        };

        let (od_flows, network_flows, _) = allocation_to_batches(&output, &network).unwrap();
        let origins = od_flows
            .column_by_name("origin_id")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        let edge_ids = network_flows
            .column_by_name("link_id")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();

        assert_eq!(origins.value(0), "A");
        assert_eq!(edge_ids.value(0), "AC");
    }
}
