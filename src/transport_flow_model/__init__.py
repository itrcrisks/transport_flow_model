"""Transport flow model: network assignment and disruption analysis."""

from . import datasets, io
from .assignment import (
    AssignmentResult,
    LoadingReport,
    MSAReport,
    Provenance,
    assign,
)
from .config import RunConfig, load_config
from .constraints import (
    aggregate_od,
    calibrate_radiation,
    common_part_of_commuters,
    od_fit,
    scale_to_aggregate,
)
from .convergence import ConvergenceWarning, link_costs, relative_gap
from .cost_models import GeneralisedCost, Li2026GB, LinkCostModel, as_cost_model
from .costs import BPR, Conical, SpeedFlow, beckmann_objective
from .demand import Demand, PruneReport
from .disruption import (
    DisruptionResults,
    LinkDelta,
    Scenario,
    ScenarioResult,
    SweepResult,
    disrupt,
    sweep,
    sweep_iter,
)
from .network import Network
from .paths import (
    LinkPathIndex,
    path_runs,
    paths_to_ids,
    paths_to_index,
    sum_link_attributes,
)
from .radiation import RadiationModel, radiation_flows, radiation_probabilities

try:
    from importlib.metadata import PackageNotFoundError, version

    __version__ = version("nismod-tfm")
except PackageNotFoundError:  # pragma: no cover - package not installed
    __version__ = "unknown"

__all__ = [
    "BPR",
    "AssignmentResult",
    "Conical",
    "ConvergenceWarning",
    "Demand",
    "DisruptionResults",
    "GeneralisedCost",
    "Li2026GB",
    "LinkCostModel",
    "LinkDelta",
    "LinkPathIndex",
    "LoadingReport",
    "MSAReport",
    "Network",
    "Provenance",
    "PruneReport",
    "RadiationModel",
    "RunConfig",
    "Scenario",
    "ScenarioResult",
    "SpeedFlow",
    "SweepResult",
    "__version__",
    "aggregate_od",
    "as_cost_model",
    "assign",
    "beckmann_objective",
    "calibrate_radiation",
    "common_part_of_commuters",
    "datasets",
    "disrupt",
    "io",
    "link_costs",
    "load_config",
    "od_fit",
    "path_runs",
    "paths_to_ids",
    "paths_to_index",
    "radiation_flows",
    "radiation_probabilities",
    "relative_gap",
    "scale_to_aggregate",
    "sum_link_attributes",
    "sweep",
    "sweep_iter",
]
