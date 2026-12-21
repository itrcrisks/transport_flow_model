Estimate OD Demand
==================

Generate an origin-destination matrix from location counts — population,
employment — when you have no OD survey data. For how the model works and
why it needs no calibration, see :doc:`../explanation/radiation-model`.

Generate OD probabilities
-------------------------

You need a network with distances on its ``cost`` attribute, a table of
zones with a relevance measure, and a mapping from zones to network nodes.

>>> import pandas as pd
>>> from transport_flow_model import Network, RadiationModel
>>> network = Network.from_dataframe(
...     pd.DataFrame(
...         {
...             "edge_from": ["A", "B", "B"],
...             "edge_to": ["B", "C", "A"],
...             "edge_id": ["AB", "BC", "BA"],
...             "cost": [5.0, 3.0, 5.0],
...         }
...     )
... )
>>> zones = pd.DataFrame({"zone_id": [1, 2, 3], "population": [1000, 2000, 1500]})
>>> mapping = pd.DataFrame({"zone_id": [1, 2, 3], "node_id": ["A", "B", "C"]})
>>> model = RadiationModel(network=network)
>>> probabilities = model.generate(
...     zones=zones,
...     zone_id_column="zone_id",
...     zone_to_node_mapping=mapping,
...     relevance_column="population",
...     distance_threshold=10.0,
... )
>>> probabilities.columns.tolist()
['origin', 'destination', 'probability']
>>> probabilities.round(4).to_dict("records")
[{'origin': 1, 'destination': 2, 'probability': 0.8571}, {'origin': 1, 'destination': 3, 'probability': 0.1429}, {'origin': 2, 'destination': 1, 'probability': 0.2286}, {'origin': 2, 'destination': 3, 'probability': 0.7714}, {'origin': 3, 'destination': 1, 'probability': 0.1429}, {'origin': 3, 'destination': 2, 'probability': 0.8571}]

Each zone must map to exactly one node, and every ``node_id`` must exist in
the network — the model raises if one does not.

Set the distance threshold
--------------------------

``distance_threshold`` is the maximum network distance from origin to
destination: further destinations get zero probability. It does not change
which zones count as intervening opportunities, which are simply those closer
to the origin than the destination. Lowering it drops distant pairs from the
result entirely.

>>> near = model.generate(
...     zones=zones,
...     zone_id_column="zone_id",
...     zone_to_node_mapping=mapping,
...     relevance_column="population",
...     distance_threshold=6.0,
... )
>>> len(near), len(probabilities)
(4, 6)

At a threshold of 6 the A–C pairs (8 km apart via B) drop out, leaving four.

Use a different relevance measure
---------------------------------

Any positive numeric column works — employment for commuting, retail floor
space for shopping trips. Pass its name as ``relevance_column``.

>>> zones_jobs = pd.DataFrame(
...     {"zone_id": [1, 2, 3], "population": [1000, 2000, 1500], "jobs": [50, 900, 120]}
... )
>>> by_jobs = model.generate(
...     zones=zones_jobs,
...     zone_id_column="zone_id",
...     zone_to_node_mapping=mapping,
...     relevance_column="jobs",
...     distance_threshold=10.0,
... )
>>> by_jobs.round(4).to_dict("records")[:2]
[{'origin': 1, 'destination': 2, 'probability': 0.9938}, {'origin': 1, 'destination': 3, 'probability': 0.0062}]

Zone 3 barely attracts anyone now: it has plenty of residents but few jobs,
and zone 2 lies between it and zone 1 absorbing the demand.

Convert probabilities to a Demand
---------------------------------

The model returns probabilities keyed by **zone id**. Assignment needs
**node ids** and a ``value`` column, so map them across before building a
:class:`~transport_flow_model.Demand` — this step is easy to miss, and
skipping it fails with a dtype mismatch rather than a helpful message.

>>> from transport_flow_model import Demand
>>> zone_to_node = dict(zip(mapping["zone_id"], mapping["node_id"]))
>>> od = pd.DataFrame(
...     {
...         "origin_id": probabilities["origin"].map(zone_to_node),
...         "destination_id": probabilities["destination"].map(zone_to_node),
...         "value": probabilities["probability"] * 1000,
...     }
... )
>>> demand = Demand.from_dataframe(od)
>>> demand.n_pairs, round(demand.total, 1)
(6, 3000.0)

Scale by whatever total the probabilities should carry — here 1000 trips per
origin. For a travel-to-work matrix, multiply each origin's probabilities by
its resident workforce instead of a flat constant.

Assign the estimated demand
---------------------------

From here it is an ordinary assignment (see :doc:`assign-demand`):

>>> from transport_flow_model import assign
>>> result = assign(network, demand, "sequential")
>>> result.link_flows.to_pandas()[["edge_id", "flow"]].round(1).to_dict("records")
[{'edge_id': 'AB', 'flow': 1000.0}, {'edge_id': 'BC', 'flow': 914.3}, {'edge_id': 'BA', 'flow': 228.6}]

Two pairs are unassigned here, because this toy network has no ``C -> A`` or
``C -> B`` route — the radiation model proposes demand between any two
zones, and it is the network that decides whether the trip is possible.

>>> result.unassigned.num_rows
2

Always check ``unassigned`` on estimated demand: a matrix generated from
zone counts has no guarantee that every pair it proposes is connected.

Use separate origin and destination masses
------------------------------------------

For journeys to work, trips are produced by workers and attracted by jobs.
Give the destination mass with ``destination_relevance_column``. Because the
origin mass and the intervening opportunities are added together, scale the
two masses to comparable units (for example, jobs to the same total as
workers). ``normalisation="row"`` rescales each origin's probabilities to sum
to one over the destinations it can reach; the default, ``"finite"``, applies
the finite-size correction instead.

>>> commute_zones = pd.DataFrame(
...     {"zone_id": [1, 2, 3], "workers": [1000, 200, 0], "jobs": [100, 300, 800]}
... )
>>> commute_probs = model.generate(
...     zones=commute_zones,
...     zone_id_column="zone_id",
...     zone_to_node_mapping=mapping,
...     relevance_column="workers",
...     destination_relevance_column="jobs",
...     distance_threshold=10.0,
...     normalisation="row",
... )
>>> commute_probs.groupby("origin")["probability"].sum().round(6).to_dict()
{1: 1.0, 2: 1.0}

Zone 3 has no workers, so it produces no trips.

Generate flows directly
-----------------------

``RadiationModel.flows`` multiplies the probabilities by trip production and
returns a table ready for ``Demand``. Its ``origin_id`` and ``destination_id``
columns hold zone ids, and the matching network nodes are in
``origin_node_id`` and ``destination_node_id``. Flows below ``min_flow`` are
dropped and their total is spread over the origin's other destinations.

>>> commute = model.flows(
...     commute_zones,
...     "zone_id",
...     mapping,
...     production_column="workers",
...     destination_mass_column="jobs",
...     max_impedance=10.0,
... )
>>> commute.groupby("origin_id")["value"].sum().round(6).to_dict()
{1: 1000.0, 2: 200.0}
>>> commute_demand = Demand.from_dataframe(
...     commute[["origin_node_id", "destination_node_id", "value"]].rename(
...         columns={"origin_node_id": "origin_id", "destination_node_id": "destination_id"}
...     )
... )

Use a precomputed impedance matrix
----------------------------------

``radiation_probabilities`` and ``radiation_flows`` work on any dense
zone-by-zone impedance matrix, such as travel time or generalised cost.
``RadiationModel.impedance_matrix`` computes one from the network; pass
``directed=True`` to respect link direction.

>>> import numpy as np
>>> from transport_flow_model import radiation_flows
>>> impedance = model.impedance_matrix(["A", "B", "C"])
>>> flows = radiation_flows(impedance, [1000, 200, 0], destination_mass=[100, 300, 800])
>>> flows.sum(axis=1).round(6).tolist()
[1000.0, 200.0, 0.0]

Allow trips within a zone
-------------------------

Pass ``include_self=True`` to let the origin compete as a destination at the
impedance on the matrix diagonal, for example a mean intrazonal travel time.
It needs ``normalisation="row"`` (the default of ``radiation_flows``) or
``"none"``; with ``"finite"`` it raises ``ValueError``.

>>> d_self = impedance.copy()
>>> np.fill_diagonal(d_self, 1.0)
>>> with_self = radiation_flows(
...     d_self, [1000, 200, 0], destination_mass=[100, 300, 800], include_self=True
... )
>>> bool(with_self[0, 0] > 0)
True

.. _constrain-aggregate:

Constrain to observed aggregate flows
-------------------------------------

Observed commuting flows are often available only between larger areas, such
as a census table between districts. ``aggregate_od`` sums a zone matrix to
those areas for validation, ``od_fit`` compares it with the observed table, and
``scale_to_aggregate`` scales the matrix to match the observed totals while
keeping the model's pattern within each pair of areas.

>>> from transport_flow_model import aggregate_od, od_fit, scale_to_aggregate
>>> districts = ["north", "north", "south"]
>>> observed = np.array([[600.0, 400.0], [100.0, 0.0]])
>>> modelled, labels = aggregate_od(flows, districts)
>>> metrics, table = od_fit(modelled, observed, labels)
>>> sorted(metrics)[:3]
['cpc', 'modelled_internal_share', 'modelled_total']
>>> constrained = scale_to_aggregate(flows, districts, observed, method="ipf")
>>> np.round(constrained.sum(axis=1), 6).tolist()
[1000.0, 200.0, 0.0]

With ``method="ipf"`` the observed totals are first rescaled within each
origin area to match the modelled production there, which allows, for
example, a census from a different year. The matrix then alternates between
matching the area-pair totals and the zone production, so zone production is
kept. ``method="block"`` matches the area-pair totals exactly but changes zone
production. Area pairs with observed flow but no modelled flow cannot be
matched, because scaling cannot create flow.
``common_part_of_commuters`` gives the CPC measure of fit directly.

.. _calibrate-radiation:

Calibrate against observed aggregate flows
------------------------------------------

``calibrate_radiation`` runs every combination of the choices the model
leaves open (impedance, ``max_impedance``, origin mass, ``include_self``) and
ranks them by fit to the observed aggregates. Pass ``alphas`` to also fit the
scale parameter of the extended radiation model; ``None`` is the original
model.

>>> from transport_flow_model import calibrate_radiation
>>> results = calibrate_radiation(
...     {"cost": d_self},
...     np.array([1000.0, 200.0, 0.0]),
...     np.array([100.0, 300.0, 800.0]),
...     districts,
...     observed,
...     max_impedances=[5.0, 10.0],
...     include_self=[False, True],
... )
>>> list(results.columns[:4])
['impedance', 'origin_mass', 'max_impedance', 'include_self']
>>> results = calibrate_radiation(
...     {"cost": d_self},
...     np.array([1000.0, 200.0, 0.0]),
...     np.array([100.0, 300.0, 800.0]),
...     districts,
...     observed,
...     alphas=[None, 0.1, 0.5, 1.0],
... )
>>> len(results)
4

Use the best row's settings, then optionally ``scale_to_aggregate`` to match
the observed totals exactly. See :doc:`../explanation/radiation-model` for what
``alpha`` means.
