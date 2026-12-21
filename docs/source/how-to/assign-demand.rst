Assign Demand to Least-Cost Paths
=================================

:func:`~transport_flow_model.assign` with ``method="sequential"`` puts each
OD pair's demand on its least-cost path. Pairs do not depend on the order
of the demand rows: with ``capacity_constrained=True``, pairs that ask for
more of a link than it has left in a loading round share what is left in
proportion to their demand (see :doc:`constrain-by-capacity`). The result
holds the aggregate link flows, a cost per OD pair, any demand that could
not be assigned, and — when asked for — the paths themselves.

This is a single all-or-nothing pass: it takes no account of the congestion
the assigned flow itself causes. For a solution where no traveller can
improve their own cost by switching route, see :doc:`../explanation/equilibrium`.

When two paths cost the same (to within ``1e-9``), the pair takes the one
whose links come earlier in the network table: at each node, the way in over
the lower link position wins. Where parallel links or routes tie, as
parallel bus routes serving the same stops often do, all of a pair's flow
goes to one of them; totals over the parallel links are unaffected. To see
how much per-route flows depend on it, assign with a few values of
``tie_seed``, which breaks ties by a random order of the links instead.
Disruption rerouting breaks ties with the baseline's ``tie_seed``, read from
``base.method_options``. A baseline rebuilt with
:meth:`~transport_flow_model.AssignmentResult.from_tables` only has it if
passed, as ``method_options={"tie_seed": ...}``; otherwise pass ``tie_seed``
to ``disrupt`` or ``sweep``.

Single OD pair
--------------

This network has a direct ``A -> B`` link with cost ``10`` and an indirect
``A -> C -> B`` path with total cost ``8``. Allocation chooses the lower-cost
indirect path.

>>> import pandas as pd
>>> from transport_flow_model import Network, Demand, assign
>>> network = Network.from_dataframe(
...     pd.DataFrame(
...         {
...             "from_node": ["A", "A", "C"],
...             "to_node": ["B", "C", "B"],
...             "link_id": ["AB", "AC", "CB"],
...             "cost": [10, 3, 5],
...             "capacity": [100, 100, 100],
...         }
...     )
... )
>>> demand = Demand.from_dataframe(
...     pd.DataFrame(
...         {
...             "origin_id": ["A"],
...             "destination_id": ["B"],
...             "flow": [7],
...         }
...     )
... )
>>> result = assign(network, demand, "sequential", include_paths=True)

``result.paths`` records the path, its cost, and the flow assigned to it.

>>> [
...     {**row, "link_path": list(row["link_path"])}
...     for row in result.paths.to_pandas().to_dict("records")
... ]
[{'origin_id': 'A', 'destination_id': 'B', 'flow': 7.0, 'link_path': ['AC', 'CB'], 'cost': 8.0}]

``result.link_flows`` aggregates those path flows onto every link. The direct
link is retained with zero flow because it was unused — the table always
covers the whole network, in network link order.

>>> result.link_flows.to_pandas().set_index("link_id")["flow"].to_dict()
{'AB': 0.0, 'AC': 7.0, 'CB': 7.0}

``result.skims`` gives the cost of reaching each destination, and all demand
was assigned, so ``unassigned`` is empty.

>>> result.skims.to_pandas().to_dict("records")
[{'origin_id': 'A', 'destination_id': 'B', 'cost': 8.0}]
>>> result.unassigned.num_rows
0

Sum link attributes along paths
-------------------------------

Paths are often wanted for their totals: time, distance or any other link
attribute summed along each path. ``path_attributes`` adds one column per
attribute to ``result.paths``, computed inside the package rather than by
splitting the path lists:

>>> timed = Network.from_dataframe(
...     pd.DataFrame(
...         {
...             "from_node": ["A", "A", "C"],
...             "to_node": ["B", "C", "B"],
...             "link_id": ["AB", "AC", "CB"],
...             "cost": [10, 3, 5],
...             "minutes": [12.0, 4.0, 6.0],
...             "km": [9.0, 3.0, 5.5],
...         }
...     )
... )
>>> result = assign(
...     timed, demand, include_paths=True, path_attributes=["minutes", "km"]
... )
>>> result.paths.select(["origin_id", "cost", "minutes", "km"]).to_pylist()
[{'origin_id': 'A', 'cost': 8.0, 'minutes': 10.0, 'km': 8.5}]

:func:`~transport_flow_model.disrupt` and :func:`~transport_flow_model.sweep`
take the same option for their rerouted and repriced paths, and
:func:`~transport_flow_model.sum_link_attributes` works on any path table.

Paths as link positions
-----------------------

``path_ids="index"``, every method writes them as ``link_index_path``:
``path_ids="index"``, ``"sequential"`` writes them as ``link_index_path``:
lists of link positions in network link order (``int32``), about a quarter
the size of string link ids. One row per link is then a cheap
``pyarrow.compute.list_flatten``, and the ids are a ``take`` away:

>>> import pyarrow.compute as pc
>>> indexed = assign(network, demand, include_paths=True, path_ids="index")
>>> indexed.paths["link_index_path"].to_pylist()
[[1, 2]]
>>> links = network.to_table()
>>> links["link_id"].take(pc.list_flatten(indexed.paths["link_index_path"])).to_pylist()
['AC', 'CB']

:func:`~transport_flow_model.paths_to_ids` and
:func:`~transport_flow_model.paths_to_index` convert whole tables either way.
:func:`~transport_flow_model.disrupt` and :func:`~transport_flow_model.sweep`
accept either form as the baseline and return rerouted and repriced paths in
the same form.

Demand classes
--------------

Demand often comes in classes that share the network but are reported
separately, such as trip purposes. Name their columns in ``classes``: each
OD pair is routed on its total, and ``paths`` and ``unassigned`` come back
split by class in proportion to the pair's demand in each. The split is
exact, since all of a pair's paths and any remainder are scaled alike.

>>> by_purpose = Demand.from_dataframe(
...     pd.DataFrame(
...         {
...             "origin_id": ["A", "A"],
...             "destination_id": ["B", "B"],
...             "flow": [5, 2],
...             "purpose": ["work", "school"],
...         }
...     )
... )
>>> result = assign(network, by_purpose, include_paths=True, classes=["purpose"])
>>> result.paths.select(["origin_id", "purpose", "flow", "cost"]).to_pylist()
[{'origin_id': 'A', 'purpose': 'work', 'flow': 5.0, 'cost': 8.0}, {'origin_id': 'A', 'purpose': 'school', 'flow': 2.0, 'cost': 8.0}]

:func:`~transport_flow_model.disrupt` and :func:`~transport_flow_model.sweep`
split their rerouted, repriced, isolated and per-pair loss tables by the same
classes when the baseline has them; their summaries stay totals.

Split paths into rides
----------------------

Some costs are not sums over links. A stage fare depends on where a bus ride
starts and ends; a boarding charge applies once per ride.
:func:`~transport_flow_model.path_runs` splits each path into runs of
consecutive links that share a key, such as ``route_id``, with any link
attribute at the first and last link of each run and any attribute summed
over it. Links whose key is null (walks, boarding and alighting links) end a
run. ``first`` and ``last`` take the value at the run's literal first and
last link, null if that link has none; with ``skip_nulls=True`` they take the
first and last value present instead, for attributes only some links carry,
such as stages set only at fare-stage stops:

>>> import pyarrow as pa
>>> from transport_flow_model import path_runs
>>> rides = pa.table(
...     {
...         "link_id": ["walk", "b1", "b2", "b3"],
...         "route_id": [None, "42", "42", "77"],
...         "stage_from": [None, 1, 2, 5],
...         "stage_to": [None, 2, 3, 6],
...     }
... )
>>> journey = pa.table({"link_path": [["walk", "b1", "b2", "b3"]]})
>>> runs = path_runs(journey, rides, "route_id", first=["stage_from"], last=["stage_to"])
>>> runs.select(["route_id", "first_stage_from", "last_stage_to"]).to_pylist()
[{'route_id': '42', 'first_stage_from': 1, 'last_stage_to': 3}, {'route_id': '77', 'first_stage_from': 5, 'last_stage_to': 6}]

Join the runs to a fare table on route and stages, sum by ``path_row``, and
join that to ``paths``.
