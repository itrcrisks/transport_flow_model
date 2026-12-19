Assign Demand to Least-Cost Paths
=================================

:func:`~transport_flow_model.assign` with ``method="sequential"`` puts each
OD pair's demand on its least-cost path, one pair at a time. The result
holds the aggregate link flows, a cost per OD pair, any demand that could
not be assigned, and — when asked for — the paths themselves.

This is a single all-or-nothing pass: it takes no account of the congestion
the assigned flow itself causes. For a solution where no traveller can
improve their own cost by switching route, see :doc:`../explanation/equilibrium`.

Single OD pair
--------------

This network has a direct ``A -> B`` edge with cost ``10`` and an indirect
``A -> C -> B`` path with total cost ``8``. Allocation chooses the lower-cost
indirect path.

>>> import pandas as pd
>>> from transport_flow_model import Network, Demand, assign
>>> network = Network.from_dataframe(
...     pd.DataFrame(
...         {
...             "edge_from": ["A", "A", "C"],
...             "edge_to": ["B", "C", "B"],
...             "edge_id": ["AB", "AC", "CB"],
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
...             "value": [7],
...         }
...     )
... )
>>> result = assign(network, demand, "sequential", include_paths=True)

``result.paths`` records the path, its cost, and the flow assigned to it.

>>> [
...     {**row, "edge_path": list(row["edge_path"])}
...     for row in result.paths.to_pandas().to_dict("records")
... ]
[{'origin_id': 'A', 'destination_id': 'B', 'flow': 7.0, 'edge_path': ['AC', 'CB'], 'cost': 8.0}]

``result.link_flows`` aggregates those path flows onto every link. The direct
edge is retained with zero flow because it was unused — the table always
covers the whole network, in network link order.

>>> result.link_flows.to_pandas().set_index("edge_id")["flow"].to_dict()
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
...             "edge_from": ["A", "A", "C"],
...             "edge_to": ["B", "C", "B"],
...             "edge_id": ["AB", "AC", "CB"],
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

``path_ids="index"``, every method writes them as ``edge_index_path``:
``path_ids="index"``, ``"sequential"`` writes them as ``edge_index_path``:
lists of link positions in network link order (``int32``), about a quarter
the size of string link ids. One row per link is then a cheap
``pyarrow.compute.list_flatten``, and the ids are a ``take`` away:

>>> import pyarrow.compute as pc
>>> indexed = assign(network, demand, include_paths=True, path_ids="index")
>>> indexed.paths["edge_index_path"].to_pylist()
[[1, 2]]
>>> links = network.to_table()
>>> links["edge_id"].take(pc.list_flatten(indexed.paths["edge_index_path"])).to_pylist()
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
...             "value": [5, 2],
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
