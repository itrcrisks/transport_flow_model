Constrain Assignment by Capacity
================================

When several OD pairs are assigned, ``link_flows`` aggregates their flows on
shared links.

Capacity-constrained assignment
(``assign(..., capacity_constrained=True)``) limits each assignment to the
link capacity still available and reports residual demand in
``unassigned``.

Shared links
------------

The two OD pairs below both use edge ``BC`` on their least-cost path.

>>> import pandas as pd
>>> from transport_flow_model import Network, Demand, assign
>>> network = Network.from_dataframe(
...     pd.DataFrame(
...         {
...             "edge_from": ["A", "B", "A", "C", "B"],
...             "edge_to": ["B", "C", "C", "D", "D"],
...             "edge_id": ["AB", "BC", "AC", "CD", "BD"],
...             "cost": [1, 2, 5, 1, 10],
...             "capacity": [100, 100, 100, 100, 100],
...         }
...     )
... )
>>> demand = Demand.from_dataframe(
...     pd.DataFrame(
...         {
...             "origin_id": ["A", "B"],
...             "destination_id": ["C", "D"],
...             "value": [10, 6],
...         }
...     )
... )
>>> result = assign(network, demand, "sequential", include_paths=True)
>>> [
...     {**row, "edge_path": list(row["edge_path"])}
...     for row in result.paths.to_pandas().to_dict("records")
... ]
[{'origin_id': 'A', 'destination_id': 'C', 'flow': 10.0, 'edge_path': ['AB', 'BC'], 'cost': 3.0}, {'origin_id': 'B', 'destination_id': 'D', 'flow': 6.0, 'edge_path': ['BC', 'CD'], 'cost': 3.0}]
>>> result.link_flows.to_pandas().set_index("edge_id")["flow"].to_dict()
{'AB': 10.0, 'BC': 16.0, 'AC': 0.0, 'CD': 6.0, 'BD': 0.0}

Fair bottleneck sharing
-----------------------

With capacity constraints enabled, flows that need the same bottleneck link
share its available capacity proportionally. Here both OD pairs request
``10`` units through ``CD``, but ``CD`` has capacity ``10``. Each pair
receives ``5`` and leaves ``5`` unassigned.

>>> bottleneck_network = Network.from_dataframe(
...     pd.DataFrame(
...         {
...             "edge_from": ["A", "B", "C"],
...             "edge_to": ["C", "C", "D"],
...             "edge_id": ["AC", "BC", "CD"],
...             "cost": [1, 1, 1],
...             "capacity": [100, 100, 10],
...         }
...     )
... )
>>> bottleneck_demand = Demand.from_dataframe(
...     pd.DataFrame(
...         {
...             "origin_id": ["A", "B"],
...             "destination_id": ["D", "D"],
...             "value": [10, 10],
...         }
...     )
... )
>>> constrained = assign(
...     bottleneck_network,
...     bottleneck_demand,
...     "sequential",
...     capacity_constrained=True,
...     include_paths=True,
... )
>>> [
...     {**row, "edge_path": list(row["edge_path"])}
...     for row in constrained.paths.to_pandas()
...     .sort_values(["origin_id", "destination_id"])
...     .to_dict("records")
... ]
[{'origin_id': 'A', 'destination_id': 'D', 'flow': 5.0, 'edge_path': ['AC', 'CD'], 'cost': 2.0}, {'origin_id': 'B', 'destination_id': 'D', 'flow': 5.0, 'edge_path': ['BC', 'CD'], 'cost': 2.0}]
>>> constrained.unassigned.to_pandas().sort_values(
...     ["origin_id", "destination_id"]
... ).to_dict("records")
[{'origin_id': 'A', 'destination_id': 'D', 'value': 5.0, 'reason': 'capacity'}, {'origin_id': 'B', 'destination_id': 'D', 'value': 5.0, 'reason': 'capacity'}]
>>> constrained.link_flows.to_pandas().set_index("edge_id")["flow"].to_dict()
{'AC': 5.0, 'BC': 5.0, 'CD': 10.0}

Each unassigned row says why: ``capacity`` here, as a path exists but its
links are full; ``no_path`` when the destination cannot be reached at all;
and ``tolerance``, ``max_rounds`` or ``stopped`` for demand the options
below leave out.

This is a heuristic, and an order-dependent one: demand is taken pair by
pair, so which pair gets the last of a scarce link depends on the order the
pairs arrive in. It answers "how much of this demand fits", not "where would
traffic settle" — that is :doc:`../explanation/equilibrium`.

Existing link loads
-------------------

Flow already on the network before an assignment, such as trips of another
kind assigned first, counts as capacity taken: capacity-constrained
assignment only loads what fits in the rest. Give it as a
``background_flow`` link column (a ``flow`` column works the same way), or
pass the earlier result as ``assign(..., background=earlier)``. The link
flows then come back in three columns: ``background_flow``,
``assigned_flow`` (this assignment's) and ``flow``, their sum.

>>> loaded_network = Network.from_dataframe(
...     pd.DataFrame(
...         {
...             "edge_from": ["A"],
...             "edge_to": ["B"],
...             "edge_id": ["AB"],
...             "cost": [1],
...             "capacity": [10],
...             "flow": [8],
...         }
...     )
... )
>>> extra_demand = Demand.from_dataframe(
...     pd.DataFrame(
...         {
...             "origin_id": ["A"],
...             "destination_id": ["B"],
...             "value": [2],
...         }
...     )
... )
>>> loaded = assign(
...     loaded_network, extra_demand, "sequential", capacity_constrained=True
... )
>>> loaded.link_flows.to_pandas().set_index("edge_id")["flow"].to_dict()
{'AB': 10.0}
>>> loaded.link_flows.select(["background_flow", "assigned_flow", "flow"]).to_pylist()
[{'background_flow': 8.0, 'assigned_flow': 2.0, 'flow': 10.0}]

Large runs: rounds, tolerances and threads
------------------------------------------

Capacity-constrained loading runs in rounds. Each round routes the demand
still pending on least-cost paths among links with capacity left, loads what
fits (scaling each pair down by the tightest link on its path), and carries
the rest to the next round. At least one link fills in every round, so the
number of rounds grows with the number of links that fill up. A network with
many capacity-limited links, such as bus and rail links in a multimodal
network, can take hundreds of rounds.

``result.rounds`` has one row per round: the pairs and flow pending at its
start, the origins searched, the flow loaded, the links that filled and the
time taken. Each round is also logged at INFO level by the
``transport_flow_model.assignment`` logger, or passed as a dict to a
``progress`` callback if you give one. Ctrl-C, or an exception raised by the
callback, stops the run after the current round.

>>> loaded.rounds.select(["round", "pairs_pending", "flow_loaded"]).to_pylist()
[{'round': 1, 'pairs_pending': 1, 'flow_loaded': 2.0}]

Three options bound the rounds. Demand they leave out is reported in
``result.unassigned`` and totalled in ``result.report``, a
:class:`~transport_flow_model.LoadingReport`:

- ``max_rounds`` stops after that many rounds
  (``report.flow_at_max_rounds``).
- ``residual_tolerance`` stops carrying a pair's remainder once it is at
  most that share of the pair's demand, and ``min_residual_flow`` once it is
  at most that flow (``report.flow_below_tolerance``). Thin demand, as
  from a gravity or radiation model on fine zones, otherwise keeps tiny
  remainders in play for many rounds.

A round only searches again for pairs whose path from the last round has a
link that has since filled (``pairs_routed`` in ``result.rounds``); the
others keep their path, which is still a least-cost one. Each search stops
once its destinations are settled, so local demand, as from a radiation
model, needs only small searches. The searches in a round run in parallel,
one thread per core by default; ``threads`` sets the number. Results do not
depend on it.

Leave ``include_paths`` off unless you need the paths, for example as a
baseline for :func:`~transport_flow_model.disrupt`: link flows and skims do
not need them, and on a large network the path lists are most of the
output.

``result.paths`` has one row per OD pair and path: a pair loaded on the same
path in several rounds has one row. Paths with string link ids are written
as ``large_string`` when they would pass the 2 GiB a ``string`` column can
hold.

Congestion and capacity together
--------------------------------

``"congestion"`` loads in rounds as ``"sequential"`` does, but recomputes
link costs from the flow loaded so far before each round, with a link cost
model such as :class:`~transport_flow_model.GeneralisedCost`. Busy roads get
dearer as they fill, so later rounds spread onto other routes, and with
``capacity_constrained`` links with hard limits still cannot be overfilled:

>>> from transport_flow_model import BPR, GeneralisedCost
>>> roads = Network.from_dataframe(
...     pd.DataFrame(
...         {
...             "edge_from": ["A", "A"],
...             "edge_to": ["B", "B"],
...             "edge_id": ["fast", "slow"],
...             "cost": [1.0, 1.8],
...             "capacity": [4.0, 100.0],
...             "alpha": [1.0, 0.0],
...             "beta": [1.0, 1.0],
...         }
...     )
... )
>>> trips = Demand.from_dataframe(
...     pd.DataFrame({"origin_id": ["A"], "destination_id": ["B"], "value": [8.0]})
... )
>>> priced = GeneralisedCost.from_network(roads, BPR.from_network(roads))
>>> sliced = assign(
...     roads,
...     trips,
...     "congestion",
...     cost_model=priced,
...     capacity_constrained=False,
...     slices=[0.25] * 4,
... )
>>> sliced.link_flows.to_pandas().set_index("edge_id")["flow"].to_dict()
{'fast': 4.0, 'slow': 4.0}

Each quarter of the trips goes all-or-nothing at the costs the quarters
before it left: the first two take ``fast``, whose cost rises from 1 to 1.5
to 2.0; the last two then take ``slow`` at 1.8. Without slices all 8 trips
would load at once, at the empty-network costs, onto ``fast``. Finer
``slices`` come closer to the equilibrium ``"msa"`` finds.

The result records ``congested_cost`` and ``congested_time`` per link, and
prices its paths at them; :func:`~transport_flow_model.disrupt` reroutes at
those costs. ``saturation_share`` and ``saturation_flow`` make links nearly
at capacity unattractive in later rounds. Without a ``cost_model``,
``"congestion"`` is the Li et al. (2026) Great Britain road model
(:class:`~transport_flow_model.Li2026GB`).

