Criticality and Rerouting Losses
================================

A rerouting loss is what a disruption costs the flows that survive it: for
each OD pair, the extra cost per trip of its new route, times the trips that
took it. Demand with no remaining path at all is not a loss — it is
*isolated*, counted separately, because no finite cost describes it.

Per-OD losses
-------------

Two OD pairs share the ``A -> B -> C`` corridor; one continues to ``D``.

>>> import pandas as pd
>>> from transport_flow_model import Network, Demand, Scenario, assign, disrupt
>>> network = Network.from_dataframe(
...     pd.DataFrame(
...         {
...             "from_node": ["A", "B", "A", "C", "A"],
...             "to_node": ["B", "C", "C", "D", "D"],
...             "link_id": ["AB", "BC", "AC", "CD", "AD"],
...             "cost": [1, 1, 5, 1, 9],
...             "capacity": [100, 100, 100, 100, 100],
...         }
...     )
... )
>>> demand = Demand.from_dataframe(
...     pd.DataFrame(
...         {
...             "origin_id": ["A", "A"],
...             "destination_id": ["C", "D"],
...             "flow": [10, 4],
...         }
...     )
... )
>>> base = assign(network, demand, "sequential", include_paths=True)
>>> results = disrupt(
...     network,
...     [
...         Scenario.remove_links("AB_fails", ["AB"]),
...         Scenario.remove_links("CD_fails", ["CD"]),
...     ],
...     base=base,
... )

Losing ``AB`` pushes both pairs onto costlier routes. ``losses`` reports one
row per affected OD pair: the rerouted ``flow``, the cost per trip before
(``initial_cost``) and after (``disrupted_cost``), and ``rerouting_loss``,
the flow times their difference.

>>> results.results[0].losses.to_pandas().to_dict("records")
[{'origin_id': 'A', 'destination_id': 'C', 'flow': 10.0, 'initial_cost': 2.0, 'disrupted_cost': 5.0, 'rerouting_loss': 30.0}, {'origin_id': 'A', 'destination_id': 'D', 'flow': 4.0, 'initial_cost': 3.0, 'disrupted_cost': 6.0, 'rerouting_loss': 12.0}]

Losing ``CD`` affects only the pair that used it, but hurts each of its
trips more: the detour to ``D`` costs ``9`` against a baseline of ``3``.

>>> results.results[1].losses.to_pandas().to_dict("records")
[{'origin_id': 'A', 'destination_id': 'D', 'flow': 4.0, 'initial_cost': 3.0, 'disrupted_cost': 9.0, 'rerouting_loss': 24.0}]

When capacity limits split a pair's baseline flow over several paths, its
``initial_cost`` is its mean baseline cost per trip, weighted by the flow on
each path, over all its paths, not only those the failure cut. Likewise
``disrupted_cost`` is the flow-weighted mean over the pair's new paths.
That understates the loss of trips moved off the pair's cheapest path:
with ``loss_baseline="affected"``, ``initial_cost`` is the mean over only
the paths whose trips were rerouted or repriced, so each trip is compared
with the path it was on.

Cost changes
------------

A scenario that raises or lowers link costs without removing them produces
*repriced* flow: demand that keeps its path but now pays a different price.
Repriced flow counts in ``losses`` (its ``initial_cost`` is still the
baseline cost) and is summed separately as ``repriced_flow`` in
``summary()``.
Whether such flow should also reroute is your choice: by default it stays put,
which measures the cost of a diversion to travellers who cannot change route,
and ``on_cost_change="reroute"`` lets it switch to a cheaper path. See
:doc:`../how-to/evaluate-disruptions`.

Ranking scenarios
-----------------

``summary()`` aggregates every scenario into one table — the usual starting
point for a criticality ranking.

>>> results.summary().to_pandas().to_dict("records")
[{'scenario_id': 'AB_fails', 'rerouted_flow': 14.0, 'isolated_flow': 0.0, 'rerouting_loss': 42.0, 'repriced_flow': 0.0}, {'scenario_id': 'CD_fails', 'rerouted_flow': 4.0, 'isolated_flow': 0.0, 'rerouting_loss': 24.0, 'repriced_flow': 0.0}]

Note how the ranking depends on the criterion. ``AB_fails`` costs more in
total (42 against 24) because it disturbs more traffic, 14 trips against 4;
but each disturbed trip is hit harder by ``CD_fails``, 6 extra against 3.
Which link is "more critical" is a question about the ranking criterion, not
one the model answers for you: the columns are reported separately so you
can choose, and ``rerouting_loss / rerouted_flow`` gives the loss per
rerouted trip. ``isolated_flow`` in particular does not belong in a cost total, since
demand that can no longer reach its destination has no rerouting cost at all.

Losses compare against the baseline you passed in, so that baseline decides
what the numbers mean. A single all-or-nothing pass, as used here, prices
detours at free-flow cost and takes no account of the congestion the
rerouted traffic itself creates. For a baseline where no traveller can
improve their own route, see :doc:`equilibrium`.
