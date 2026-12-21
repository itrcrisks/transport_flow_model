Evaluate Disruption Scenarios
=============================

:func:`~transport_flow_model.disrupt` takes a baseline assignment and a set
of :class:`~transport_flow_model.Scenario` objects, and for each scenario
reroutes the baseline flows whose path used a removed link. Flows that did
not use one are left alone — that is what makes a scenario sweep affordable.

Each :class:`~transport_flow_model.ScenarioResult` separates rerouted flow,
isolated demand, updated link totals, and the rerouting loss per OD pair.
The baseline must carry paths, so assign it with ``include_paths=True``.

Isolated demand
---------------

If a failed link removes the only available path, the affected demand
appears in ``isolated`` and no rerouted flow is returned.

>>> import pandas as pd
>>> from transport_flow_model import Network, Demand, Scenario, assign, disrupt
>>> network = Network.from_dataframe(
...     pd.DataFrame(
...         {
...             "from_node": ["A", "B"],
...             "to_node": ["B", "C"],
...             "link_id": ["AB", "BC"],
...             "cost": [1, 1],
...             "capacity": [100, 100],
...         }
...     )
... )
>>> demand = Demand.from_dataframe(
...     pd.DataFrame(
...         {
...             "origin_id": ["A"],
...             "destination_id": ["C"],
...             "flow": [10],
...         }
...     )
... )
>>> base = assign(network, demand, "sequential", include_paths=True)
>>> results = disrupt(network, [Scenario.remove_links("AB_fails", ["AB"])], base=base)
>>> isolated = results.results[0]
>>> isolated.rerouted.num_rows
0
>>> isolated.isolated.to_pandas().to_dict("records")
[{'origin_id': 'A', 'destination_id': 'C', 'flow': 10.0, 'reason': 'no_path'}]

Rerouting to an alternative path
--------------------------------

If an alternative path exists, the affected flow is rerouted. Comparing the
original path cost with the disrupted one gives the rerouting loss.

>>> reroute_network = Network.from_dataframe(
...     pd.DataFrame(
...         {
...             "from_node": ["A", "B", "A"],
...             "to_node": ["B", "C", "C"],
...             "link_id": ["AB", "BC", "AC"],
...             "cost": [1, 1, 5],
...             "capacity": [100, 100, 100],
...         }
...     )
... )
>>> base = assign(reroute_network, demand, "sequential", include_paths=True)
>>> results = disrupt(
...     reroute_network, [Scenario.remove_links("AB_fails", ["AB"])], base=base
... )
>>> result = results.results[0]
>>> [
...     {**row, "link_path": list(row["link_path"])}
...     for row in result.rerouted.to_pandas().to_dict("records")
... ]
[{'origin_id': 'A', 'destination_id': 'C', 'flow': 10.0, 'link_path': ['AC'], 'cost': 5.0}]
>>> result.losses.to_pandas().to_dict("records")
[{'origin_id': 'A', 'destination_id': 'C', 'flow': 10.0, 'initial_cost': 2.0, 'disrupted_cost': 5.0, 'rerouting_loss': 30.0}]
>>> result.link_flows.to_pandas().set_index("link_id")["flow"].to_dict()
{'AB': 0.0, 'BC': 0.0, 'AC': 10.0}

Unaffected flows stay on the network
------------------------------------

Only flows whose path includes a failed link are rerouted. Others remain in
the returned link totals.

>>> partial_network = Network.from_dataframe(
...     pd.DataFrame(
...         {
...             "from_node": ["A", "B", "A", "C"],
...             "to_node": ["B", "C", "C", "D"],
...             "link_id": ["AB", "BC", "AC", "CD"],
...             "cost": [1, 1, 5, 1],
...             "capacity": [100, 100, 100, 100],
...         }
...     )
... )
>>> partial_demand = Demand.from_dataframe(
...     pd.DataFrame(
...         {
...             "origin_id": ["A", "C"],
...             "destination_id": ["C", "D"],
...             "flow": [10, 4],
...         }
...     )
... )
>>> base = assign(partial_network, partial_demand, "sequential", include_paths=True)
>>> partial = disrupt(
...     partial_network, [Scenario.remove_links("AB_fails", ["AB"])], base=base
... ).results[0]
>>> partial.link_flows.to_pandas().set_index("link_id")["flow"].to_dict()
{'AB': 0.0, 'BC': 0.0, 'AC': 10.0, 'CD': 4.0}

A scenario whose links carried no baseline flow at all cannot change
anything, so it is skipped rather than evaluated, and named in ``skipped``.

>>> results = disrupt(
...     partial_network, [Scenario.remove_links("CD_fails", ["AC"])], base=base
... )
>>> results.results, [scenario.id for scenario in results.skipped]
((), ['CD_fails'])

Capacity-constrained rerouting
------------------------------

Rerouting is capacity constrained by default. If the alternative path has
room for only part of the affected flow, the residual demand is isolated.

>>> capacity_network = Network.from_dataframe(
...     pd.DataFrame(
...         {
...             "from_node": ["A", "B", "A", "D"],
...             "to_node": ["B", "C", "D", "C"],
...             "link_id": ["AB", "BC", "AD", "DC"],
...             "cost": [1, 1, 3, 3],
...             "capacity": [15, 15, 10, 10],
...         }
...     )
... )
>>> capacity_demand = Demand.from_dataframe(
...     pd.DataFrame(
...         {
...             "origin_id": ["A"],
...             "destination_id": ["C"],
...             "flow": [15],
...         }
...     )
... )
>>> base = assign(
...     capacity_network,
...     capacity_demand,
...     "sequential",
...     include_paths=True,
...     capacity_constrained=True,
... )
>>> capacity_result = disrupt(
...     capacity_network, [Scenario.remove_links("AB_fails", ["AB"])], base=base
... ).results[0]
>>> [
...     {**row, "link_path": list(row["link_path"])}
...     for row in capacity_result.rerouted.to_pandas().to_dict("records")
... ]
[{'origin_id': 'A', 'destination_id': 'C', 'flow': 10.0, 'link_path': ['AD', 'DC'], 'cost': 6.0}]
>>> capacity_result.isolated.to_pandas().to_dict("records")
[{'origin_id': 'A', 'destination_id': 'C', 'flow': 5.0, 'reason': 'capacity'}]
>>> capacity_result.link_flows.to_pandas().set_index("link_id")["flow"].to_dict()
{'AB': 0.0, 'BC': 0.0, 'AD': 10.0, 'DC': 10.0}

Model links that cost more, not only links that fail
----------------------------------------------------

A scenario can also keep links open but change their cost, for example buses
on a diversion. ``Scenario.from_changes`` combines removed links (``remove``),
new absolute costs (``cost``) and factors on the baseline cost
(``cost_scale``). Here ``A -> D`` uses ``AB, BD`` and ``C -> D`` uses ``CD``.
Removing ``BD`` would send ``A -> D`` along ``AC, CD`` (cost 4), but the
scenario also makes ``CD`` cost 10, so the cheapest detour is the direct link
``AD`` (cost 5). ``C -> D`` stays on ``CD`` at the new cost.

>>> import transport_flow_model as tfm
>>> links = pd.DataFrame(
...     {
...         "from_node": ["A", "B", "A", "C", "A"],
...         "to_node": ["B", "D", "C", "D", "D"],
...         "link_id": ["AB", "BD", "AC", "CD", "AD"],
...         "cost": [1, 1, 2, 2, 5],
...         "capacity": [100, 100, 100, 100, 100],
...     }
... )
>>> cost_demand = tfm.Demand(
...     pd.DataFrame(
...         {"origin_id": ["A", "C"], "destination_id": ["D", "D"], "flow": [10, 3]}
...     )
... )
>>> cost_base = tfm.assign(
...     tfm.Network(links),
...     cost_demand,
...     include_paths=True,
...     capacity_constrained=True,
... )
>>> scenario = tfm.Scenario.from_changes("diversion", remove=["BD"], cost={"CD": 10})
>>> results = tfm.disrupt(tfm.Network(links), [scenario], cost_base)
>>> (result,) = results.results
>>> result.rerouted.to_pylist()
[{'origin_id': 'A', 'destination_id': 'D', 'flow': 10.0, 'link_path': ['AD'], 'cost': 5.0}]
>>> result.repriced.to_pylist()
[{'origin_id': 'C', 'destination_id': 'D', 'flow': 3.0, 'link_path': ['CD'], 'cost': 10.0, 'base_row': 1}]
>>> result.losses.select(["origin_id", "initial_cost", "disrupted_cost", "rerouting_loss"]).to_pylist()
[{'origin_id': 'A', 'initial_cost': 2.0, 'disrupted_cost': 5.0, 'rerouting_loss': 30.0}, {'origin_id': 'C', 'initial_cost': 2.0, 'disrupted_cost': 10.0, 'rerouting_loss': 24.0}]
>>> results.summary().to_pylist()
[{'scenario_id': 'diversion', 'rerouted_flow': 10.0, 'isolated_flow': 0.0, 'rerouting_loss': 54.0, 'repriced_flow': 3.0}]

The two kinds of flow are treated differently:

- Flows whose baseline path uses a removed link are rerouted using the
  scenario's changed costs.
- Flows whose baseline path uses a link whose cost changed, but no removed
  link, keep their path by default. They are listed in
  ``ScenarioResult.repriced`` with their new path cost (the baseline path cost
  plus the cost changes along it) and ``base_row``, the row of the
  baseline's ``paths`` each one is; they are included in ``losses``.
- ``initial_cost`` in ``losses`` is the pair's mean baseline cost per
  trip (over all its paths; with ``loss_baseline="affected"``, over the
  rerouted and repriced ones), and ``rerouting_loss`` is the pair's flow times the extra cost per
  trip, rerouted and repriced flow together.

Reroute flows on links whose cost changed
-----------------------------------------

Pass ``on_cost_change="reroute"`` to reroute the repriced flows as well; the
changed links stay available. Making ``BD`` cost 10 then moves ``A -> D``
onto ``AC, CD``:

>>> dearer = tfm.Scenario.from_changes("dearer", cost={"BD": 10})
>>> (moved,) = tfm.disrupt(
...     tfm.Network(links), [dearer], cost_base, on_cost_change="reroute"
... ).results
>>> moved.rerouted.select(["origin_id", "link_path", "cost"]).to_pylist()
[{'origin_id': 'A', 'link_path': ['AC', 'CD'], 'cost': 4.0}]
>>> moved.repriced.num_rows
0

With ``skip_unaffected=True`` (the default), a scenario is skipped when none of
its removed or changed links carries baseline flow. Deltas on attributes other
than ``cost``, such as ``capacity``, raise ``NotImplementedError``.

Many scenarios at once
----------------------

A criticality analysis fails each asset in turn: thousands of small
scenarios. :func:`~transport_flow_model.sweep` evaluates them as
:func:`~transport_flow_model.disrupt` does, but parses the baseline paths
once, runs scenarios in parallel (``threads``, default one per core), and
returns one summary row per scenario instead of full tables:

>>> network = tfm.Network(links)
>>> base = tfm.assign(
...     network, cost_demand, include_paths=True, capacity_constrained=True
... )
>>> swept = tfm.sweep(
...     network,
...     [
...         tfm.Scenario.remove_links("lose_BD", ["BD"]),
...         tfm.Scenario.remove_links("lose_AC", ["AC"]),
...         tfm.Scenario.from_changes("diversion", remove=["BD"], cost={"CD": 10}),
...     ],
...     base,
... )
>>> swept.summary.select(
...     ["scenario_id", "evaluated", "affected_flow", "rerouted_flow", "rerouting_loss"]
... ).to_pylist()
[{'scenario_id': 'lose_BD', 'evaluated': True, 'affected_flow': 10.0, 'rerouted_flow': 10.0, 'rerouting_loss': 20.0}, {'scenario_id': 'lose_AC', 'evaluated': False, 'affected_flow': 0.0, 'rerouted_flow': 0.0, 'rerouting_loss': 0.0}, {'scenario_id': 'diversion', 'evaluated': True, 'affected_flow': 13.0, 'rerouted_flow': 10.0, 'rerouting_loss': 54.0}]

``lose_AC`` was skipped (``evaluated`` is false): no baseline flow uses
``AC``. The totals equal those of ``disrupt(...).summary()``.

``measures`` names further link columns, such as travel time or distance, to
report a loss in alongside the cost loss: ``measures=["minutes"]`` adds a
``minutes_loss`` column, the extra minutes over the rerouted and repriced
trips. Routes still follow ``cost``. A scenario can change a measure on a
link with a :class:`~transport_flow_model.LinkDelta` on that column, for
example a bus diversion that takes longer:
``LinkDelta("CD", "minutes", value=7.0)``.

``detail=True`` also returns each scenario's
:class:`~transport_flow_model.ScenarioResult`, as from ``disrupt``
(``swept.details[scenario_id]``): its rerouted, isolated, repriced and
per-pair loss tables and the links whose flow changed. Its whole link table,
``link_flows``, is built only when read, so a detailed sweep of many
scenarios stays small.

``detail="pairs"`` returns the per-pair tables only, ``losses`` and
``isolated``, without the rerouted and repriced paths: about twice as quick
as full detail, and much smaller. With ``measures``, ``losses`` then has
each pair's mean per trip before and after (``minutes_initial``,
``minutes_disrupted``) and the change summed over its trips
(``minutes_loss``), which is what a per-pair impact analysis needs.

For a detailed run over many scenarios, :func:`~transport_flow_model.sweep_iter`
yields each scenario's summary row and result in turn, evaluating them in
parallel chunks, so only one chunk is held in memory at a time:

.. code-block:: python

    for row, result in tfm.sweep_iter(network, scenarios, base, detail="pairs"):
        write(row["scenario_id"], result.losses)  # then let it go

Congested baselines
-------------------

A baseline from a method that responds to congestion (``"congestion"`` or
``"msa"``) records the link costs at its final flows as ``congested_cost``
in its link flows, and prices its paths at them. Rerouting from it uses
those costs, held fixed: a detour onto a road that was busy in the baseline
pays the busy road's cost, although the rerouted trips do not themselves
add to it. Scenario cost changes apply on top.

Rerouting also reads ``capacity`` the way the baseline did, unless
``capacity_constrained`` says otherwise: as a hard limit if the baseline was
assigned with ``capacity_constrained=True`` (or without saying, as before),
and never for ``"msa"``, where capacity only shapes the cost curve.

Reroute by reassigning
----------------------

At fixed costs, rerouted trips do not congest the links they move onto.
``reroute="reassign"`` instead re-runs the baseline's own method
(``"congestion"`` or ``"msa"``, with its options) for the affected trips,
with every other trip's flow on the network as background. Detours then
congest the links they take, and the trips already on those links pay for
it: each result's ``spillover`` table holds, per OD pair that kept its
paths, the change in its cost, and ``summary()`` gains a ``spillover_loss``
column.

>>> import warnings
>>> roads = tfm.Network(
...     pd.DataFrame(
...         {
...             "from_node": ["A", "A", "C", "C"],
...             "to_node": ["B", "B", "B", "A"],
...             "link_id": ["fast", "slow", "cut", "ca"],
...             "cost": [1.0, 3.0, 0.5, 0.1],
...             "capacity": [10.0, 1e9, 1e9, 1e9],
...             "alpha": [1.0, 0.0, 0.0, 0.0],
...             "beta": [1.0, 1.0, 1.0, 1.0],
...         }
...     )
... )
>>> trips = tfm.Demand(
...     pd.DataFrame(
...         {"origin_id": ["A", "C"], "destination_id": ["B", "B"], "flow": [10.0, 6.0]}
...     )
... )
>>> with warnings.catch_warnings():
...     warnings.simplefilter("ignore")
...     equilibrium = tfm.assign(
...         roads, trips, "msa", include_paths=True, max_iterations=50
...     )
>>> lose_cut = [tfm.Scenario.remove_links("cut", ["cut"])]
>>> fixed = tfm.disrupt(roads, lose_cut, base=equilibrium).summary()
>>> round(fixed["rerouting_loss"][0].as_py(), 6)
9.6
>>> reassigned = tfm.disrupt(
...     roads, lose_cut, base=equilibrium, reroute="reassign"
... ).summary()
>>> [round(reassigned[c][0].as_py(), 6) for c in ("rerouting_loss", "spillover_loss")]
[13.2, 6.0]

At fixed costs the 6 trips from ``C`` detour onto ``fast`` at its baseline
cost of 2. Reassigned, they push it to 2.6, so their detour costs more, and
the 10 trips from ``A`` already on ``fast`` pay 0.6 each more: the
spillover. Spillover can also be negative, where trips that used the
failed link leave other links emptier.

Reassigning supports removals only: a scenario that changes link costs
raises :class:`NotImplementedError`, as the method's cost model sets them.
It runs one assignment per scenario, so it is much slower than rerouting at
fixed costs, and :func:`~transport_flow_model.sweep` does not offer it.

Comparing scenarios is the subject of :doc:`../explanation/criticality-and-losses`.
