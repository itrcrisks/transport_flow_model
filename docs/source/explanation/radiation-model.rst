The Radiation Model
===================

:class:`~transport_flow_model.RadiationModel` generates synthetic
origin-destination flow probabilities from location counts and network
distance. It exists for the common case where you have population or
employment at locations but no OD survey data at all.

To use it, see :doc:`../how-to/estimate-od-demand`.

What it models
--------------

The radiation model predicts flows from local opportunities and distance. It
treats travel as opportunity-seeking: a traveller takes the nearest
destination whose opportunities are good enough, so a destination competes
not only on its own attractiveness but against everything that lies between
it and the origin.

That intervening-opportunity term is what distinguishes it from a gravity
model. A gravity model decays flow with distance directly, and needs
parameters fitted to observed data to say how fast. The radiation model
derives the decay from the *distribution of opportunities in between*, which
is why it needs no calibration.

Mathematical foundation
-----------------------

.. math::

    P_{ij} = \frac{1}{1 - \frac{m_i}{M}} \cdot
             \frac{m_i \cdot m_j}{(m_i + s_{ij})(m_i + m_j + s_{ij})}

- :math:`P_{ij}` — probability of flow from location :math:`i` to :math:`j`
- :math:`m_i`, :math:`m_j` — relevance (population, employment) at origin
  and destination
- :math:`s_{ij}` — intervening opportunities: the total destination relevance
  of every other location :math:`k` at least as close to :math:`i` as
  :math:`j` is (:math:`d_{ik} \le d_{ij}`, excluding :math:`i` and :math:`j`)
- :math:`M` — total relevance across all locations

Distance enters only through :math:`s_{ij}`, as a ranking: what counts as "in
between" is decided by network distance, or any other impedance. The
``distance_threshold`` is separate. It is the maximum origin-to-destination
distance, beyond which probability is zero, and does not change which zones
are intervening. It is a statement about trip length, not a fitted parameter.

Separate origin and destination masses
--------------------------------------

For journeys to work, trips are produced by workers at home and attracted by
jobs, so origin and destination relevance can differ. :math:`m_i` is then the
origin mass; :math:`m_j` and :math:`s_{ij}` use the destination mass. Because
:math:`m_i` and :math:`s_{ij}` are added together, the two masses should be
in comparable units, for example jobs scaled to the same total as workers.

Normalisation
-------------

Three options set how probabilities are scaled:

- ``"finite"`` (the default of ``generate``) applies Simini's finite-size
  correction :math:`1 / (1 - m_i / M)`. It assumes a zone is never its own
  destination.
- ``"row"`` rescales each origin's probabilities to sum to one over the
  destinations it can reach, so all production is distributed. It is the
  default for ``flows``.
- ``"none"`` applies the formula as is.

Trips within a zone
-------------------

By default a zone is never its own destination. With ``include_self=True`` the
origin also competes as a destination, at the intrazonal impedance on the
diagonal of the impedance matrix (for example, a mean travel time within the
zone). The model then decides how many trips stay in the zone, rather than the
user fixing a share. The origin's own destination mass is never counted as an
intervening opportunity. This needs ``"row"`` or ``"none"`` normalisation,
since the finite-size correction assumes no within-zone trips.

The extended radiation model
----------------------------

The ``alpha`` parameter selects the extended radiation model of Yang et al.
(2014), which adds a scale parameter :math:`\alpha`. Smaller values weaken the
effect of intervening opportunities and give longer trips; the paper finds
values near zero for zones smaller than about 10 km and larger values for
larger zones. Unlike the original model, :math:`\alpha` is meant to be
calibrated, and the extended model needs ``"row"`` or ``"none"``
normalisation. ``None`` (the default) is the original model.

Being parameter-free
--------------------

There is no calibration step and no random component. The same inputs always
produce the same probabilities, which makes results reproducible and makes
the model portable to regions with no survey data to fit against — the
property that motivates using it here, since infrastructure risk analysis
often targets exactly those regions.

The cost is that the original model cannot be tuned to match a known matrix.
Where OD survey data exists, a calibrated model will fit it better; the
radiation model is what you reach for when there is nothing to calibrate
against.

Some choices remain open, because the model depends only on the *order* in
which destinations are ranked by impedance. These are which impedance to rank
by, the ``max_impedance`` cut-off, the origin mass, whether trips may stay
within a zone, and optionally :math:`\alpha`. Where observed flows exist only
between larger areas, such as a census table between districts, these choices
can be ranked by fit to the aggregates
(:ref:`calibrating <calibrate-radiation>`), and the matrix scaled to match them
(:ref:`constraining <constrain-aggregate>`). The common part of commuters (CPC)
measures the fit: 1 means identical matrices, 0 means no overlap.

Cost
----

Computing the model takes two steps. The impedance step runs Dijkstra from
each distinct zone node (the Rust core's skim, in batches), :math:`O(Z \times N \log N)`
for :math:`Z` zones and :math:`N` nodes. The radiation step sorts once per
origin over the dense matrix, :math:`O(Z^2 \log Z)` in time and :math:`O(Z^2)`
in memory. Each dense matrix needs :math:`8 Z^2` bytes (50 MB at 2,500 zones),
which is fine up to roughly 10,000 zones. As an indication, 2,500 zones take
about a second for the radiation step, and about 40 seconds for the impedance
on a 90,000-node, 180,000-link network.

What it does not know
---------------------

The model proposes demand between any two zones it is given. It has no
notion of whether the network can carry that trip, so an estimated matrix
can contain pairs with no path at all — they surface as ``unassigned``
demand at assignment time rather than as an error here.

It also has no notion of trip purpose, time of day, or mode. The output is a
single undifferentiated matrix of relative propensities, which you scale
into trips yourself.

Further reading
---------------

- Simini, F., González, M. C., Maritan, A., & Barabási, A. L. (2012). A
  universal model for mobility and migration patterns. *Nature*, 484(7392),
  96–100.
- Yang, Y., Herrera, C., Eagle, N., & González, M. C. (2014). Limits of
  predictability in commuting flows in the absence of data for calibration.
  *Scientific Reports*, 4, 5662.
- :doc:`data-models` — the ``Network`` and ``Demand`` objects involved
- :doc:`../how-to/estimate-od-demand` — generating and assigning a matrix
