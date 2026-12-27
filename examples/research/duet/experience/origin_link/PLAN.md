# How did a useful memory get assembled?

Case study motivated by the [first shared survivor](../opening/SHARED.md).
We already know the outcome in the original hazard realization and
that scoring with only two readings or substituting the third removed
survival. The first structurally deep carrier left no final descendants.
We have not inspected which connections survived. Choose the mechanism
from the actual population at step 57,600, before examining any of
the new hazard realizations. No population result here can estimate
how often independent populations acquire the mechanism.

## Inherited material

Use seed 4130827752, the independent founder opening with shared early
costs, personal costs from 57,600. Check the original replay ledger.
Reconstruct both actual transmitted memory strands of every individual
alive at 57,600 and 72,000. Walk backwards through the ordered event
records, taking the donor side from a separate Python implementation of
the addressed draws. Walk those transmissions forwards from zero loci.
Apply the point changes before each addition or deletion, respecting
the first 22 legacy addresses, the six-unit cap and the zero floor.
Require exact agreement with every recorded allele and the hidden state
at both endpoints. Preserve provenance for each nonzero link and
sensory input, from its last transition from zero until loss, reversal
or deletion. A gain in magnitude without a loss of sign preserves the
origin tag. An origin is one specific child, side and position. Track
genealogical and physical transmission separately. Report convergence
of copies if present. No first appearance is assumed to have spread.

A candidate three-reading path is an increasing triple of units i,j,k
with a nonzero energy input to i, an expressed link i to j and j to k,
and unequal motor weights at k for rest and gather. Presence is based
on the two expressed strands together, regardless of sign. It does
not imply actual use. Choose the triple carried by the largest number
of living agents at 57,600, breaking ties in ascending i,j,k order.
If no path is expressed, report that failure. No search for a different
case. Independently enumerate the paths in C++ and Python.

## Intervention at 57,600

Keep spatial state, age, resources, inherited chromosomes, occupancy,
fees and absolute time. Change expressed connections only. Reconstruct
each agent's updated hidden state by applying the changed circuit to
its actual stored readings. Apply the same rule to every subsequent
newborn. Continue mutations. No observer chooses actions. The selected
triple identifies addresses, not a particular family. An address
may take part in more than one pathway. Zeroing an edge can change
reactions to recent inputs too.

From one intact population run all the following through 72,000,
including deaths. The original spoiled-food field uses seed 4130827752.
Use **24 new food fields** with keys 4230000001 + 11939 × i, i=0…23.
Only the interleaved spoilage field changes at the boundary, with
unchanged 384/1024 risk, delay and block law. Keep the world key for
everything else, including mutation and native actions. All comparisons
within a field start identically.

* Intact expression.
* Disable only i to j, or only j to k, in separate copies.
* Keep the two selected connections and disable every other connection
  between units. Retain all sensory and action weights.
* Disable every connection between units.
* Unchanged expression with just the two or three latest readings
  available at scoring, repeating the oldest available value to pad
  older history. No other change to the live memory.

On the **original** field additionally disable each of the other
13 possible edges one at a time. Include a sham reconstruction of
intact hidden state. Require the intact measurement windows to match
the earlier replay, and sham and intact to match exactly. Require
all scheduled branches and all original extinctions to be retained.
Report counts, time to extinction, census and all paired discordances.
These are conditional stress tests on one selected population. No
population-level p values. Call the two links necessary for survival
on a field only if intact survives and removing either link separately
kills that population. Call the other links dispensable on that field
only if the two-link version also survives. Neither would show that
the two links alone suffice in another body or another ecology.
