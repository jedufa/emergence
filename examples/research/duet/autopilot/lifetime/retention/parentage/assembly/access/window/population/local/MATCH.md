# Compare locations when both carrier counts are identical

29 December 2026 · [Survivor](PHASES.md) · [Other histories](../lost/spatial/README.md)

The [ranking](RANKING.md) counted the total nearby carrier pairs.
More carriers can create more opportunities for adjacency. Test whether
location still helps when carrier counts are identical. We know the
previous aggregate comparison and the tie counts for total abundance.
This is a new, retrospective contrast on the same recorded histories.

Keep all definitions, the four-step radius, 120 ticks and the
[all-phase risk set](OFFSETS.md). Compare one hit and one miss at
the same time within the same population. Require identical component
counts after putting the two counts in ascending order for each
combination. Equal products alone do not suffice. Give the nearby score
one for a strict win, half for a tie, zero for a loss. Abundance is
always tied and scores one half.

**Predict a score above one half** in the survivor and separately in
the 15 other histories pooled, after giving each distinct gap-closing
event with support equal weight. For each such event divide total
credit by its total eligible comparisons across starting times and
across missed alternatives. Average these fractions over supported
events. Count unsupported events explicitly. If there are no supported
events leave that test unresolved.

Also report pooled wins, ties and losses, populations with support,
and how many events have mean credit above, below or equal to half.
Repeat as descriptive sensitivities with a shared component required,
then with missing combinations last seen on the same tick instead.
Do not require both additional restrictions simultaneously. Repeat
the main comparison using the original phase alone. Check the full
unrestricted comparisons against the earlier reports. Do not select
a more favorable threshold or pool the survivor and other populations.
No randomization, causal effect or independent-trial uncertainty is
claimed. Lattice positions are related to ancestry, behavior, age and
the distribution of other organisms.
