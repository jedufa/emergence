# Can location rank which missing controllers will return?

29 December 2026 · [Earlier spatial comparison](README.md)

Long absences are selected for failure to reunite. Switch to a forward
comparison that also includes pairs that never return. Use the same
historical population. Its overall outcomes and selected individual
histories are already known. Fix the following before computing these
rankings. This is a retrospective check of a forecasting rule in one
population, without a population held back for evaluation.

Start windows at the mating census of tick 57,601 and every 120 ticks
thereafter through 72,000. Use 120 disjoint windows of 120 ticks.
An eligible pair has two distinct strands, was absent at entry, had
occupied at least one completed boundary before this census and was
absent from the last completed boundary. Each component must have
at least one living carrier at the census. Include **all** such cases,
whether or not the pair ever comes back. A hit means the exact
unordered pair was born in this window, including its first tick.
The ranking has no access to choices, births or later information.

Compare every hit to every miss **within its window**. A correct higher
ranking earns one, equality earns half and an inversion earns zero.
Pool the credits and denominators across windows. Also average over
informative windows with equal weight. Report counts for all windows,
first and second halves separately and omitting the selected long-gap
pair entirely. Give the number of cases and hits by whether the two
components have carriers at distance four or less at the census.

* Count all cross-component pairs of different living individuals as
  the abundance baseline.
* Count how many of those pairs are within **four** steps on the
  periodic square lattice as the primary spatial score. One adjacent
  edge is one step. Predict it will exceed the pooled abundance score
  by at least 0.05 on the full schedule.
* Give separate results for direct adjacency, the smallest lattice
  distance (smaller ranks higher) and the most recent prior occupied
  boundary (later ranks higher). Test the same scores with 60 and
  240 ticks per window on the same fixed record as sensitivity checks.
  Do not choose a better rule after seeing outcomes.

Count the specific comparisons where a hit had fewer possible carrier
pairs than a miss but more pairs within four steps, and the reverse.
Include cases of a tied score. Verify hits against the first birth by
a second search, check each snapshot's membership, and distinguish
being present earlier from being at risk now. Follow the historical
sequence only. No causal, behavioral or cross-world implication.
