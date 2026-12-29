# One newborn in 4,096 paired futures

[Registered comparison](PLAN.md) · [Original genealogy](../ancestry-12000095.json) · [Results](results.json)

With the mutation, the family was present after 1,791 ticks in
301 of 4,096 futures (7.35%). Restoring the parent's bit reduced
this to 238 (5.81%). The difference of **1.54 percentage points**
passed the registered paired test (two-sided exact p = 0.000973).
Only the intact family survived in 209 pairs, only the reverted
family in 146, both in 92 and neither in 3,649.

Mean family size at the horizon was 1.303 with the mutation and
0.843 with the reversion. Mean peak sizes were 4.141 and 3.647.
These estimates include all starts. The comparison measures this
mutation's effect on short-term family survival in a single population.
It leaves open how often the behavior evolves or spreads elsewhere.

At tick 260353 of pool 12000095, parent 594705 in slot 136 produced
newborn 594928 in slot 205. Bit 64 changes the destination of a gain
on a negative cue in state 2 from 0 to 2. In one copy this transition
remains intact. In the other, only that newborn's bit is reversed.
Its entire table then agrees with the parent's. The later descendant
studied in the lifetime test has an additional mutation.

## What was held fixed

The [population](population.csv) includes every slot after all replacements
on that tick. The original, uninterrupted run remains separate. Copying
the seven random streams along with the slots reproduces the complete
final population and final stream states. The [original family](original.csv)
peaks at 19 residents and ends at five. Its members act for 11,026
cell-ticks. These figures agree with the independent genealogy.

Each row pair in [futures.csv](futures.csv) restarts those seven streams
at a new identifier with the ordinary simulation offsets. A pair shares
the initial random streams. Once the populations diverge they can consume
different numbers of draws. The label follows every descendant, including
mutants. The initiating bit change is excluded from subsequent edited
birth counts. Terminal occupancy counts the original carrier if alive.
An extinct family stays absent, so its replay stops at extinction.
Peaks include the starting carrier and use completed ticks.

The primary test compares the number of pairs where only the intact
family survived with the number where only the reverted family survived.
The denominator for the probability difference includes all 4,096 pairs.
Family sizes and peaks are descriptive. All futures share one selected
birth and one surrounding population.

## Reproduce

From the repository root, run these checks with Python and a C++17 g++.

```sh
study=examples.research.duet.autopilot.lifetime.d2.colonies.shifts.confidence.richer.fork
python -m "$study.generate" --workers 2
python -m "$study.report"
python -m unittest "$study.test_fork"
```

By default the commands compare against existing files. Use `--write`
on generate and report to rebuild them. Generation compares all bytes of
the original ledger, then the population, historical continuation and
all prospective rows between the ordinary and alternate builds.
