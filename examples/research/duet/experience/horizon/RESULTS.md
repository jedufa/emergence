# The second balance helped. More was not consistently better.

The [conditional test](PLAN.md) at 396a315 held the population fixed at
tick 57,600 and varied the future site hazards across 32 maps. These
are 32 futures of a single selected population, seed 2001120458. No other
founder history appears in the tests. The original source, intact
challenge and latest-only challenge reproduced all 32 overlapping rows
of outcome measurements in the separate diagnostic.

## Survival at tick 72,000

Repeat fills inaccessible older positions with the oldest balance still
allowed. Zero starts reconstruction from an empty state before the allowed
sequence. Six readings always reconstruct the entire added circuit.
In each column the first count is over fresh maps. The final row gives
ending population on the original map, excluded from tests.

| | Repeat 1 | Repeat 2 | Repeat 3 | Repeat 4 | Repeat 5 | Full | Zero 2 | Zero 3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Surviving maps of 32 | 0 | 16 | 16 | 19 | 15 | 15 | 27 | 14 |
| Original population at end | 0 | 123 | 0 | 0 | 512 | 512 | 0 | 484 |

| First vs second | Wins | Losses | Ties | Adjusted p |
| --- | ---: | ---: | ---: | ---: |
| Repeat 2 vs 1 | 16 | 0 | 16 | 0.000305 |
| Repeat 3 vs 2 | 8 | 8 | 16 | 1 |
| Repeat 4 vs 3 | 9 | 6 | 17 | 1 |
| Repeat 5 vs 4 | 1 | 5 | 26 | 1 |
| Full vs repeat 5 | 0 | 0 | 32 | 1 |
| Full vs repeat 2 | 6 | 7 | 19 | 1 |
| Full vs repeat 3 | 7 | 8 | 17 | 1 |
| Zero 3 vs 2 | 5 | 18 | 9 | 0.1062 |
| Full vs zero 2 | 3 | 15 | 14 | 0.0754 |
| Full vs zero 3 | 5 | 4 | 23 | 1 |

Only repeat 2 over 1 passed the ten-test exact paired rule. Equal totals
can mask different fates. Eight maps survived only with repeat 2 and
eight only with repeat 3. No full-history advantage passed across both
initializations. Zero 2 had the largest raw count, even though it failed
the original map. The protocol did not test the two padding rules
directly. Treat that difference as a warning when interpreting cutoffs.

The scoring interventions leave factual state updates alone, but cause
different actions, matings and deaths downstream. They can disrupt or
restore cancellation inside a circuit. The experiments support access
to useful recent history in this lineage. They do not identify a universal
optimal memory length or demonstrate that forgetting helps in general.
