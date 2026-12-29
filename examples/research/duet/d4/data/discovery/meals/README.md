# A good meal often led to another harvest

This is a fixed-state diagnostic in unaltered challenges. We compared
the actual action with the action after removing the previous signed
food intake from the latest private update. Everything else, including
the ordinary energy reading, remained factual. The probe never advanced
the substitute action. Both final states and private histories matched
the corresponding intact [feedback tests](../feedback/README.md).

## The rotating scattered survivor

For 1141044428 the two placements gave the following pooled observations.
A boundary means that the food quality rank changed just before the
current decision. The site can still be safe on both sides of a boundary.

| Previous intake | Rank changed | Observations | Changed actions | Gathered only with actual feedback | Gathered only with altered feedback |
| --- | --- | ---: | ---: | ---: | ---: |
| Positive | No | 79,598 | 65,253 | 64,413 | 1 |
| Positive | Yes | 12,022 | 9,395 | 9,248 | 0 |
| Harmful | No | 16,902 | 7 | 2 | 1 |
| Harmful | Yes | 2,332 | 0 | 0 | 0 |

When the alternatives were gather and rest after a positive intake,
the immediate net advantage of the factual decision totaled 350,634
energy units within unchanged blocks. At a boundary it was 6,761.
Within a block, 62,696 actual gathers replaced rest, all on safe sites.
At a boundary, 3,284 of 8,974 such gathers were on harmful sites. The
response often persisted into the first tick of a changed block. These
are different numbers of opportunities. The ledger prices a gather at
one unit, using the actual local stock and uptake capacity. It excludes
later mating, survival and all downstream effects. No comparison is
made between the value of unrelated actions like attacking and moving.

## Scope and checks

We sampled native decisions at absolute ticks congruent to 7 modulo 19.
For each decision after a nonempty harvest we retained the factual
earlier private vector, replaced the newest input once and recomputed
all private motor scores. The current native features and tie rule
were identical. We include zero-width actors. The two placements share
development and provide no independent founder replication.

The [complete table](meals.csv) includes all seven entrants. Each
placement's ticks, active count, sampled decisions and frame hashes
repeat across its four strata. Do not sum those repeated columns.
The [aggregate](audit.json) covers all entrants. Most observed decisions
came from the sole survivor. The [pilot](../../pilot/meals/meals.csv)
stays separate. An early harness bypassed the inherited observer's
intake prediction and tripped its consistency assertion. The corrected
observer calls the full parent ledger first and checks its coverage.
No result from that failed diagnostic entered these tables.

[Native measurement](../../../meals.cpp) · [Receipt](receipt.json) ·
[Specific circuit](../../../COMPARATOR.md)
