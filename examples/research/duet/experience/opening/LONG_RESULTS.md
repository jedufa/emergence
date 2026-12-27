# Random policies established populations. Four lived through the challenge

**Allowing gatherers to become parents at the start helped populations
establish ordinary mating. It did not establish reliable survival at high
risk.** All four survivors came from the opening with shared early costs.
Both restricted copies of each died. Four favorable pairs and no reversals
give an unadjusted two-sided p of 0.125. Four of the twelve planned
comparisons passed the correction. None involved challenge survival
or the difference between payment rules.

The [plan](LONG_PLAN.md) was committed at a3b9974 after inspecting part
of the [screen](RESULTS.md). These are 256 fresh origins, each run under
four conditions. All start with independent random action matrices,
energy 30, no extra memory loci and direct clock parity masked. P pays
individually. S redistributes the same current bill within the population
through step 57,600. Every charge afterward is personal. A suffix of
2400 means each parent could gather or rest until that step. A suffix
of 0 means both parents always had to rest. The motion, harvest, birth
and death processes keep running. No agent or habitat resets at either
change.

## From the first birth to ordinary reproduction

Each entry is a count of worlds out of 256. “One” and “two” require a
birth with at least one or both parents nonfounders by 2,400. “Later”
requires any birth in the next 2,400 steps, “later parent” a child born
and becoming a parent in that interval.

| Rule | First birth | One | Two | Alive at 2,400 | Later | Later parent | Alive at 4,800 | At 57,600 | At 72,000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| P0 | 107 | 28 | 16 | 2 | 2 | 2 | 2 | 2 | 0 |
| S0 | 107 | 28 | 16 | 1 | 1 | 1 | 1 | 1 | 0 |
| P2400 | 252 | 223 | 188 | 61 | 61 | 59 | 53 | 53 | 0 |
| S2400 | 252 | 223 | 187 | 59 | 55 | 54 | 46 | 46 | 4 |

In both opening groups, 250 first births involved a gathering parent.
The early change did not eliminate failure. After closure, P2400 had
308,383 births and S2400 had 271,442 in steps 2,401–4,800. Everyone
alive in those groups at 57,600 had at least one birth involving a
gatherer somewhere in the pedigree. Median distinct founder counts
per surviving world then were five and six respectively. By 57,600
in each such world, every one of its remaining founder ancestors was
common to all its members.

Both opening comparisons passed the planned 4,800 and 57,600 tests.
All populations alive at 4,800 were still alive at 57,600. The wins
were not universal. **Neither** ordinary P survivor persisted in
the corresponding opening, and the sole ordinary S survivor was lost
under its opening too.

| Contrast | Endpoint | Wins | Losses | Ties | Adjusted p |
| --- | --- | ---: | ---: | ---: | ---: |
| P2400 over P0 | 4,800 and 57,600, each | 53 | 2 | 201 | 1.03 × 10⁻¹² |
| S2400 over S0 | 4,800 and 57,600, each | 46 | 1 | 209 | 8.19 × 10⁻¹² |
| P2400 over P0 | 72,000 | 0 | 0 | 256 | 1 |
| S2400 over S0 | 72,000 | 4 | 0 | 252 | 1 |
| S2400 over P2400 | 57,600 | 7 | 14 | 235 | 1 |
| S2400 over P2400 | 72,000 | 4 | 0 | 252 | 1 |
| P2400 intact over each restriction | 72,000, each | 0 | 0 | 256 | 1 |
| S2400 intact over each restriction | 72,000, each | 4 | 0 | 252 | 1 |

Survival conditional on entering high risk was 0/2, 0/1, 0/53 and
4/46 in table order P0, S0, P2400 and S2400. Conditioning changes
the composition of the groups. Tests use all matched starts, exact
two-sided signs after removing ties and a factor of 12.

## Producing a pathway differs from keeping it useful

A path here connects a balance input to an action contrast across
three or more readings. It is a structural possibility. In each
opening group, 184 of 256 worlds produced an added unit by 2,400.
Every world still alive at 57,600 had produced a path at some point,
but few had a population dominated by deep paths. The table counts
worlds unless marked as a mean across living worlds. A later path
may be unrelated to an earlier one.

| Observation at the increase in risk | P2400 | S2400 |
| --- | ---: | ---: |
| Entered with any living agent | 53 | 46 |
| Any living agent with a deep path | 12 | 29 |
| At least half the living population deep | 0 | 5 |
| Mean expressed width | 1.334 | 2.221 |
| Mean silent size control | 2.977 | 2.875 |
| Mean fraction deep | 0.75% | 11.84% |
| Mean fraction at six-unit cap | 0.18% | 6.72% |

History restrictions began only at the challenge. One copy used
the two most recent balances, padding with the older one. The other
replaced just balance three with balance two. In P2400 each intervention
changed a score in eight of the 53 entrants, with recorded biological
differences in seven. In S2400 each changed a score in 20/46, with
recorded differences in 16 and 15 respectively. Boundaries before
any score change agreed in all non-audit measurements. A null result
from a restriction that never touched a score says little about
dependence. The copies went extinct in all four groups.

## Four cases, including two the prior flag missed

The signed gain response is the difference of counts favoring and
opposing gathering after a gain divided by matched probes in the
last three mild windows. Eligible gathering parents during the early
opening may incur an extra 15-unit debit that excludes them from
pure food probes. These final windows are long past closure.

| S2400 seed | Response | Deep at entry, of 512 | Alive at end | Deep at end | At cap at end | Ticks to loss, two balances | Ticks to loss, third replaced |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4130827752 | 22.06% | 338 | 508 | 506 | 133 | 814 | 856 |
| 4131529711 | 8.10% | 290 | 385 | 383 | 53 | 899 | 664 |
| 4131676389 | 37.44% | 473 | 512 | 509 | 355 | 1,012 | 1,006 |
| 4132619319 | 40.80% | 433 | 512 | 510 | 243 | 1,039 | 1,240 |

The preset 25% threshold flagged two S2400 entrants. Both lived.
It missed the other two. No other world was flagged, and all entrants
had eligible probes. In a retrospective check, every survivor entered
with more than half the population deep. A fifth such world, seed
4130953476, also met that description and died. This observation
cannot validate a new threshold. The six-unit ceiling was reached
often in the survivors. This does not tell us whether increasing it
would improve survival.

## Reproduce and inspect

The planned choice was the first P2400 survivor in seed order, then
the first S2400 if none. The latter was [seed 4130827752](SHARED.md).
The separate request to inspect the first shared survivor therefore
refers to this same case. The primary and shared records in the bundle
are aliases of the same two uninterrupted builds. Do not count the
selection twice.

```bash
o=examples/research/duet/experience/opening
python3 -BS "$o/replay.py"
```

[Build and audit commands](README.md) include all raw records, private
copies, per-window activity, pedigree checks, branch controls and
regeneration of the six analysis tables. The 1,024 intact histories
cover 6,619,971 elapsed steps, 2,960,013,783 decisions and 17,241,966
births. These totals exclude every private copy and repeat.
