# How specific were the choice matches to an individual's own parents?

**The large overall match advantage depended on the child already
carrying a parent's sequence pair.** In the main comparison, 401 of
451 exposed individuals had a history that at least one of their actual
parents' intact controllers could reproduce. The average for other
parent pairs was 46.4%. Of those 401 matches, 376 were guaranteed by
sequence identity under the fixed inputs.

For the other 75 eligible individuals, whose sequence pair differed
from both parents, only 25 histories matched an actual parent. Other
eligible parent pairs matched 42.9% on average. This reversal depends on
which other pairs enter the comparison.

| Main comparison | Covered / assigned | Actual parent match | Mean control match | Difference in percentage points |
| --- | ---: | ---: | ---: | ---: |
| Sequence pair shared with a parent | 376 / 400 | 376 / 376 (100%) | 47.1% | +52.9 |
| Sequence pair differs from both | 75 / 85 | 25 / 75 (33.3%) | 42.9% | −9.6 |
| All exposed members | 451 / 485 | 401 / 451 (88.9%) | 46.4% | +42.5 |

## What changes with other controls?

The [plan](PLAN.md) fixes the control pools, eligibility and weighting.
Each record contributes both parents together. Exclude a record if
either parent is the focal child or either of its actual parents.
Nonparents can be relatives and can have the same controller. Each
child receives one vote. Within that vote every eligible birth record
gets equal weight, including repeated parent pairs.

The main comparison matches the observed number of choices in bands
of 64, and the expressed widths of the child and both parents, in order.
The second comparison tightens the age match to the exact number of
choices. The third uses all other eligible exposed endpoint birth
records. The fourth expands to the entire freeze, including earlier
births lacking an endpoint history.

| Control pool | Children covered | Eligible comparisons | Actual match | Mean control match | Difference in points |
| --- | ---: | ---: | ---: | ---: | ---: |
| Age band and widths | 451 | 25,187 | 88.91% | 46.37% | +42.55 |
| Exact age and widths | 212 | 384 | 91.98% | 47.96% | +44.03 |
| Exposed endpoint births | 485 | 233,197 | 87.84% | 37.08% | +50.76 |
| All frozen births | 485 | 21,212,919 | 87.84% | 32.86% | +54.98 |

Restricting to children whose pair differed from both actual parents
changes the picture.

| Control pool | Children covered | Actual match | Mean control match | Difference in points |
| --- | ---: | ---: | ---: | ---: |
| Age band and widths | 75 / 85 | 33.33% | 42.94% | −9.61 |
| Exact age and widths | 30 / 85 | 43.33% | 50.28% | −6.94 |
| Exposed endpoint births | 85 / 85 | 30.59% | 34.85% | −4.26 |
| All frozen births | 85 / 85 | 30.59% | 30.24% | +0.35 |

The broadest comparison gives a small positive difference. The subset
also excludes identity matches to the actual parents by construction,
while controls can still match by identity. No general disadvantage of
actual parentage can be inferred.

In the main panel, other pairs reproduced 48.7% of the 401 histories
matching an actual parent on average. The corresponding rate among
the 50 without an actual match was 28.0%. The exact-age rates were
48.5% and 41.7% across 195 and 17 members, respectively.

## Missing controls and scope

Of 66 occupied age-band and width strata, 31 had no eligible control
in the main panel. With exact age, 55 strata had none and the remaining
11 had partial coverage. [Strata](strata.csv) and [individual records](members.csv)
include all uncovered members. The 34 members without a main-panel
control have known actual outcomes. Assigning their missing control
fractions zero or one bounds the all-member gap between +37.7 and
+44.7 points. For the 85 with different sequence pairs, those same
bounds give −19.1 to −7.3 points. With exact age, missing controls
widen the latter range to −51.9 to +12.8. These are arithmetic bounds
under extreme missing values. They do not measure sampling uncertainty.

All 485 histories come from one selected CPU world. The two newborns
without choices are excluded. [Factual and parental replays](../README.md)
hold ordinary policy, body inputs and recorded costs fixed. Other
births can occur later than the child under study. This comparison
describes agreement on observed paths only. No replacement was installed
in a living world and these counts cannot establish a fitness benefit.

## Verification

[Replay](replay.py) compares 718 distinct intact parental controller
pairs on the 485 observed paths. The dense and sparse calculations agreed
on the first differing choice or full match in all 348,230 comparisons.
[Results](results.json) pin the key order and [match table](matches.csv).
Each row's hexadecimal bytes encode one little-endian bitset. Bit zero
corresponds to the first lexicographically sorted unordered sequence pair
among all actual parent records. A set bit means the entire path matched.

[Counting code](run.py) restores birth multiplicities. An [independent
check](test_specificity.py) subtracts excluded records by UID incidence
from overall pair frequencies and rebuilds age and width strata with
set intersections. The first command below replays every comparison.
Omit `--full` for the cached recount with both actual parents and a
rotating control check for each focal history.

```sh
python3 -BS -m examples.research.duet.autopilot.lifetime.pairing.specificity.run --full
python3 -BS -m unittest examples.research.duet.autopilot.lifetime.pairing.specificity.test_specificity
```
