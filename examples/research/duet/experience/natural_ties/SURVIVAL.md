# The third balance mattered most after a tie in 19 surviving populations

**All 19 populations died on all three food fields when the third
energy balance was replaced only after two equal balances. All
survived the same replacement only after unequal balances.** The
test of the fourth balance found no survival difference. The
decision-based forecast missed the third-balance dependence in 15
of the 19 populations.

The [earlier decision analysis](README.md) measured how private changes
to an input could affect choices. The [interruption record](../INTERRUPTION.md)
explains why its companion survival test was initially incomplete.
Here we return to the same [plan](PLAN.md) and the [57 forecasts](measurement/forecast.csv)
frozen before that first launch. Repeating an interrupted assignment
produces no extra sample.

## What was carried forward

The [mutation study](../origin_link/no_new/README.md) and the
[independent panel](../origin_link/independent/README.md) each began
with 1,024 random-policy starts. We used all twenty ordinary survivors
except the origin of the [earlier fourth-reading result](../filters/inheritance/outputs/older/ties/README.md).
Their policies developed under the S2400 rule, with gathering
parents permitted early and pooled memory charges until step 57,600.
After the switch everyone paid individually, food became riskier,
and ordinary mutation continued to step 72,000. Throughout that
history the agents used their own genuine observations.

Each test began at 72,000, in a copy of the exact population. We
stopped new mutations, kept inheritance and reproduction, and switched
the food field. Each of three test fields per origin was new and
separate from its earlier measurement field. The different decision
rules on each field shared the same starting state and food key.
Survival required at least one living agent at 86,400.

A and B refer to the newest and immediately preceding energy readings.
The private scoring intervention C→B supplied B in place of the third
reading. D→E separately replaced the fourth reading with the fifth.
No stored energy history was edited. The gate was evaluated at each
decision, including those of descendants. A tie means A=B.

## The 57 paired futures

We applied C→B at width and age of at least three. D→E required
width at least four and age at least five. Each row gives the 57
fields for a single treatment, including every failure. A changed
score vector can leave the chosen action unchanged.

| Scoring condition | Alive | Fewest living at 86,400 | Elapsed steps, median (range) | Score changes |
| --- | ---: | ---: | ---: | ---: |
| Genuine history | 57/57 | 498 | 14,400 | 0 |
| D→E whenever eligible | 57/57 | 481 | 14,400 | 10,533,680 |
| D→E on A=B | 57/57 | 504 | 14,400 | 10,232,707 |
| D→E on A≠B | 57/57 | 493 | 14,400 | 2,302,919 |
| C→B whenever eligible | 0/57 | 0 | 817 (499–1,405) | 1,040,466 |
| C→B on A=B | 0/57 | 0 | 1,099 (676–2,606) | 953,766 |
| C→B on A≠B | 57/57 | 390 | 14,400 | 18,075,790 |

The [per-origin counts](data/origins.csv) give 19 wins and zero
losses for both genuine history and C→B on A≠B against C→B on A=B.
Each [two-sided sign test](data/tests.csv) has adjusted p = 0.00001526
after multiplying by four. Both corresponding D→E tests have 19 ties
and p = 1. We count each independently evolved origin once. The
[full survival pattern](data/outcomes.csv) required the genuine and
unequal-only branches to survive and the other two to die together.
All three fields met that condition for C→B in each origin. No field
met it for D→E. Different replacement values and age thresholds
prevent a direct ranking of the two reading ages.

Even unconditional D→E changed scores in every field, at least
1,743 times each. In 48 of the 57 comparisons its terminal population
size was identical to the control, yet **all 57 terminal state hashes
differed**. These intact populations could tolerate that replacement
under this challenge. The earlier origin had already experienced
C→B from step 57,600, with no new mutation during that interval. It remains
possible that the fourth balance matters under particular histories
and that this endpoint misses smaller effects.

## The forecast failed to detect most losses

The rule required a tied choice-change rate of at least 1% and
at least double the unequal rate, with 1,000 or more eligible probes
per group. Only four origins crossed that threshold for C→B. In
each of the two failed arms the rule correctly predicted extinction
on 12 fields and missed it on 45. There were no surviving fields
in those arms with which to assess false alarms. D→E was never
flagged. All other survival predictions were correct. See
[the scorecard](data/predictions.csv) and [all 90 errors](data/errors.csv).

The [matched decision study](README.md) had one origin, 3955238573,
where a smaller fraction of choices changed on ties. In this origin
the three tied-only populations still died. The unequal-only ones
ended with 496, 443 and 390 agents. Frequency alone was an unreliable
guide to the survival consequence.

## What this establishes

A population can depend on the third reading specifically when the
newest two agree, even when it also uses the third reading on other
decisions. An explicit equality detector is unnecessary for this
pattern. Several common [output formulas](wiring.csv) reduce to the
same difference on ties. This experiment neither identifies a single
responsible wire nor measures how often the behavior evolves from
random founders.

The many score changes on unequal-only trajectories accumulated
over far longer lives. On an unmodified measurement field per
population, 751,391 candidate C→B action changes followed a tie
versus 169,246 after unequal readings. The survival tests leave open
how much of the effect depends on that imbalance. The
[matched intervention](matched/PLAN.md) equalizes the number of
actual changes each step, then also matches their direction. A
[passive study](matched/FORAGING_PLAN.md) looks at the meals that
the substitution would suppress after a gain and a pause.

## Provenance and checks

The experiment used the [original driver](run.py) and [decision
observer](gate.hpp). Before the CPU interruption the primary and
alternate measurement builds matched completely on the two prescribed
origins, 3860283998 and 3950087342. At least fourteen assignments had
reported test progress. The original raw futures were unavailable
after recovery. We repeated **every** test from the founders. The
measurement tables remained in Git. Neither the thresholds nor the
assigned fields were changed.

We checked the 76 field keys against 6,125 earlier origin and field
keys before launching. The restored check without the external
archive covered 3,829. The restored CPU environment used g++ 14.2.0,
Python 3.12.16 and Node 24.24.0. Both `forecast.py` and the Node
analysis ran on the restored checkout.
We used the [verifier](verify.py) with `--reuse-measurement` to check
the sealed records, including the 532 prior windows and 38 entry
digests. The alternate test build regenerated the first origin of each panel
using a second implementation of the scoring intervention. Every
observed interval and recorded native frame matched byte for byte.
The full raw audit reconstructed genuine hidden states and checked
inherited memory strands for 144,681 living agent records across
285 terminal frames. The regenerated tables matched the compact
records exactly.
The [compact receipt](data/records.json) links the forecasts and
observations by hash. [Replay instructions](REPLAY.md) include both
the full regeneration and the sealed-measurement route.

The [399 trajectories](data/episodes.csv) include 2,062,158,764
decisions. Both parental copies were checked at every one of
12,474,914 births. There were no new mutations. Even the failed
C→B branches had 13,674 births with unrestricted replacement and
23,073 with ties only.
