# Eligibility changes which families reproduce

With the standard limit of 512 and four possible neighbors, 18 of 40
populations developed at minimum 60 survived the later food hazard,
compared with 6 of 40 at minimum 40. The easier rule produced **538,019
more births** across those matched histories. Counting births misses a
second effect. Even on the same tick, an extra candidate can displace an
existing couple. Across sampled states of the 60 group, lowering the
minimum retained only **1,920 of 6,735** admitted couples.

The [eight settings](PLAN.md) use 40 origins. The [timing experiment](TIMING.md)
uses 64 different origins. Treatments within an origin share a seed.
The [earlier reciprocal futures](FUTURE_RESULTS.md) are separate.
The [priority follow-up](../priority/RESULTS.md) reuses two settings here.

## What was held constant

All populations start with 256 **prepared foragers** at energy 30,
two empty memory copies, a visible clock, free memory storage and room
for six units. Reproduction requires two resting partners who choose
each other. The minimum applies to each parent. Each still pays 15,
and the child receives 30. Admitting diagonal partners leaves the
cardinal sites for children unchanged. The population limit controls
admissions after deaths without removing live agents.

At 57,600, spoilage risk rises from 144 to 384 per 1,024. All populations
then use minimum 60, limit 512 and four neighbors until 72,000. The
alternative continuation repeats the second most recent balance in
place of older readings for scoring. Width, mutation and the evolving
population remain live. All populations in both experiments reached
the switch. **Every two-reading continuation died.** This shows a
dependence on access to older readings under this test. It does not
identify a unique computation.

Response is the fraction of eligible probes that select gather only
under a prior gain minus the fraction that select it only under a prior
loss. The probe changes a past balance for a single decision and never
updates the world. The final three mild windows supply 7,200 ticks per
history. A missing denominator contributes zero. Tables use percentage
points (pp) for response and differences in survival rates.

## Three factors and their interactions

Each row has 40 starts. All 320 mild histories ended at their assigned
limit. Populations capped at 384 therefore had room to add 128 agents
at the start of the common challenge. Births and denials are means
over the full mild period. A denial is a unique birth-site winner
turned away for lack of a population slot. A couple may try again.
Full is the mean percentage of ticks without room after admissions.

| Minimum | Limit | Neighbors | Births | Denials | Full | Response (pp) | Survived |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 40 | 384 | 4 | 140,244 | 1,299,108 | 99.6% | 3.96 | 4 |
| 40 | 384 | 8 | 134,377 | 1,841,736 | 99.9% | 0.30 | 1 |
| 40 | 512 | 4 | 187,671 | 1,510,430 | 95.2% | 4.75 | 6 |
| 40 | 512 | 8 | 183,492 | 2,130,681 | 96.9% | 1.34 | 2 |
| 60 | 384 | 4 | 137,054 | 673,583 | 83.4% | 9.51 | 7 |
| 60 | 384 | 8 | 135,721 | 1,271,914 | 98.2% | 3.06 | 3 |
| 60 | 512 | 4 | 174,221 | 493,698 | 60.8% | 17.37 | 18 |
| 60 | 512 | 8 | 181,295 | 1,202,408 | 84.2% | 6.75 | 9 |

Each factor contrast first averages over the four combinations of
the other factors **within each seed**. The access comparison averages
all eight settings. Plus, minus and tied count seeds by the sign of
the listed difference. Tests use exact two-sided signs, omit ties and
multiply p by 12, capped at 1. The first row uses the easier rule
minus the stricter rule for births, as planned.

| Comparison | Outcome | Mean difference | Plus | Minus | Tied | Adjusted p |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 40 − 60 | Births | +4,373.29 | 40 | 0 | 0 | 2.18 × 10⁻¹¹ |
| 60 − 40 | Response | +6.59 pp | 33 | 7 | 0 | 0.000507 |
| 60 − 40 | Survival | +15.00 pp | 24 | 6 | 10 | 0.0172 |
| 512 − 384 | Births | +44,820.68 | 40 | 0 | 0 | 2.18 × 10⁻¹¹ |
| 512 − 384 | Response | +3.35 pp | 23 | 17 | 0 | 1 |
| 512 − 384 | Survival | +12.50 pp | 24 | 7 | 9 | 0.0399 |
| Eight − four | Births | −1,076.39 | 14 | 26 | 0 | 0.968 |
| Eight − four | Response | −6.03 pp | 7 | 33 | 0 | 0.000507 |
| Eight − four | Survival | −12.50 pp | 6 | 24 | 10 | 0.0172 |
| 384 − 512 | Denials | −62,718.89 | 9 | 31 | 0 | 0.00815 |
| Eight − four | Eligible edges per decision | +0.2132 | 40 | 0 | 0 | 2.18 × 10⁻¹¹ |
| Intact − two readings | Survival | +15.625 pp | 32 | 0 | 8 | 5.59 × 10⁻⁹ |

**Only the stricter minimum passed both predicted preparedness tests.**
More room increased survival, but the response test failed. The smaller
limit filled more often yet accumulated fewer denials, opposite the
prediction. Fewer agents can also mean fewer proposals. Adding diagonal
partners increased compatible edges in every seed. The predicted rise
in births failed, and both response and survival fell significantly.

The mean effect of 60 minus 40 on survival was +7.5, +5, +30 and
+17.5 pp for (384, four), (384, eight), (512, four) and (512, eight).
Mean birth differences in the same order were −3,190, +1,344, −13,450
and −2,196. These are descriptive interactions. At 512 with four
neighbors, lowering the minimum added about 1,030,183 site winners
per history but also 1,016,732 denials. Mean prepayment energy per
successful parent fell from 87.15 to 77.62. The share of newborns that
became parents before the switch fell from 50.81% to 47.72%. Mean net
food per decision fell from 0.731 to 0.645. Density, resource use,
selection and opportunities for mutation change together. These
histories cannot separate their causal contributions.

## Reconsider the very same resting agents

The [fixed-state check](STATIC.md) sampled mild ticks satisfying
`(absolute_tick + seed) % 1021 == 0`. After deaths, it held positions,
balances, mating types, IDs, choices and vacancies fixed. It recomputed
all four combinations of minimum and neighborhood at the actual limit.
Each alternative ends at admissions. No child is carried forward.

For the 512-limit group developed at 60 with four neighbors, the 40
origins supplied **2,257 sampled ticks**. Each row uses those same ticks.
The columns count compatible undirected edges, reciprocal couples,
unique site winners, admitted births and overlap with factual admissions.
The leader is the lower-ID parent. A common leader can change partners.
Every common couple also retained its site.

| Minimum | Neighbors | Edges | Reciprocal | Winners | Births | Same leader | Same couple |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 60 | 4 | 97,577 | 52,980 | 26,116 | 6,735 | 6,735 | 6,735 |
| 40 | 4 | 305,121 | 131,281 | 84,169 | 22,044 | 2,085 | 1,920 |
| 60 | 8 | 237,447 | 83,423 | 59,264 | 18,899 | 1,826 | 1,458 |
| 40 | 8 | 613,708 | 123,695 | 91,152 | 27,872 | 1,200 | 823 |

Lowering the minimum alone removed 4,815 factual couples and admitted
20,124 different ones. Overlap was 28.5% of the factual admissions and
8.7% of the alternative admissions. The reverse calculation uses actual
states developed at 40, so its counts need not mirror the first one.

| Rule change at 512, four neighbors | Half | Sampled ticks | Factual births | Alternative births | Common couples |
| --- | ---: | ---: | ---: | ---: | ---: |
| 60 → 40 | First | 1,129 | 3,187 | 17,102 | 1,551 |
| 60 → 40 | Second | 1,128 | 3,548 | 4,942 | 369 |
| 40 → 60 | First | 1,129 | 3,705 | 3,426 | 1,004 |
| 40 → 60 | Second | 1,128 | 3,547 | 3,546 | 1,259 |

On the 40 states, raising the minimum removed only 280 births in total,
yet displaced 4,989 of 7,252 admitted couples. Even **equal totals**
can conceal substantial changes. On second-half 40 states, widening
to eight neighbors kept 3,547 births but only 301 couples. At the 384
limit, across both halves of the 40, four-neighbor arm, raising the
minimum changed 5,496 births to 5,450 with 2,274 couples in common.
These are sums of single-tick alternatives. The same couple can occur
on many ticks.

## When does the threshold matter?

In the separate [timing panel](TIMING.md), each of 64 seeds supplies
all four sequences at limit 512 and four neighbors. The switch is at
28,800. Birth counts sum the 64 histories in each row. Each rate is
the mean number of births per 1,000 living decisions. Rows sharing
the early rule have identical first halves. Those repeated entries
are one shared comparison.

| Early → late | First births | First rate | Second births | Second rate | Response (pp) | Survived / 64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 40 → 40 | 6,183,878 | 6.604 | 5,843,934 | 6.192 | 3.52 | 7 |
| 40 → 60 | 6,183,878 | 6.604 | 5,814,047 | 6.166 | 9.92 | 15 |
| 60 → 40 | 5,255,061 | 6.425 | 5,911,337 | 6.265 | 11.25 | 14 |
| 60 → 60 | 5,255,061 | 6.425 | 5,831,406 | 6.198 | 17.72 | 26 |

The early and late effects each compare 60 minus 40, averaging over
the other half's rule within seed. Early minus late compares 60 → 40
with 40 → 60. Constant compares 60 throughout with 40 throughout,
except the birth tests use the predicted easy-minus-strict direction.
These ten sign tests have their own factor of ten.

| Comparison | Outcome | Mean difference | Plus | Minus | Tied | Adjusted p |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Early | Survival | +14.06 pp | 25 | 14 | 25 | 1 |
| Late | Survival | +15.63 pp | 23 | 5 | 36 | 0.00912 |
| Early minus late | Survival | −1.56 pp | 13 | 14 | 37 | 1 |
| Constant | Survival | +29.69 pp | 24 | 5 | 35 | 0.00546 |
| Early | Response | +7.76 pp | 44 | 20 | 0 | 0.0369 |
| Late | Response | +6.43 pp | 47 | 17 | 0 | 0.00227 |
| Early minus late | Response | +1.33 pp | 34 | 30 | 0 | 1 |
| Constant | Response | +14.20 pp | 47 | 17 | 0 | 0.00227 |
| 40 throughout − 60 throughout | First births | +14,512.77 | 64 | 0 | 0 | 1.08 × 10⁻¹⁸ |
| 40 throughout − 60 throughout | Second births | +195.75 | 35 | 29 | 0 | 1 |

**Most extra births came early. The evidence for preparedness extends
into the second half.** The easy constant rule added 928,817 births in
the first half and 12,528 in the second. The latter test failed and does
not establish equality. The late and constant contrasts passed both
preparedness tests. The early contrast passed only for response. Neither
direct sequence comparison passed. We cannot conclude that either half
mattered more.

The fixed-state calculation also illustrates what a small net change
in late births can hide. On the 1,807 second-half ticks sampled across
the 64 constant-40 histories, applying 60 to the very same agents
changed 5,567 admissions to 5,565. Only 1,967 couples remained in
common. This comparison uses the timing panel only.

## How well did the 0.25 flag travel?

Predict survival when late response is at least 0.25. Hits, false
alarms, misses and correct negatives refer to all living entrants.
The last three columns give the chance a survivor outranked a failure
in the same setting, with half credit for ties. Rank by higher response,
higher net food per decision or fewer births per decision in the final
7,200 mild ticks. All settings had both outcomes.

| Minimum / limit / neighbors or timing | Hit | False alarm | Miss | Correct negative | Pairs | Response | Food | Fewer births |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 40 / 384 / 4 | 2 | 0 | 2 | 36 | 144 | .764 | .972 | .410 |
| 40 / 384 / 8 | 0 | 0 | 1 | 39 | 39 | 1.000 | 1.000 | .846 |
| 40 / 512 / 4 | 3 | 0 | 3 | 34 | 204 | .789 | .892 | .525 |
| 40 / 512 / 8 | 0 | 0 | 2 | 38 | 76 | .974 | .987 | .500 |
| 60 / 384 / 4 | 5 | 0 | 2 | 33 | 231 | .952 | .948 | .580 |
| 60 / 384 / 8 | 0 | 0 | 3 | 37 | 111 | .973 | .955 | .811 |
| 60 / 512 / 4 | 12 | 0 | 6 | 22 | 396 | .937 | .942 | .604 |
| 60 / 512 / 8 | 5 | 0 | 4 | 31 | 279 | .986 | .993 | .581 |
| 40 → 40 | 4 | 0 | 3 | 57 | 399 | .967 | .877 | .733 |
| 40 → 60 | 10 | 0 | 5 | 49 | 735 | .990 | .973 | .614 |
| 60 → 40 | 10 | 1 | 4 | 49 | 700 | .966 | .957 | .519 |
| 60 → 60 | 18 | 1 | 8 | 37 | 988 | .975 | .918 | .645 |

The flag missed 23 of 50 surviving histories in the first panel.
In timing it missed 20 of 62 and raised two false alarms. Pairs
share individual histories. A perfect ranking with one survivor
offers little evidence of generality. No cutoff was fitted here.

## Checks and reproduction

On seed 3960000067, both threshold settings at 512 and four neighbors
matched the separate native control's measurement, ordered event and
state tape digests. The sampled reference enumerator used UID-sorted
eligible agents and a separate site search. All 18,056 sampled mild
states across the eight settings matched the factual allocation,
including order, couple and site for 49,627 births. Every window
reconciled deaths, admissions, vacancies and first-time parents.
Timing also verified equal early windows for matched continuations.

From the repository root with Python 3 and a C++20 g++ compiler, use
new output directories. With archived data, run just the tests and
analysis commands, writing the summaries to fresh destinations.

```bash
d=examples/research/duet/experience/gate
mkdir -p results/gate results/timing
python3 -BS "$d/test_gate.py"
python3 -BS "$d/run.py" results/gate/controls.csv --controls
python3 -BS "$d/run.py" results/gate/panel.csv --jobs 2
python3 -BS "$d/run.py" results/timing/panel.csv --timing --jobs 2
python3 -BS "$d/analyze.py" results/gate/panel.csv results/gate/res
python3 -BS "$d/analyze.py" results/timing/panel.csv results/timing/res --timing
```

`origins.csv` retains whole histories. `arms.csv` and `effects.csv`
supply the tables. In `static.csv`, filter by source, half and
alternative before summing over seeds. The factual total repeats
for each alternative. For the main example select source
`60_60_512_4` and alternative `40_4` across both halves. The
allocation analysis also writes `interactions.csv`.
