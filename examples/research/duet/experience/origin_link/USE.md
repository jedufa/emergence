# Which agents should gather?

**Preserving the number of gatherers while redistributing their choices
changed survival from 21 of 22 to 0 of 22 on two new food fields.**
The tested populations came from all eleven original-field successes
in the first two independent S2400 panels. The two fields share their
keys across populations. These are eleven selected populations, not
22 independent evolutionary discoveries.

## Follow the tests in order

We began by tracing [a single population](RESULTS.md). We chose the
most common path at 57,600, before examining the held-out food fields.
The [original design](PLAN.md) had two successive links.
Keeping only those links killed the original population. That failure
led to the [three-link test](DIFFERENCE.md). In every challenge below
the high-risk environment lasts 14,400 ticks. Population survival means
anyone alive at 72,000. The original seed and 24 further fields start
from the same developed population. Only the spoilage key changes.

| Intervention from 57,600 | Original final count | Survived out of 24 new fields | Only intact survived | Only altered survived |
| --- | ---: | ---: | ---: | ---: |
| Intact | 508 | 17 | — | — |
| Remove 0 → 1 | 0 | 0 | 17 | 0 |
| Remove 1 → 2 | 0 | 0 | 17 | 0 |
| Remove 0 → 2 | 0 | 0 | 17 | 0 |
| Keep just 0 → 1 → 2 | 0 | 0 | 17 | 0 |
| Keep all three triangular links only | 494 | 22 | 2 | 7 |
| No inter-unit links | 0 | 0 | 17 | 0 |
| Two readings | 0 | 0 | 17 | 0 |
| Three readings | 488 | 21 | 3 | 7 |

Link interventions preserve sensor and motor coefficients. The
restriction repeats the oldest available value to pad prior history.
The intact sham matched. Four other single-link cuts (0 → 4, 1 → 3,
2 → 4, 3 → 4) also caused extinction in the original field. Removing
an address can affect several computations, including in descendants
yet to be born. The counts do not establish superiority of the
triangle to the whole network. All individual fields are in
`origin_link/stats` in the archive.

## What transferred

Keeping the same three addresses in [the other cases](OTHER_WORLDS.md)
gave different answers. Counts here are **survival out of eight new
fields** per population. Keep three means only three inter-unit links.
The previous set of 24 fields is separate.

| Population | Intact | Cut 0→1 | Cut 1→2 | Cut 0→2 | Keep three | Three readings |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4131529711 | 4 | 0 | 0 | 0 | 7 | 7 |
| 4131676389 | 7 | 8 | 6 | 0 | 0 | 8 |
| 4132619319 | 8 | 0 | 0 | 8 | 8 | 8 |

In 4131529711 the arithmetic sign and output contrast were both
reversed. In 4132619319 a different serial route produced the same
effective comparison. In 4131676389 other formulas dominated.
See [the exact expressions and clipping checks](../filters/RESULTS.md).
Only the first case above met the strict three-cut and retention test
on any new field (3 of 8). None met it in its original field.

The [motor experiment](MOTORS.md) next grouped contributions by
unclipped arithmetic while evaluating the actual clipped network.
We substituted B for C only for the specified outputs. Every other
contribution and the actual memory state remained intact. The four
origins each face their original field and two more. “Other” includes
every unit outside the three groups. Here P = C−B, D = A−2B+C and
T = C−A. Cells are counts out of three.

| Population | Intact | P | D | T | D and T | P, D and T | Other | All |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4130827752 | 3 | 0 | 3 | 2 | 2 | 0 | 3 | 0 |
| 4131529711 | 3 | 0 | 3 | 3 | 3 | 0 | 0 | 0 |
| 4131676389 | 3 | 1 | 2 | 1 | 2 | 0 | 2 | 0 |
| 4132619319 | 3 | 0 | 3 | 3 | 3 | 0 | 3 | 0 |

All intact and full-mask original outcomes reproduced. The joint
three-class substitution eliminated survival on all 12 continuations.
One of the four populations also failed in all three fields when the
other terms were disrupted. Components can complement one another.
Do not infer a minimal controller from this table.

## Test the informational advantage

For agents expressing the original 0,1,2 comparator, [the first
assignment study](ASSIGNMENT.md) identified those that would pick
gather versus rest in response to a gain versus a loss. Within one
tick we held group size, mating type, whether current funds met 60
after charges, exact potential uptake and the number gathering fixed.
The assignment never consulted actual spoilage. We measured the exact
mean signed harvest over uniformly permuted assignments, and separately
evolved a world with the assignment randomized by a counter rank.

In each of the first two populations all seven intact branches
survived and all seven shuffled branches died. The other populations
had only 3 and 0 **mixed groups across the six new fields** and the
test was largely inert. Its failure to reach them exposed a limitation
in our measurement.

The [calendar check](CALENDAR.md) used the same six new keys without
disturbing actions. It measured actual signed intake minus expected
random intake per eligible gather. Each rate pools its six trajectories
by eligible gathers. The narrow wiring screen had too little coverage
in the other two populations to interpret their rates.

| Food process | 4130827752 | 4131529711 | Survival over all four populations |
| --- | ---: | ---: | ---: |
| Two interleaved streams | +2.275 | +2.322 | 23 / 24 |
| One stream | +1.897 | +1.292 | 2 / 24 |
| Three streams | −0.218 | −0.159 | 0 / 24 |
| Fresh per site and tick | −0.002 | −0.024 | 0 / 24 |

The positive advantage vanished or reversed when timing ceased to
match. All conditions used risk 384/1024. Changing stream count also
changes block duration and later population states. A different
calendar from birth could support a different adaptation.

## Ask about behavior instead of wiring

[The next test](BEHAVIOR.md) used every agent with sufficient history
and width, irrespective of how its calculations were implemented.
Hold the other balances fixed. Setting C to max(1,B−4) must choose
gather and setting C to B+4 must choose rest. The actual choice must
also be one of those two. Match the sign of the latest change A−B
in addition to the earlier group controls. Rerank only the qualifying
agents. Every group keeps exactly the proposed number of gatherers
on that trajectory's current tick. Once trajectories separate, their
subsequent total numbers of actions need not agree.

| Original experiment | Challenge | Intact | Reassigned | Immediate surplus per eligible gather |
| --- | --- | ---: | ---: | ---: |
| First four | Own | 4 / 4 | 0 / 4 | +2.145 |
| First four | Two extra fields | 8 / 8 | 0 / 8 | +2.161 |
| Next seven | Own | 7 / 7 | 0 / 7 | +2.040 |
| Next seven | Two extra fields | 13 / 14 | 0 / 14 | +2.075 |

The surplus was positive in every intact branch, including the one
that died. This measures a useful allocation of effort. It requires
neither communication nor cooperation.

## Disrupt the same number of decisions

In [the shared-pivot test](SWAP.md) we chose an agent with two
opposite-action partners. One matched the sign of its older change
B−C. The other differed. We asked what a **single exchange** of rest
and gather would do to intake for each alternative. Only groups with
both options were eligible. The two counterfactuals change exactly
two decisions each on the very same state.

Across **1,049,973** such groups on the eleven intact original
trajectories, preserving the sign gave 730,762 more units than doing
nothing, while crossing signs lost 3,957,100. Corresponding means
were +0.696 and −3.769 per exchange. Preserving the sign won 457,476
times and lost 49,370, with 543,127 ties. It had the larger total
in every population. The positive same-sign average also shows the
native allocation was imperfect on these selected opportunities.

When applied repeatedly, 8/11 survived same-sign exchanges and 4/11
survived cross-sign exchanges. All four of the latter also survived
the former. These runs differ in duration and available opportunities.
The strong finding is in the matched immediate payoffs. The small
survival comparison alone does not establish a general effect, and
swaps can affect location, health and later parenthood.
