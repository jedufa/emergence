# A private reading first changed an action after 137 further updates

28 December 2026 · [Research question](../../../../../../ROADMAP.md#d2-learning-within-one-lifetime) · [Archived choices](../inheritance/README.md)

In a selected population on the historical CPU recurrence model,
one individual's recorded balance after choice 138 was 94. We gave
only the private memory update a reading of 86 instead. The action
scores first differed on choice 140. **Every action through choice
275 stayed the same.** After 137 further identical balance updates,
the original controller gathered on choice 276. Its altered copy
chose an eastward attack. The attack won by just one point.

In a second individual the first different action was 83 updates
later. Both examples concern the same population. The readout was
evolved. We imposed the single changed input and replayed the recorded
ordinary scores. We did not change actual stored energy or advance
another world. This identifies a dependence of an action on the past.
Whether the difference benefits the individual or involves learning
remains open.

## Why the first different choice matters

The [initial test](PLAN.md) reproduced every factual winner for 66,191
decisions by 485 observed endpoint members. Two newborns had no choices.
We replaced one older reading by its immediate successor for each
one-decision probe. The same number of recent updates remained unchanged
on both sides. A strict switch requires unique winning actions on both
sides, including all seven motor options. The measurements below are
repeated, dependent comparisons on one history.

| Common recent updates | Eligible choices | Different hidden states | Changed scores | Strict switches | Individuals with strict switch |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 65,224 | 15,004 | 15,004 | 11,495 | 473 |
| 2 | 64,745 | 14,896 | 11,717 | 8,751 | 458 |
| 3 | 64,267 | 10,854 | 381 | 6 | 5 |
| 6 | 62,855 | 5,676 | 230 | 2 | 2 |
| 16 | 58,324 | 5,108 | 176 | 1 | 1 |
| 32 | 51,651 | 4,289 | 126 | 0 | 0 |
| 64 | 40,935 | 3,310 | 81 | 0 | 0 |

The six-update prediction passed on two of 464 exposed individuals.
Erasing the **whole** earlier context at gap 64 still changed 15
winners in seven individuals. This is a different intervention.
The [full table](results.json) includes resets, adjacent replacement,
one-point increases versus decreases, identical input counts, and
the first strict case for every contrast.

The gap-16 example changed choice 276. When we [checked for earlier
changes](FIRST.md), that edit had already changed choice 260, immediately
after the edit at 259. A fixed-input calculation can locate an effect
even after the two agents would have taken different paths.

We therefore scanned from each edit to the **first** different winner,
exact state agreement, or the end of observation. The search covered all
possible gaps, including those omitted by the original grid. Of 65,224
replacement opportunities, 50,220 supplied the same input. Among the
remaining 15,004 there were 13,438 first changes, 991 exact state
convergences and 575 cases ending without either. Only three strict
first changes followed at least six common updates.

| Individual | Edited reading | New value | First different choice | Common updates | Motor change |
| --- | --- | --- | ---: | ---: | --- |
| 216255 | 138, value 94 | 86 | 276 | 137 | Gather → attack |
| 216255 | 267, value 80 | 86 | 276 | 8 | Gather → attack |
| 216457 | 3, value 22 | 14 | 87 | 83 | Gather → rest |

The [first-change records](first.json) also include 17 strict delayed
changes from one-point edits, 16 of them at the same choice of the same
individual. Their longest gap was 22. All 65,706 unchanged copies agreed.
A negative result at one sampled gap does not bound later expression.

## What carried the earlier difference?

A [post hoc mechanism check](MECHANISM.md) reproduced both long cases
from the following fourth-row recurrence. E is the reported private
balance. All rows started at zero. The magnitudes stayed at or below
277, far from the clipping limit of 1,023.

    h(t) = −E(t) − E(t−1) + E(t−2) − E(t−3) − h(t−1)

A single input change of −8 produced successive fourth-row differences
of +8, 0, −8, +16, −16, then alternating signs with the same magnitude.
The row reads its previous value with a negative sign. Once the other
rows have passed the original impulse along, this feedback preserves
the difference. In 216457 a fifth row reads the previous fourth row.
The complete scalar sequences matched the calculated values.

Replacing the self-link contribution by its factual value immediately
after the impulse left both late differences intact. Doing so after
four common updates eliminated both, without introducing any earlier
choice changes. Recomputing the altered contribution in that same update recovered both
paths. This is a consistency check on the intervention. This isolates a mechanism under fixed observations.
The [GPU controller](../../../experience/erg_memory/horizon/README.md)
lacks that diagonal, so the two results address different architectures.

| Check on first difference | 216255 | 216457 |
| --- | ---: | ---: |
| Input edits giving that same first change | −8 to −5 | −8 to −7 |
| Factual / altered winning margins | 170 / 1 | 140 / 52 |
| Same contrast after a one-point nuisance shift | 12 / 14 | 14 / 14 |
| Same contrast after an eight-point shift | 12 / 14 | 14 / 14 |
| Odd-gap placements reaching target first | 24 / 134 | 15 / 40 |
| Even-gap placements reaching target first | 0 / 135 | 0 / 39 |

All nuisance shifts were shared by the two copies and affected one
ordinary score at a time. One additional even placement for 216457
would have produced a nonpositive input and was excluded. The [full
dose and timing record](mechanism.json) includes edits that changed
actions sooner and those with no effect by the target. These controls
were chosen after observing the examples. The replacement uses the next
recorded value, so it is an investigator's probe, never a proposed
input for a live individual.

## Where the delayed response came from

[Family replays](families/README.md) traced both effects through
the recorded donations. The 83-update switch arose from parts that
were already present in separate controllers at entry. The case
appeared with no matching parent at 54 of 106 matching births through
the focal child. The [descendant comparison](families/DESCENT_RESULTS.md)
shows how the sign of a reproductive difference depends on matching.

## Reproduce

From the repository root run

```sh
m=examples.research.duet.autopilot.lifetime.retention
python3 -BS -m unittest "$m.test_retention"
python3 -BS -m "$m.verify"
```

The verifier reconstructs all recorded decisions, reproduces the first
divergences in two C++ builds, checks 2,569 paths against a separate
Python implementation including all long delays, and compares the
three JSON files byte for byte. It requires a C++17 compiler with
undefined-behavior sanitizer support. It launches no evolutionary worlds.
