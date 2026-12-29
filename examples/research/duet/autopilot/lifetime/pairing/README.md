# Which choices require a different controller from either parent?

**Of 485 individuals with recorded choices, 59 made a sequence that
neither parent's intact controller could reproduce on the child's
recorded inputs.** Only four of those 59 also lacked a match among all
512 controllers alive when mutation stopped. A behavior can differ
from both parents and still be within the earlier population's repertoire.

This is a [fixed analysis](PLAN.md) of one surviving CPU world, 2937091394,
selected previously for restart tests. Two other endpoint members had
no recorded choices. All 487 appear in [members.csv](members.csv).

| On the child's complete path | Both parents match | One matches | Neither matches | Total |
| --- | ---: | ---: | ---: | ---: |
| At least one entry controller matches | 288 | 131 | 55 | 474 |
| No entry controller matches | 2 | 5 | 4 | 11 |
| All exposed members | 290 | 136 | 59 | 485 |

The [eleven previously unmatched histories](../inheritance/README.md)
therefore divide into two groups. In seven, a parent already carried
the same unordered pair of sequences as the child. In four, neither
intact parent reproduced the history. The first of the eleven, UID
215917, had defeated every entry alternative by choice 381. Its actual
parent 215174 could reproduce all 392 choices.

A [comparison with other families](specificity/README.md) separates
the many matches guaranteed by sequence identity from the less common
ones where both parents carried a different sequence pair. The
[physical strand traces](persistence/README.md) distinguish a
response maintained along a line from one that reappears later.

## A contrast visible by choice three

For UID 215920, the lowest endpoint UID with neither parent matching,
both alternatives first departed on choice three of 392. Child and
parents 215629 and 215736 all had width four. A controller elsewhere
at entry matched the entire sequence.

Across the 59 cases, the first choice by which both parents had been
excluded ranged from 3 to 169, with median 27. Only 13 of the 446
members exposed to at least 16 choices had excluded both alternatives
by that cutoff. Thirty of the 59 differences occurred with all three
widths equal, among 380 exposed members in this stratum. Equal width
preserves the width term in the [fee rule](../../../experience/upkeep/price.hpp).
The comparison itself holds recorded inputs fixed even if the price
would change under a real substitution.

For 85 of the 485 exposed members, both the sequence pair and the
standard four-reading response differed from both immediate parents.
The sets coincided here. In 26 of these 85, at least one parental
controller still reproduced all observed choices. Different scores
alone do not ensure different actions.

## Every birth under the freeze

Each cell counts births, including repeated copies, in the
[17 previously selected histories](../transmission/README.md).
One population died before the switch and contributed zero births.
The 15 losses below all entered. Columns can overlap.

| Population and measurement | Births | Different from both parents | Absent at entry | Both conditions |
| --- | ---: | ---: | ---: | ---: |
| Full survivor, sequence pair | 43,746 | 10,559 | 39,293 | 9,650 |
| Full survivor, motor response | 43,746 | 10,462 | 38,093 | 9,154 |
| Fifteen later losses, sequence pair | 5,092 | 2,510 | 1,678 | 1,498 |
| Fifteen later losses, motor response | 5,092 | 922 | 459 | 399 |

In the survivor, 28,939 births had a response absent at the switch
that already matched at least one immediate parent (38,093 minus 9,154).
[World rows](worlds.csv) separate the two comparisons. A response here
consists of 96 rest-relative motor offsets on the earlier standard
panel. No choice histories were available for the extinct cohorts.
Counting births as independent observations would give a single
successful population nearly all the weight.

## Checks and boundaries

[Recount code](run.py) checks the source report digests and reproduces
both previous tables. It follows each donation in order, compares
unordered sequences, and keeps controller pairing separate from the
native policy. The endpoint replay starts every controller at zero state,
holds the child's ordinary policy scores fixed and uses each resulting
energy only after a matching decision. The sparse recurrence includes
self-links. A dense scalar calculation checks every first departure
and the child's own choices. The two parent columns give the first
departure from the actual history. Zero means no observed departure.
The later of two nonzero departures is the first exclusion of both.
The [summary](results.json) includes the four stratifications, timing
distribution and input and table digests.

This comparison asks what behavior the parental controllers can produce
on a fixed path. Their own actual actions could differ. No altered
controller entered the world, and adaptation, cumulative evolution and
fitness gains remain unresolved. All recounted records use the original
two-build CPU observations. No fresh population or GPU result is added.

From the repository root, verify with the following commands. The
optional full replay also checks every older entry comparison.

```sh
python3 -BS -m examples.research.duet.autopilot.lifetime.pairing.run --full
python3 -BS -m unittest examples.research.duet.autopilot.lifetime.pairing.test_pairing
```
