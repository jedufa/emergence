# Which memory outputs mattered?

**In nine of 12 populations, changing just three kinds of output
reproduced the loss of survival on the original food field.** Changing
all remaining outputs instead left those nine populations alive.
The other three populations did not follow that pattern. One
additional field produced a reversal that an all-or-nothing explanation
would miss.

## What changed

We selected all [12 survivors](../../../origin_link/no_new/README.md)
with mutations turned off at 57,600, replayed development and tested
each population on its original field and four additional fields.
All new mutations remained off. A is the latest balance, B the one
before it and C the third. For each eligible decision we computed
two versions of the memory circuit. One received the true history,
the other used B in place of C. We could then choose separately
for each output row which version contributed to action scores.

The [plan](PLAN.md) named three exact comparisons, C−B, A−2B+C and
C−A. The independent classification was fixed before these runs.
Each comparison uses the row's delayed paths before clipping, oriented
by rest minus gather gain. The actual seven scores retain clipping,
gain and all output weights. Every row outside the three formulas
belongs to the complement, including 2(C−B). The intervention is
at the last scoring step. Even if one row feeds another, its
internal state and all subsequent observations remain genuine.

## Survival at 72,000

Each row below is one joint outcome. The four digits in the
[pattern table](data/patterns.csv) follow the four survival columns.
Counts in the last column reuse each population four times.

| Intact | Change all | Named only | Others only | Own field | Additional fields |
| --- | --- | --- | --- | ---: | ---: |
| Alive | Died | Died | Alive | 9 | 37 |
| Alive | Died | Alive | Alive | 2 | 7 |
| Alive | Died | Died | Died | 1 | 3 |
| Alive | Alive | Died | Alive | 0 | 1 |

The reverse of the first pattern never occurred. Seven origins
followed the first pattern on all five fields. No surviving
complement-only continuation had an identical terminal frame to
its intact partner. Surviving the same duration can hide extensive
changes in the population.

* On the original field 3860460236 failed under either partial
  substitution. So did three runs on additional fields.
* Origin 3868900078 survived each partial substitution separately
  on every field. It died every time we applied both. In its original
  intact run, 368 of 488 agents carried A−2B+C and the other 120
  carried twice C−B. See the [wiring census](../../../origin_link/no_new/census/README.md).
* On the original field, 3869184017 also tolerated either partial
  change separately. On field 3820034805, the intact arm ended with
  512 agents and the full substitution with 337. Changing the named
  outputs alone killed the population. Changing all other outputs
  left 512 agents.

The intervention localizes much of the observed effect to those
three types of output. There is no single explanation for every
population. Changed scores can leave actions unchanged. Descendants
and conditions also diverge after different actions. We cannot sum
survival effects in the way we can sum the immediate score changes.

## Reproduction and checks

The [driver](run.py) builds a temporary copy of the experiment with
the [score partition](split.hpp). The [verifier](verify.py) reconstructs
1,248 windows over 12 developmental histories and 240 challenge
branches. It checks all original field controls against the previous
panel. Each observed difference between substituted and intact
scores equals the two partial differences added together on the
same decision. The [branch data](data/episodes.csv) count both
differences even when applying only one. Overlap was common, with
no complete cancellation of the seven-action vector. The treated
arms ran for different durations, so counts do not measure equal
opportunities.

The first alternate compilation was killed before generating any
control. An identical retry reproduced every window, prefix, receipt
and retained frame for the planned origins 3860283998 and 3864709530.
It used the alternate mating implementation, optimization settings,
pattern initialization and a second coefficient calculation by
traversing paths backward. Before exporting tables we prefixed the
two partial-change column names with `delta_` to keep the existing
`other` decision category unambiguous. No simulation input changed.

From the repository root, the first two commands use only retained
data and the Python standard library. The remaining commands run
new histories using g++ with C++20 and compare the raw observations.
Both output directories must be new.

```bash
d=examples/research/duet/experience/filters/inheritance/outputs
python3 -BS "$d/verify.py"
python3 -BS -m unittest examples.research.duet.experience.filters.inheritance.outputs.test_outputs
python3 -BS "$d/run.py" raw-split --jobs 4
python3 -BS "$d/run.py" raw-controls --alt --jobs 2
python3 -BS "$d/verify.py" --raw raw-split --alt raw-controls
```
