# Two comparisons persisted when mutation stopped

This exploratory census followed the [resilience study](../RESILIENCE.md).
At step 57,600, each population retained its existing variation and stopped
all new mutation. The third energy reading remained available. The ten
origins that had survived the original unrestricted challenge all survived
again on their own fields. At 72,000, **eight had C−B in every living
agent and two had A−2B+C in every living agent**.

| Forecast and original survival | Origins | Universal C−B | Universal A−2B+C |
|---|---:|---:|---:|
| Flagged, survived | 9 | 7 | 2 |
| Missed, survived | 1 | 1 | 0 |
| Flagged, died | 2 | 2 | 0 |

The two curvature populations were 3953317775 (413 agents) and 3958274986
(512). The missed survivor was 3951426080. Both false alarms, 3958944355
and 3959701033, survived their original fields with mutation stopped.

The [table](census.csv) includes four additional fields per origin.
All 47 surviving continuations retained the same universal comparison as
their own field. Origin 3959701033 died at 59,455 on field 3920000041.
Comparisons can overlap. On field 3920022267 all 512 survivors of origin
3958274986 had curvature, 36 also had C−B and 340 had C−A. These repeated
conditions share entry populations.

## What was counted

A, B and C are the newest, second and third energy readings. Each agent
counts once per pattern if any row has the exact coefficients before
clipping, oriented by the sign of its rest-minus-gather gain. Two methods
check the coefficients, forward expansion and backward traversal. The
columns `older`, `curve`, `gap` and `rise` mean C−B, A−2B+C, C−A and
A−B. The union of the first three is `any_of_three`. These counts describe
wiring. They cannot establish which row caused survival.

All 58,956 terminal memory strands matched a sequence present in the
corresponding entry population, including its width and every serialized
memory allele. The distinct counts refer to unique sequences. A sequence
match alone cannot identify its transmitting ancestor. The audit checks
entry and terminal hashes, native birth and mutation counters, and hidden
states. The extinct case has no terminal frame.

## Verify

From the repository root, pass the directory produced by the
[resilience replay](../REPLAY.md) with `resilience.py --raw`.
It contains one folder per seed, each with `source` and the surviving
`FIELD.2` frames. The check uses the Python standard library and runs
no simulations. Without the directory it checks only published tables.

```bash
d=examples/research/duet/experience/filters/inheritance
python3 -BS "$d/resilience_audit/verify.py" "$o/raw-resilience"
```
